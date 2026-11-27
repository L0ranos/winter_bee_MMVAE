"""Build the prepared dataset from extracted spectra and the internal/external temperature loggers.

Input (see Feature_Extraction/): one Welch power spectrum per active audio window
(``*_spectra_ch{N}_batch_*.npy`` with matching ``*_spectra_datetimes_batch_*.npy``), recorded at 4 kHz after a
100 Hz high-pass, nperseg=800 -> 401 bins at 5 Hz from 0 to 2000 Hz; plus logger CSVs.

Output (``--prepared-dir``), one row per minute of the regular recording grid:

prepared_dataset.npz
    ``spectra`` [N, S], ``internal`` [N, 2], ``external`` [N, 2]: standardised model inputs (temperature columns:
    T, ΔT over --temperature-delta-minutes); ``internal_raw``/``external_raw``: the same in °C;
    ``time``, ``segment_id`` (continuous runs), ``split`` (0/1/2 = train/val/test, -1 = purged),
    ``split_block`` (block id used for the split), ``recorded`` (False for rows filled across a pause),
    ``spectra_freqs`` (Hz).
scalers.npz
    ``{modality}_mean`` / ``{modality}_scale`` (training-row statistics) and ``spectra_log10_floor``.
prepare_config.json
    The preparation settings, the purge gap and ``modalities`` (label, kind, column names, unit, transform of
    every modality; read by :mod:`beehive.dataset`).
segments.csv, aligned_meta.csv
    Human-readable segment list and per-row temperatures/splits.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mmvae.windows import build_origins

SPLIT_NAMES = ("train", "val", "test")  # codes 0, 1, 2 of the "split" array
PURGED = -1
# Arguments that define a prepared dataset; stored in prepare_config.json.
PREPARE_KEYS = (
    "spectra_dir",
    "external_dir",
    "internal_dir",
    "spectrum_channel",
    "spectra_transform",
    "spectra_sample_rate",
    "spectra_min_hz",
    "spectra_max_hz",
    "max_observations",
    "expected_interval_minutes",
    "max_pause_minutes",
    "pause_fill",
    "split_reference",
    "split_mode",
    "temperature_delta_minutes",
    "max_env_gap_minutes",
    "exclude_period",
    "external_clock_tz",
    "recording_tz",
    "train_frac",
    "val_frac",
    "split_cycle_blocks",
    "split_random_state",
    "split_block_hours",
    "context_len",
    "horizon",
)


def _datetime_batch_path(spectrum_path: Path, channel: int) -> Path:
    return spectrum_path.with_name(spectrum_path.name.replace(f"_spectra_ch{channel}_batch_", "_spectra_datetimes_batch_"))


def _batch_number(path: Path) -> int:
    match = re.search(r"_batch_(\d+)\.npy$", path.name)
    return int(match.group(1)) if match else -1


def load_spectra(spectra_dir: Path, channel: int, max_observations: int = 0) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Load spectra batches and their datetimes, sorted by time with duplicate timestamps removed."""
    spectrum_paths = sorted(spectra_dir.glob(f"*_spectra_ch{channel}_batch_*.npy"), key=lambda p: (p.name.split("_spectra_")[0], _batch_number(p)))
    if not spectrum_paths:
        raise FileNotFoundError(f"No *_spectra_ch{channel}_batch_*.npy files in {spectra_dir}")
    spectrum_batches: list[np.ndarray] = []
    datetime_batches: list[np.ndarray] = []
    loaded = 0
    for spectrum_path in spectrum_paths:
        datetime_path = _datetime_batch_path(spectrum_path, channel)
        if not datetime_path.exists():
            raise FileNotFoundError(f"Missing datetime batch {datetime_path.name} for {spectrum_path.name}")
        spectrum_batch = np.load(spectrum_path, allow_pickle=True)
        datetime_batch = np.load(datetime_path, allow_pickle=True)
        if spectrum_batch.shape[0] != datetime_batch.shape[0]:
            raise ValueError(f"{spectrum_path.name}: {spectrum_batch.shape[0]} spectra but {datetime_batch.shape[0]} datetimes")
        take = spectrum_batch.shape[0] if max_observations <= 0 else min(spectrum_batch.shape[0], max_observations - loaded)
        spectrum_batches.append(spectrum_batch[:take])
        datetime_batches.append(datetime_batch[:take])
        loaded += take
        if 0 < max_observations <= loaded:
            break
    spectra = np.concatenate(spectrum_batches, axis=0)
    if np.iscomplexobj(spectra):
        spectra = np.abs(spectra)
    spectra = np.asarray(spectra, dtype=np.float32)
    if spectra.ndim != 2:
        raise ValueError(f"Expected spectra with shape [samples, bins], got {spectra.shape}")
    datetimes = pd.DatetimeIndex(pd.to_datetime(np.concatenate(datetime_batches), errors="coerce"))

    valid = ~datetimes.isna()
    order = np.argsort(datetimes[valid].values, kind="stable")
    spectra = spectra[valid][order]
    times = pd.DatetimeIndex(datetimes[valid].values[order])
    unique = ~times.duplicated(keep="first")
    return spectra[unique], times[unique]


def spectral_band(n_bins: int, sample_rate: float, min_hz: float, max_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean mask of retained bins and the frequency (Hz) of every bin of a one-sided spectrum."""
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    upper = max_hz if max_hz > 0 else np.inf
    keep = (freqs >= min_hz) & (freqs <= upper)
    if keep.sum() < 8:
        raise ValueError(f"Spectral band [{min_hz}, {max_hz}] Hz keeps only {int(keep.sum())} bins")
    return keep, freqs


def exclusion_mask(times: pd.DatetimeIndex, periods: list[list[str]] | None) -> np.ndarray:
    """True for rows inside any [start, end) period."""
    excluded = np.zeros(len(times), dtype=bool)
    for start, end in periods or []:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start >= end:
            raise ValueError(f"--exclude-period start {start} must be before end {end}")
        excluded |= (times >= start) & (times < end)
    return excluded


def bridge_recording_pauses(
    spectra: np.ndarray,
    times: pd.DatetimeIndex,
    interval_minutes: int,
    max_pause_minutes: float,
    fill: str = "linear",
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Put spectra on the regular recording grid, filling pauses of at most max_pause_minutes.

    fill="linear" interpolates between the recordings around a pause; fill="hold" repeats the last recording
    (causal: a grid row never depends on audio recorded after it, as needed for sparse recording schedules).
    Longer pauses stay as gaps and therefore end a continuous segment.
    Returns gridded spectra, grid times, and a mask of rows that were actually recorded.
    """
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive")
    if fill not in ("linear", "hold"):
        raise ValueError(f"Unknown pause fill '{fill}'")
    step = pd.Timedelta(minutes=interval_minutes).value
    origin = int(times.asi8[0])
    ticks = np.rint((times.asi8 - origin) / step).astype(np.int64)
    ticks, first = np.unique(ticks, return_index=True)
    spectra = spectra[first]

    max_gap_steps = max(1, int(max_pause_minutes // interval_minutes))
    starts = np.flatnonzero(np.r_[True, np.diff(ticks) > max_gap_steps])
    ends = np.r_[starts[1:], ticks.size] - 1
    grid = np.concatenate([np.arange(ticks[s], ticks[e] + 1, dtype=np.int64) for s, e in zip(starts, ends)])

    right = np.searchsorted(ticks, grid)
    recorded = ticks[right] == grid
    left = np.where(recorded, right, right - 1)
    gridded = spectra[left]
    missing = np.flatnonzero(~recorded)
    if missing.size and fill == "linear":
        lo, hi = left[missing], right[missing]
        weight = ((grid[missing] - ticks[lo]) / (ticks[hi] - ticks[lo]))[:, None]
        gridded[missing] = spectra[lo] + weight * (spectra[hi] - spectra[lo])
    grid_times = pd.DatetimeIndex(pd.to_datetime(origin + grid * step))
    return gridded.astype(np.float32, copy=False), grid_times, recorded


def load_environment(directory: Path, columns: list[str], source_tz: str = "", target_tz: str = "") -> pd.DataFrame:
    """Load logger CSVs (no header), convert the clock if requested, and average duplicate timestamps."""
    paths = sorted(directory.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No environmental CSV files found under {directory}")
    frame = pd.concat([pd.read_csv(path, names=columns, header=None) for path in paths], ignore_index=True)
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    if source_tz and target_tz:
        frame["datetime"] = frame["datetime"].dt.tz_localize(source_tz).dt.tz_convert(target_tz).dt.tz_localize(None)
    frame["temperature"] = pd.to_numeric(frame["temperature"], errors="coerce")
    # Only the temperature is used, so other columns being unparsable must not drop the row.
    frame = frame.dropna(subset=["datetime", "temperature"]).groupby("datetime", as_index=False)["temperature"].mean()
    return frame.sort_values("datetime").reset_index(drop=True)


def interpolate_temperature(frame: pd.DataFrame, target_times: pd.DatetimeIndex) -> np.ndarray:
    source_time = frame["datetime"].astype("int64").to_numpy()
    values = np.interp(target_times.astype("int64"), source_time, frame["temperature"].to_numpy(dtype=float))
    return values.astype(np.float32)[:, None]


def environment_coverage_mask(frame: pd.DataFrame, target_times: pd.DatetimeIndex, max_gap_minutes: float) -> np.ndarray:
    """True where a target time is bracketed by sensor samples no more than max_gap_minutes apart."""
    source_time = frame["datetime"].astype("int64").to_numpy()
    target_time = np.asarray(target_times.astype("int64"))
    if max_gap_minutes <= 0:
        return np.ones(target_time.shape, dtype=bool)
    n = source_time.size
    right = np.clip(np.searchsorted(source_time, target_time, side="left"), 0, n - 1)
    left = np.clip(right - 1, 0, n - 1)
    exact = source_time[right] == target_time
    inside = (target_time > source_time[0]) & (target_time < source_time[-1])
    max_gap = pd.Timedelta(minutes=max_gap_minutes).value
    return exact | (inside & ((source_time[right] - source_time[left]) <= max_gap))


def continuous_segment_ids(times: pd.DatetimeIndex, expected_interval_minutes: int = 1) -> np.ndarray:
    """One ID per strictly continuous run on the regular grid; any missing row starts a new segment."""
    if expected_interval_minutes <= 0:
        raise ValueError("expected_interval_minutes must be positive")
    if len(times) == 0:
        return np.empty((0,), dtype=np.int64)
    gaps = np.r_[True, np.diff(times.asi8) != pd.Timedelta(minutes=expected_interval_minutes).value]
    return np.cumsum(gaps, dtype=np.int64) - 1


def lagged_temperature_differences(
    temperatures: np.ndarray,
    segment_ids: np.ndarray,
    lag_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return T(t) - T(t - lag) and the rows whose lagged observation lies in the same segment."""
    if lag_steps <= 0:
        raise ValueError("lag_steps must be positive")
    if temperatures.ndim != 2 or temperatures.shape[1] != 1:
        raise ValueError("temperatures must have shape [N, 1]")
    if segment_ids.shape != (temperatures.shape[0],):
        raise ValueError("segment_ids must align with temperatures")
    differences = np.zeros_like(temperatures)
    valid = np.zeros(temperatures.shape[0], dtype=bool)
    if lag_steps < temperatures.shape[0]:
        valid[lag_steps:] = segment_ids[lag_steps:] == segment_ids[:-lag_steps]
        differences[lag_steps:] = temperatures[lag_steps:] - temperatures[:-lag_steps]
    return differences, valid


def interleaved_block_assignment(
    block_ids: np.ndarray,
    train_frac: float,
    val_frac: float,
    cycle_blocks: int,
    random_state: int,
) -> np.ndarray:
    """Label rows 0/1/2 (train/val/test) so held-out blocks are spread over the whole recording.

    Every run of cycle_blocks consecutive non-empty blocks receives the split proportions, with the
    block positions shuffled per cycle, so each split sees every phase of the season.
    """
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be less than 1.0")
    n_val = max(1, int(round(val_frac * cycle_blocks)))
    n_test = max(1, int(round((1.0 - train_frac - val_frac) * cycle_blocks)))
    if n_val + n_test >= cycle_blocks:
        raise ValueError("split_cycle_blocks is too small to leave training blocks in every cycle")
    template = np.array([1] * n_val + [2] * n_test + [0] * (cycle_blocks - n_val - n_test), dtype=np.int8)

    unique_blocks, inverse = np.unique(block_ids, return_inverse=True)
    rng = np.random.default_rng(random_state)
    n_cycles = -(-unique_blocks.size // cycle_blocks)
    labels = np.concatenate([rng.permutation(template) for _ in range(n_cycles)])[: unique_blocks.size]
    return labels[inverse]


def purge_split_boundaries(times: pd.DatetimeIndex, assignment: np.ndarray, gap_minutes: float) -> np.ndarray:
    """Drop rows closer than gap_minutes to a higher-priority split (test > val > train).

    Neighbouring minutes are nearly identical, so without this gap the model is scored on
    held-out windows it has effectively seen during training.
    """
    assignment = assignment.copy()
    if gap_minutes <= 0:
        return assignment
    t = times.asi8
    gap = pd.Timedelta(minutes=gap_minutes).value
    for label in (1, 0):
        other = t[assignment > label]
        rows = np.flatnonzero(assignment == label)
        if other.size == 0 or rows.size == 0:
            continue
        pos = np.searchsorted(other, t[rows])
        after = other[np.minimum(pos, other.size - 1)] - t[rows]
        before = t[rows] - other[np.maximum(pos - 1, 0)]
        near = ((pos < other.size) & (after < gap)) | ((pos > 0) & (before < gap))
        assignment[rows[near]] = PURGED
    return assignment


def transform_spectra(spectra: np.ndarray, transform: str, training_indices: np.ndarray) -> tuple[np.ndarray, float]:
    """Compress spectral power (log10, floored at the 0.1th percentile of positive training power)."""
    if transform == "none":
        return spectra.astype(np.float32, copy=False), 0.0
    if transform != "log10":
        raise ValueError(f"Unsupported spectra transform: {transform}")
    training_spectra = spectra[training_indices]
    positive = training_spectra[training_spectra > 0]
    if positive.size == 0:
        raise ValueError("Spectra must contain positive power values for log10 preprocessing.")
    floor = float(np.percentile(positive, 0.1))
    return np.log10(np.maximum(spectra, floor)).astype(np.float32), floor


def standardize_from_training(values: np.ndarray, train_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize every column with training-row statistics; constant columns stay at zero."""
    train_values = values[train_indices].astype(np.float64, copy=False)
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    return ((values - mean) / scale).astype(np.float32), mean, scale


def block_split_indices(
    block_ids: np.ndarray,
    train_frac: float,
    val_frac: float,
    shuffle: bool = False,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Assign whole contiguous blocks to train/val/test (chronologically, or in seeded random order) so that each
    split's row count is as close as possible to its fraction."""
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be less than 1.0")
    block_ids = np.asarray(block_ids, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, block_ids[1:] != block_ids[:-1]])
    ends = np.r_[starts[1:], block_ids.size]
    n_blocks = starts.size
    if n_blocks < 3:
        raise ValueError("Need at least 3 contiguous blocks to create train/val/test splits.")
    order = np.random.default_rng(random_state).permutation(n_blocks) if shuffle else np.arange(n_blocks)
    cumulative = np.cumsum((ends - starts)[order])

    def boundary(target: int, lo: int, hi: int) -> int:
        """Number of leading blocks whose row count is closest to target, within [lo, hi]."""
        candidate = int(np.searchsorted(cumulative, target)) + 1
        options = sorted({min(max(c, lo), hi) for c in (candidate, candidate - 1)})
        return min(options, key=lambda k: abs((int(cumulative[k - 1]) if k > 0 else 0) - target))

    n_train = boundary(int(block_ids.size * train_frac), 1, n_blocks - 2)
    n_val = boundary(int(block_ids.size * (train_frac + val_frac)), n_train + 1, n_blocks - 1)

    def rows(blocks: np.ndarray) -> np.ndarray:
        return np.concatenate([np.arange(starts[b], ends[b]) for b in np.sort(blocks)]).astype(np.int64)

    return {"train": rows(order[:n_train]), "val": rows(order[n_train:n_val]), "test": rows(order[n_val:])}


def _assign_splits(args: argparse.Namespace, times: pd.DatetimeIndex, segment_id: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Split code of every row (0/1/2 = train/val/test, PURGED), the split block of every row, and the purge gap."""
    if args.split_block_hours > 0:
        split_block = np.asarray((times - times[0].normalize()) // pd.Timedelta(hours=args.split_block_hours), dtype=np.int64)
    elif args.split_mode == "interleaved":
        raise ValueError("--split-mode interleaved requires --split-block-hours > 0")
    else:
        split_block = segment_id
    gap = args.split_gap_minutes
    if gap is None:
        gap = (args.context_len + args.horizon) * args.expected_interval_minutes

    if args.split_reference:
        return reference_split_assignment(times, args.split_reference), split_block, float(gap)
    if args.split_mode == "interleaved":
        split = interleaved_block_assignment(split_block, args.train_frac, args.val_frac, args.split_cycle_blocks, args.split_random_state)
    else:
        blocks = block_split_indices(split_block, args.train_frac, args.val_frac, args.split_mode == "shuffled", args.split_random_state)
        split = np.full(len(times), PURGED, dtype=np.int8)
        for code, name in enumerate(SPLIT_NAMES):
            split[blocks[name]] = code
    return purge_split_boundaries(times, split.astype(np.int8), gap), split_block, float(gap)


def reference_split_assignment(times: pd.DatetimeIndex, reference_dir: Path) -> np.ndarray:
    """Copy the (already purged) split of every row from a reference prepared dataset by timestamp.

    Rows absent from the reference are purged, so datasets built from different recordings of the same period
    share exactly the same train/val/test rows (a model trained on the reference never sees their test rows).
    """
    with np.load(Path(reference_dir) / "prepared_dataset.npz") as reference:
        ref_times = reference["time"].astype("datetime64[ns]").astype(np.int64)
        ref_split = reference["split"].astype(np.int8)
    order = np.argsort(ref_times, kind="stable")
    ref_times, ref_split = ref_times[order], ref_split[order]
    t = np.asarray(times.asi8)
    pos = np.clip(np.searchsorted(ref_times, t), 0, ref_times.size - 1)
    return np.where(ref_times[pos] == t, ref_split[pos], PURGED).astype(np.int8)


def modality_metadata(freqs: np.ndarray, delta_minutes: int, spectra_transform: str) -> dict[str, dict]:
    """Description of every prepared modality, stored in prepare_config.json and read by beehive.dataset."""
    temperature_columns = ["T", f"dT {delta_minutes} min"]
    return {
        "spectra": {
            "label": "Sound spectrum",
            "kind": "spectrum",
            "columns": [f"{f:g} Hz" for f in freqs],
            "unit": "dB" if spectra_transform == "log10" else "power",
            "transform": spectra_transform,
        },
        "internal": {"label": "Internal temperature", "kind": "sequence", "columns": temperature_columns, "unit": "°C", "transform": "none"},
        "external": {"label": "External temperature", "kind": "sequence", "columns": temperature_columns, "unit": "°C", "transform": "none"},
    }


def prepare_dataset(args: argparse.Namespace) -> None:
    """Raw spectra + loggers -> prepared dataset in args.prepared_dir (see the module docstring for the format)."""
    spectra, times = load_spectra(args.spectra_dir, args.spectrum_channel, max_observations=args.max_observations)
    band, all_freqs = spectral_band(spectra.shape[1], args.spectra_sample_rate, args.spectra_min_hz, args.spectra_max_hz)
    spectra = spectra[:, band]
    freqs = all_freqs[band]
    spectra, times, recorded = bridge_recording_pauses(
        spectra, times, args.expected_interval_minutes, args.max_pause_minutes, fill=args.pause_fill
    )
    # Applied after bridging so an excluded period is never interpolated over; the gap then ends a segment.
    excluded = exclusion_mask(times, args.exclude_period)
    spectra, times, recorded = spectra[~excluded], times[~excluded], recorded[~excluded]
    if len(times) == 0:
        raise ValueError("--exclude-period removed every row")
    internal = load_environment(args.internal_dir, ["datetime", "temperature", "pressure", "humidity"])
    external = load_environment(
        args.external_dir,
        ["datetime", "temperature", "pressure", "humidity", "rainfall"],
        source_tz=args.external_clock_tz,
        target_tz=args.recording_tz,
    )

    overlap_start = max(internal["datetime"].min(), external["datetime"].min())
    overlap_end = min(internal["datetime"].max(), external["datetime"].max())
    keep = (times >= overlap_start) & (times <= overlap_end)
    spectra, times, recorded = spectra[keep], times[keep], recorded[keep]

    internal_absolute = interpolate_temperature(internal, times)
    external_absolute = interpolate_temperature(external, times)
    valid = (
        np.all(np.isfinite(spectra), axis=1)
        & np.isfinite(internal_absolute[:, 0])
        & np.isfinite(external_absolute[:, 0])
        & environment_coverage_mask(internal, times, args.max_env_gap_minutes)
        & environment_coverage_mask(external, times, args.max_env_gap_minutes)
    )
    spectra, times, recorded = spectra[valid], times[valid], recorded[valid]
    internal_absolute, external_absolute = internal_absolute[valid], external_absolute[valid]

    if args.temperature_delta_minutes % args.expected_interval_minutes != 0:
        raise ValueError("temperature_delta_minutes must be divisible by expected_interval_minutes")
    lag_steps = args.temperature_delta_minutes // args.expected_interval_minutes
    initial_segments = continuous_segment_ids(times, args.expected_interval_minutes)
    internal_delta, internal_ok = lagged_temperature_differences(internal_absolute, initial_segments, lag_steps)
    external_delta, external_ok = lagged_temperature_differences(external_absolute, initial_segments, lag_steps)
    keep = internal_ok & external_ok
    spectra, times, recorded = spectra[keep], times[keep], recorded[keep]
    internal_physical = np.hstack([internal_absolute[keep], internal_delta[keep]])
    external_physical = np.hstack([external_absolute[keep], external_delta[keep]])

    segment_id = continuous_segment_ids(times, args.expected_interval_minutes)
    split, split_block, split_gap_minutes = _assign_splits(args, times, segment_id)
    train = np.flatnonzero(split == 0)

    spectra_model, spectra_floor = transform_spectra(spectra, args.spectra_transform, train)
    model_values = {"spectra": spectra_model, "internal": internal_physical, "external": external_physical}
    scaled, scalers = {}, {}
    for name, values in model_values.items():
        scaled[name], scalers[f"{name}_mean"], scalers[f"{name}_scale"] = standardize_from_training(values, train)

    split_summary = []
    for code, name in enumerate(SPLIT_NAMES):
        rows = np.flatnonzero(split == code)
        n_windows = build_origins(segment_id, rows, args.context_len, args.horizon).size
        if n_windows == 0:
            raise ValueError(f"No {name} windows for context={args.context_len}, horizon={args.horizon}.")
        split_summary.append(
            f"{name}: {rows.size} rows, {n_windows} windows, {np.unique(split_block[rows]).size} blocks, "
            f"{times[rows[0]]} to {times[rows[-1]]}"
        )

    out = args.prepared_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "prepared_dataset.npz",
        time=times.to_numpy(dtype="datetime64[ns]"),
        segment_id=segment_id,
        split=split,
        split_block=split_block,
        recorded=recorded,
        spectra_freqs=freqs,
        internal_raw=internal_physical.astype(np.float32),
        external_raw=external_physical.astype(np.float32),
        **scaled,
    )
    np.savez(out / "scalers.npz", spectra_log10_floor=np.asarray(spectra_floor), **scalers)
    prepare_config = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items() if key in PREPARE_KEYS}
    prepare_config.update(
        split_gap_minutes=split_gap_minutes,
        rows=len(times),
        modalities=modality_metadata(freqs, args.temperature_delta_minutes, args.spectra_transform),
    )
    (out / "prepare_config.json").write_text(json.dumps(prepare_config, indent=2, ensure_ascii=False), encoding="utf-8")

    starts = np.flatnonzero(np.r_[True, segment_id[1:] != segment_id[:-1]])
    ends = np.r_[starts[1:], len(times)]
    pd.DataFrame(
        {"segment_id": segment_id[starts], "start": times[starts], "end": times[ends - 1], "rows": ends - starts}
    ).to_csv(out / "segments.csv", index=False)
    pd.DataFrame(
        {
            "datetime": times,
            "segment_id": segment_id,
            "split": np.asarray(("purged",) + SPLIT_NAMES)[split + 1],
            "recorded": recorded,
            "internal_temperature": internal_physical[:, 0],
            "external_temperature": external_physical[:, 0],
            f"internal_temperature_delta_{args.temperature_delta_minutes}m": internal_physical[:, 1],
            f"external_temperature_delta_{args.temperature_delta_minutes}m": external_physical[:, 1],
        }
    ).to_csv(out / "aligned_meta.csv", index=False)
    print(
        f"Prepared {len(times)} observations across {int(segment_id.max()) + 1} continuous segments; "
        f"spectra={spectra.shape} ({freqs[0]:.0f}-{freqs[-1]:.0f} Hz), temperature differentials over "
        f"{args.temperature_delta_minutes} min, spectra transform={args.spectra_transform}; "
        f"{int((~recorded).sum())} rows filled ({args.pause_fill}) across pauses <= {args.max_pause_minutes} min; "
        f"{int(excluded.sum())} grid rows excluded by --exclude-period {args.exclude_period or []}"
    )
    split_source = f"copied from {args.split_reference}" if args.split_reference else f"mode={args.split_mode}"
    print(
        f"Split {split_source}, purge gap={split_gap_minutes} min, {int((split == PURGED).sum())} rows purged\n  "
        + "\n  ".join(split_summary)
    )


def check_prepared_dataset(args: argparse.Namespace) -> None:
    """Warn when a reused dataset does not match the requested exclusion or was purged for shorter windows."""
    info_path = args.prepared_dir / "prepare_config.json"
    if not info_path.exists():
        raise FileNotFoundError(f"{info_path} not found; prepare the dataset first (drop --skip-prepare).")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if "modalities" not in info:
        raise ValueError(f"{args.prepared_dir} was prepared by an earlier code version; prepare it again.")
    if args.exclude_period is not None and info.get("exclude_period") != args.exclude_period:
        print(f"WARNING: --exclude-period {args.exclude_period} has no effect with --skip-prepare; the dataset was prepared with {info.get('exclude_period')}.")
    needed = (args.context_len + args.horizon) * args.expected_interval_minutes
    if info["split_gap_minutes"] < needed:
        print(
            f"WARNING: {args.prepared_dir} was purged with a {info['split_gap_minutes']} min gap, shorter than "
            f"context + horizon = {needed} min; held-out windows may overlap training windows in time."
        )
