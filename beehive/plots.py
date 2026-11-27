"""Core figures (PNG + PDF in --output-dir). Every figure loops over the model's modalities: modalities with more than
``MAX_COLUMNS_SHOWN`` features (the spectrum) are drawn as images, the others feature by feature as lines.

01_training_history            losses, KL and per-modality validation terms per epoch, with the selected epoch
02_forecast_example            one --eval-split window: observed vs reconstructed context and forecast
03_skill_by_inputs             forecast and reconstruction skill of every output from every combination of inputs
04_error_by_step               MSE per decoded step (reconstruction and forecast) vs persistence and linear
                               (03/04 are drawn from this run's evaluation and skipped without it)
05_season_<modality>           step-0 reconstruction of a modality withheld from the encoder, over the season range
06_reconstruction_scatter      observed vs cross-modally reconstructed values (step 0) on --eval-split windows
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

from mmvae import Evaluation, build_origins, modality_subsets, vae_method  # noqa: E402

from .run import MAX_COLUMNS_SHOWN, Run, inputs_label  # noqa: E402

PNG_DPI = 300
PALETTE = ("tab:purple", "tab:red", "tab:blue", "tab:green", "tab:orange", "tab:brown", "tab:pink", "tab:olive")


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=PNG_DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def style(ax: plt.Axes) -> None:
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=9)


def is_image(run: Run, name: str) -> bool:
    return run.info(name).dim > MAX_COLUMNS_SHOWN


def color(run: Run, name: str) -> str:
    return PALETTE[run.names.index(name) % len(PALETTE)]


_DIFFERENCE = re.compile(r"^dT\s+(\d+(?:\.\d+)?)\s*min$")


def column_scale(info, j: int) -> float:
    """Factor turning column ``j`` (physical units) into its displayed unit: dT over N minutes -> rate per hour."""
    match = _DIFFERENCE.match(str(info.columns[j]))
    return 60.0 / float(match.group(1)) if match else 1.0


def column_unit(info, j: int | None = None) -> str:
    if j is not None and _DIFFERENCE.match(str(info.columns[j])):
        return f"{info.unit}/h"
    return info.unit


def column_quantity(info, j: int | None = None) -> str:
    """Physical quantity shown on an axis, e.g. 'Internal temperature' or 'Internal temperature rate of change'."""
    if j is None:
        return "Mean sound level" if info.unit == "dB" else f"{info.label} band mean"
    if _DIFFERENCE.match(str(info.columns[j])):
        return f"{info.label} differential"
    return info.label


def axis_label(info, j: int | None = None) -> str:
    return f"{column_quantity(info, j)} [{column_unit(info, j)}]"


# ---------------------------------------------------------------------------------------------------------------------
# 01 training history
# ---------------------------------------------------------------------------------------------------------------------
def plot_training_history(history_path: Path, path: Path) -> None:
    h = pd.read_csv(history_path)
    best = int(h.loc[h["val_loss"].idxmin(), "epoch"])
    last = int(h["epoch"].iloc[-1])
    per_modality = [c for c in h.columns if c.startswith("val_recon_") and c != "val_recon_joint"]
    panels = (
        ("Objective (validation at full beta)", [("train_loss", "training"), ("val_loss", "validation")]),
        ("KL per latent dimension (nats)", [("train_kl", "training"), ("val_kl", "validation")]),
        ("Reconstruction + forecast loss", [("train_recon", "training (sampled subsets)"), ("val_recon", "validation, mean over input subsets"),
                                            ("val_recon_joint", "validation, all inputs"), ("train_eval_recon", "training windows, eval mode")]),
        ("Validation loss per output modality", [(c, c[len("val_recon_"):]) for c in per_modality]),
    )
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), constrained_layout=True)
    for ax, (title, series) in zip(axes, panels):
        for key, label in series:
            if key in h:
                ax.plot(h["epoch"], h[key], linewidth=1.8, label=label)
        if last > best:
            ax.axvspan(best, last, color="0.5", alpha=0.12, lw=0)
        ax.axvline(best, color="tab:green", linestyle="--", label=f"selected epoch {best}")
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=8)
        style(ax)
    save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# 02 forecast example
# ---------------------------------------------------------------------------------------------------------------------
def plot_forecast_example(run: Run, path: Path) -> None:
    origins = run.origins()
    origin = origins[origins.size // 2 : origins.size // 2 + 1]
    decoded_steps = run.model.steps(run.horizon).numpy()
    observed_steps = np.arange(-run.context_len + 1, run.horizon + 1)
    prediction = {n: v[0] for n, v in run.predict(origin).items()}
    observed = {n: v[0] for n, v in run.data.windows(origin, int(observed_steps[0]), run.horizon).items()}

    # One image row each for observed and decoded image modalities, one line row per feature of the others.
    rows = []
    for name in run.names:
        if is_image(run, name):
            rows += [("observed", name, None), ("decoded", name, None)]
        else:
            rows += [("line", name, j) for j in range(run.info(name).dim)]
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 2.6 * len(rows)), sharex=True, constrained_layout=True, squeeze=False)
    for ax, (kind, name, j) in zip(axes[:, 0], rows):
        info = run.info(name)
        if kind in ("observed", "decoded"):
            values = info.to_physical(observed[name] if kind == "observed" else prediction[name])
            steps = observed_steps if kind == "observed" else decoded_steps
            lo, hi = np.percentile(info.to_physical(observed[name]), [1, 99])
            image = ax.imshow(values.T, aspect="auto", origin="lower", cmap="viridis", vmin=lo, vmax=hi,
                              extent=[steps[0] - 0.5, steps[-1] + 0.5, 0, info.dim])
            ticks = np.linspace(0, info.dim - 1, 5).astype(int)
            ax.set_yticks(ticks + 0.5, labels=[info.columns[t] for t in ticks])
            ax.set_title(f"{info.label}, {kind}" + (" (steps <= 0 reconstruct the context, > 0 forecast)" if kind == "decoded" else ""))
            fig.colorbar(image, ax=ax, pad=0.01, label=info.unit)
        else:
            col = slice(j, j + 1)
            ax.plot(observed_steps, info.to_physical(observed[name][:, col], col)[:, 0], color="black", linewidth=1.4, label="observed")
            ax.plot(decoded_steps, info.to_physical(prediction[name][:, col], col)[:, 0], color=color(run, name), linewidth=1.4, label="VAE (all inputs)")
            last = info.to_physical(observed[name][run.context_len - 1, col], col)[0]
            ax.plot([1, run.horizon], [last, last], color="0.5", linestyle="--", label="persistence")
            ax.set(title=f"{info.label}: {info.columns[j]}", ylabel=info.unit)
            ax.legend(fontsize=8, loc="upper left")
            style(ax)
        ax.axvline(0.5, color="0.4", linewidth=0.8)
    axes[-1, 0].set_xlabel("Minutes relative to the last context step")
    save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# 03 skill by inputs, 04 error by step
# ---------------------------------------------------------------------------------------------------------------------
def plot_skill_by_inputs(run: Run, ev: Evaluation, path: Path) -> None:
    conditions = modality_subsets(run.names)
    scopes = [("forecast", "Forecast skill, steps 1..H")] + ([("reconstruction", "Reconstruction skill, last R context steps")] if run.reconstruct_steps else [])
    fig, axes = plt.subplots(1, len(scopes), figsize=(1.6 * len(conditions) * len(scopes) + 3, 0.7 * len(run.names) + 3), constrained_layout=True, squeeze=False)
    for ax, (scope, title) in zip(axes[0], scopes):
        skill = np.array([[ev.skill(vae_method(c), n, scope) for c in conditions] for n in run.names])
        image = ax.imshow(skill, cmap="RdYlGn", vmin=-1, vmax=1)
        for (r, c), value in np.ndenumerate(skill):
            ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(len(conditions)), labels=[inputs_label(c).replace(" + ", "\n+ ") for c in conditions], fontsize=8)
        ax.set_yticks(range(len(run.names)), labels=[run.info(n).label for n in run.names])
        ax.set(title=title, xlabel="Encoder inputs", ylabel="Output")
        fig.colorbar(image, ax=ax, pad=0.01, label="1 - MSE / climatology")
    save(fig, path)


def plot_error_by_step(run: Run, ev: Evaluation, path: Path) -> None:
    fig, axes = plt.subplots(1, len(run.names), figsize=(5.5 * len(run.names), 4.3), constrained_layout=True, squeeze=False)
    methods = [(vae_method(run.names), "VAE, all inputs", "black", "-")]
    methods += [(vae_method((n,)), f"VAE, {n} only", color(run, n), "-") for n in run.names if len(run.names) > 1]
    methods += [("persistence", "persistence", "0.5", "--"), ("linear", "linear one-step", "0.5", ":")]
    for ax, name in zip(axes[0], run.names):
        for method, label, c, ls in methods:
            if method in ev.sse:
                ax.plot(ev.steps, ev.curve(method, name), color=c, linestyle=ls, linewidth=1.4, label=label)
        ax.axvline(0.5, color="0.6", linewidth=0.8)
        ax.set(title=run.info(name).label, xlabel="Step (<= 0: reconstruction, > 0: forecast)", ylabel="MSE (standardised)")
        ax.legend(fontsize=8)
        style(ax)
    save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# 05 season reconstruction, 06 scatter
# ---------------------------------------------------------------------------------------------------------------------
def season_range(times: np.ndarray, start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Resolve --season-start/--season-end to [start, end): a date/time, DD.MM (start: first such day on or after the
    first recorded day; end: first such day after the start), or empty (the data bound)."""
    first, last = pd.Timestamp(times[0]), pd.Timestamp(times[-1])

    def parse(value: str, after: pd.Timestamp, strictly_after: bool) -> pd.Timestamp | None:
        value = (value or "").strip()
        if not value:
            return None
        match = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.?", value)
        if not match:
            return pd.Timestamp(value)
        stamp = pd.Timestamp(year=after.year, month=int(match[2]), day=int(match[1]))
        if stamp < after or (strictly_after and stamp == after):
            stamp = stamp.replace(year=stamp.year + 1)
        return stamp

    lo = parse(start, first.normalize(), False) or first
    hi = parse(end, lo, True) or last + pd.Timedelta(minutes=1)
    if lo >= hi:
        raise ValueError(f"Season plot range is empty: {lo} .. {hi}")
    return lo, hi


def _bin_means(times: np.ndarray, values: np.ndarray, start: int, width: int, n_bins: int) -> np.ndarray:
    """Mean of values per time bin ([n_bins] or [n_bins, D]); NaN where a bin is empty. times must be sorted."""
    idx = (times.astype("datetime64[ns]").astype(np.int64) - start) // width
    keep = (idx >= 0) & (idx < n_bins)
    idx, values = idx[keep], values[keep]
    out = np.full((n_bins, *values.shape[1:]), np.nan)
    if idx.size:
        first = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
        counts = np.diff(np.r_[first, idx.size]).reshape(-1, *([1] * (values.ndim - 1)))
        out[idx[first]] = np.add.reduceat(values, first, axis=0) / counts
    return out


def _shade_split(ax: plt.Axes, run: Run, label: bool, outline: bool = False, edge: str = "white") -> None:
    """Grey spans over the --eval-split blocks (outline: unfilled full-height boxes, for images)."""
    rows = run.data.splits[run.args.eval_split]
    if rows.size == 0:
        return
    breaks = np.flatnonzero(np.diff(rows) != 1)
    for i, (s, e) in enumerate(zip(rows[np.r_[0, breaks + 1]], rows[np.r_[breaks, rows.size - 1]])):
        style_kw = dict(facecolor="none", edgecolor=edge, linewidth=1.2, linestyle="--", zorder=3) if outline else dict(color="0.45", alpha=0.3, lw=0, zorder=0)
        ax.axvspan(mdates.date2num(run.dataset.times[s]), mdates.date2num(run.dataset.times[e]),
                   label=f"{run.args.eval_split} (held out)" if label and i == 0 else None, **style_kw)


def _withheld_conditions(run: Run, name: str) -> list[tuple[str, ...]]:
    """Encoder inputs that exclude ``name``: all other modalities together, then each other modality alone."""
    others = tuple(n for n in run.names if n != name)
    return [others] + ([(n,) for n in others] if len(others) > 1 else [])


def plot_season(run: Run, output_dir: Path) -> None:
    args = run.args
    window = season_range(run.dataset.times, args.season_start, args.season_end)
    times_all = run.dataset.times
    origins = build_origins(run.data.segment_ids, np.arange(times_all.size), run.context_len, 0)
    origin_times = pd.DatetimeIndex(times_all[origins])
    origins = origins[(origin_times >= window[0]) & (origin_times < window[1])][:: max(1, args.season_origin_stride)]
    if origins.size == 0:
        print(f"Skipping the season plots: no windows between {window[0]} and {window[1]}.")
        return
    held_out = np.isin(origins, run.data.splits[args.eval_split])
    width = int(pd.Timedelta(minutes=args.season_bin_minutes).value)
    start = window[0].value
    n_bins = max(1, -(-(window[1].value - start) // width))
    centres = (start + (np.arange(n_bins) + 0.5) * width).astype("datetime64[ns]")
    rows = np.flatnonzero((pd.DatetimeIndex(times_all) >= window[0]) & (pd.DatetimeIndex(times_all) < window[1]))
    label = f"{window[0]:%d.%m.%Y} - {window[1] - pd.Timedelta(minutes=1):%d.%m.%Y}"
    print(f"Season reconstruction {label}: {origins.size} windows")

    for name in run.names:
        info = run.info(name)
        conditions = _withheld_conditions(run, name)
        recon = {c: run.predict(origins, inputs=c, keep_steps=[0], horizon=0)[name][:, 0] for c in conditions}
        observed_rows = info.to_physical(run.data.arrays[name][rows])
        observed_at_origins = info.to_physical(run.data.arrays[name][origins])
        if is_image(run, name):
            recon[run.names] = run.predict(origins, keep_steps=[0], horizon=0)[name][:, 0]
            main = info.to_physical(recon[conditions[0]])
            observed = _bin_means(times_all[rows], observed_rows, start, width, n_bins)
            reconstructed = _bin_means(times_all[origins], main, start, width, n_bins)
            error = reconstructed - observed
            freqs = run.dataset.spectra_freqs if info.dim == run.dataset.spectra_freqs.size else np.arange(info.dim)
            lo, hi = np.nanpercentile(observed, [1, 99])
            lim = float(np.nanpercentile(np.abs(error), 99))
            fig, axes = plt.subplots(4, 2, figsize=(18, 15), constrained_layout=True, width_ratios=[1, 0.012], height_ratios=[1, 1, 1, 0.8])
            extent = [mdates.date2num(window[0]), mdates.date2num(window[1]), freqs[0], freqs[-1]]
            for r, (values, title, cmap, vmin, vmax, unit) in enumerate((
                (observed, "observed", "viridis", lo, hi, f"Sound level [{info.unit}]"),
                (reconstructed, f"reconstructed from {inputs_label(conditions[0])} only", "viridis", lo, hi, f"Sound level [{info.unit}]"),
                (error, "reconstruction error", "coolwarm", -lim, lim, f"Reconstruction error [{info.unit}]"),
            )):
                ax = axes[r, 0]
                image = ax.imshow(values.T, aspect="auto", origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
                _shade_split(ax, run, label=r == 0, outline=True, edge="black" if cmap == "coolwarm" else "white")
                ax.set(title=f"{info.label}, {title}", ylabel="Frequency [Hz]")
                ax.xaxis_date()
                fig.colorbar(image, cax=axes[r, 1], label=unit)
            axes[0, 0].legend(loc="upper right", fontsize=9)
            ax = axes[3, 0]
            axes[3, 1].set_visible(False)
            _shade_split(ax, run, label=True)
            ax.plot(centres, _bin_means(times_all[rows], observed_rows.mean(axis=1), start, width, n_bins), color="black", linewidth=1.0, label="observed")
            for i, (cond, values) in enumerate(recon.items()):
                physical = info.to_physical(values)
                mae = float(np.mean(np.abs(physical[held_out] - observed_at_origins[held_out]))) if held_out.any() else np.nan
                ax.plot(centres, _bin_means(times_all[origins], physical.mean(axis=1), start, width, n_bins), linewidth=0.9, color=PALETTE[i % len(PALETTE)],
                        label=f"from {inputs_label(cond)} ({args.eval_split} per-feature MAE {mae:.2f} {info.unit})")
            ax.set(title="Band mean", ylabel=axis_label(info), xlabel="Time")
            ax.legend(fontsize=8, loc="upper left", ncol=2)
            style(ax)
            for a in axes[:, 0]:
                a.set_xlim(extent[0], extent[1])
        else:
            fig, axes = plt.subplots(info.dim, 1, figsize=(18, 3.4 * info.dim), sharex=True, constrained_layout=True, squeeze=False)
            for j, ax in enumerate(axes[:, 0]):
                scale = column_scale(info, j)
                _shade_split(ax, run, label=j == 0)
                ax.plot(centres, _bin_means(times_all[rows], scale * observed_rows[:, j], start, width, n_bins), color="black", linewidth=1.0, label="observed")
                for i, (cond, values) in enumerate(recon.items()):
                    physical = scale * info.to_physical(values[:, j : j + 1], slice(j, j + 1))[:, 0]
                    mae = float(np.mean(np.abs(physical[held_out] - scale * observed_at_origins[held_out, j]))) if held_out.any() else np.nan
                    ax.plot(centres, _bin_means(times_all[origins], physical, start, width, n_bins), linewidth=0.9, color=PALETTE[i % len(PALETTE)],
                            label=f"from {inputs_label(cond)} ({args.eval_split} MAE {mae:.3f} {column_unit(info, j)})")
                ax.set(title=f"{info.label}: {info.columns[j]}", ylabel=axis_label(info, j))
                ax.legend(fontsize=8, loc="upper left", ncol=2)
                style(ax)
            axes[-1, 0].set_xlim(mdates.date2num(window[0]), mdates.date2num(window[1]))
            axes[-1, 0].set_xlabel("Time")
        save(fig, output_dir / f"05_season_{name}.png")


def plot_reconstruction_scatter(run: Run, path: Path) -> None:
    origins = run.origins(horizon=0, max_windows=run.args.scatter_points)
    panels = [(n, j) for n in run.names if not is_image(run, n) for j in range(run.info(n).dim)]
    if not panels or origins.size == 0:
        return
    recon = {n: run.predict(origins, inputs=_withheld_conditions(run, n)[0], keep_steps=[0], horizon=0)[n][:, 0] for n in {p[0] for p in panels}}
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.2), constrained_layout=True, squeeze=False)
    for ax, (name, j) in zip(axes[0], panels):
        info = run.info(name)
        cols = slice(j, j + 1)
        scale, unit = column_scale(info, j), column_unit(info, j)
        observed = scale * info.to_physical(run.data.arrays[name][origins, cols], cols)[:, 0]
        reconstructed = scale * info.to_physical(recon[name][:, cols], cols)[:, 0]
        ax.scatter(observed, reconstructed, s=5, alpha=0.35, color=color(run, name), edgecolors="none", rasterized=True)
        lo, hi = min(observed.min(), reconstructed.min()), max(observed.max(), reconstructed.max())
        ax.plot([lo, hi], [lo, hi], color="0.4", linestyle="--", linewidth=1.0)
        quantity = column_quantity(info, j)
        quantity = quantity[0].lower() + quantity[1:]
        ax.set(title=f"{info.label}: {info.columns[j]}\nfrom {inputs_label(_withheld_conditions(run, name)[0])}: "
                     f"R² {r2_score(observed, reconstructed):.3f}, MAE {np.mean(np.abs(reconstructed - observed)):.3f} {unit}",
               xlabel=f"Observed {quantity} [{unit}]", ylabel=f"Reconstructed {quantity} [{unit}]")
        ax.set_aspect("equal", adjustable="datalim")
        style(ax)
    save(fig, path)


def plot_experiment(run: Run, evaluation: Evaluation | None = None) -> None:
    """Figures 01-06. Figures 03/04 need this run's evaluation (they are skipped with --skip-evaluate)."""
    out = run.args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    history = run.args.models_dir / "history.csv"
    if history.exists():
        plot_training_history(history, out / "01_training_history.png")
    plot_forecast_example(run, out / "02_forecast_example.png")
    if evaluation is not None:
        plot_skill_by_inputs(run, evaluation, out / "03_skill_by_inputs.png")
        plot_error_by_step(run, evaluation, out / "04_error_by_step.png")
    else:
        print("Skipping plots 03/04: they need the evaluation of this run (drop --skip-evaluate).")
    if run.reconstruct_steps > 0 and len(run.names) > 1:
        plot_season(run, out)
        plot_reconstruction_scatter(run, out / "06_reconstruction_scatter.png")
    print(f"Saved plots to {out.resolve()}")
