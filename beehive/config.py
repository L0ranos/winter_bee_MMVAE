"""Command line of the bee-colony pipeline (``python run_nn.py --help``).

The defaults are the recommended colony-state representation configuration (CHANGES.md section 12.5):
MoPoE fusion without additional modality dropout, non-residual decoding of the whole 180-min context plus a
60-min forecast, beta 3e-2 with 0.1 nats of free bits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mmvae.loss import KL_SCOPES, LOSS_KINDS
from mmvae.model import FUSION_MODES

NEURAL_NETS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = NEURAL_NETS_ROOT.parents[1]
EXPERIMENT_ROOT = NEURAL_NETS_ROOT / "experiment"
SPLITS = ("train", "val", "test")
MODALITIES = ("spectra", "internal", "external")


def _probability(text: str) -> tuple[str, float]:
    name, _, value = text.partition("=")
    try:
        p = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected NAME=PROBABILITY, got '{text}'") from None
    if not name or not 0.0 <= p < 1.0:
        raise argparse.ArgumentTypeError(f"expected NAME=PROBABILITY with 0 <= PROBABILITY < 1, got '{text}'")
    return name, p


def _column_selection(text: str) -> tuple[str, list[str]]:
    name, _, keys = text.partition("=")
    if not name or not keys:
        raise argparse.ArgumentTypeError(f"expected MODALITY=COLUMN[,COLUMN...], got '{text}'")
    return name, [k.strip() for k in keys.split(",") if k.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multimodal colony-state VAE (sound spectrum + internal/external temperature): data preparation, "
        "training, evaluation, plots and latent export.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = parser.add_argument_group("input data and preparation (used when the dataset is (re)built)")
    g.add_argument("--spectra-dir", type=Path, default=REPO_ROOT / "Features" / "OVERWINTER_25_26" / "0060_0060", help="Folder with *_spectra_ch{N}_batch_*.npy and *_spectra_datetimes_batch_*.npy.")
    g.add_argument("--external-dir", type=Path, default=REPO_ROOT / "Features" / "ENV_DATA" / "EXTERNAL", help="External weather-station CSVs (datetime, temperature, pressure, humidity, rainfall).")
    g.add_argument("--internal-dir", type=Path, default=REPO_ROOT / "Features" / "ENV_DATA" / "INTERNAL", help="In-hive logger CSVs (datetime, temperature, pressure, humidity).")
    g.add_argument("--prepared-dir", type=Path, default=EXPERIMENT_ROOT / "prepared_data", help="Prepared dataset directory (written by preparation, read by all other stages).")
    g.add_argument("--spectrum-channel", type=int, default=1, help="Audio channel of the spectra batches.")
    g.add_argument("--spectra-transform", choices=("log10", "none"), default="log10", help="log10 compresses power (floored at the 0.1th percentile of positive training power) before standardisation.")
    g.add_argument("--spectra-sample-rate", type=float, default=4000.0, help="Audio sample rate (Hz) of the Welch spectra; defines the frequency of every bin.")
    g.add_argument("--spectra-min-hz", type=float, default=100.0, help="Drop spectral bins below this frequency (feature extraction high-passes the audio at 100 Hz).")
    g.add_argument("--spectra-max-hz", type=float, default=0.0, help="Drop spectral bins above this frequency; 0 keeps all bins up to Nyquist.")
    g.add_argument("--max-observations", type=int, default=0, help="Load at most this many spectra (smoke tests); 0 loads all.")
    g.add_argument("--expected-interval-minutes", type=int, default=1, help="Spacing of the regular recording grid.")
    g.add_argument("--max-pause-minutes", type=float, default=60.0, help="Recording pauses up to this long are filled per --pause-fill (recorded=False); longer pauses end a continuous segment.")
    g.add_argument("--pause-fill", choices=("hold", "linear"), default="hold", help="hold: repeat the last recorded spectrum (causal); linear: interpolate between the recordings around the pause (uses later audio).")
    g.add_argument("--temperature-delta-minutes", type=int, default=60, help="Lag of the temperature differentials dT = T(t) - T(t - lag).")
    g.add_argument("--max-env-gap-minutes", type=float, default=60.0, help="Drop rows whose temperature would be interpolated across a longer logger gap; 0 disables.")
    g.add_argument("--exclude-period", nargs=2, action="append", default=None, metavar=("START", "END"), help="Drop all rows with START <= time < END (recording clock) at preparation; repeat for several periods. 2025/26: 2025-11-01 2025-11-23 removes the faulty recording period.")
    # Pressure cross-correlation: the station matches the recorder in summer but runs 60 min ahead after the DST change.
    g.add_argument("--external-clock-tz", default="Etc/GMT-2", help="Fixed clock of the external station (Etc/GMT-2 = UTC+2); empty disables conversion.")
    g.add_argument("--recording-tz", default="Europe/Warsaw", help="DST-following clock of the recorder and internal logger.")

    g = parser.add_argument_group("splits (fixed at preparation)")
    g.add_argument("--split-mode", choices=("interleaved", "chronological", "shuffled"), default="interleaved", help="interleaved: every cycle of --split-cycle-blocks blocks gets the train/val/test fractions; chronological: last blocks held out; shuffled: random blocks.")
    g.add_argument("--train-frac", type=float, default=0.7, help="Fraction of blocks used for training.")
    g.add_argument("--val-frac", type=float, default=0.1, help="Fraction of blocks used for validation; the rest is test.")
    g.add_argument("--split-cycle-blocks", type=int, default=10, help="Blocks per interleaved cycle.")
    g.add_argument("--split-block-hours", type=float, default=24.0, help="Midnight-aligned blocks of this length are assigned to splits; 0 uses continuous segments (not with interleaved).")
    g.add_argument("--split-gap-minutes", type=float, default=None, help="Rows closer than this to a higher-priority split (test > val > train) are purged; default context-len + horizon.")
    g.add_argument("--split-random-state", type=int, default=42, help="Seed of the block assignment.")
    g.add_argument("--split-reference", type=Path, default=None, help="Prepared dataset whose (purged) split is copied row by row via the timestamp; rows absent from it are purged.")

    g = parser.add_argument_group("windows and modalities")
    g.add_argument("--context-len", type=int, default=180, help="Encoder context length C in samples (minutes).")
    g.add_argument("--horizon", type=int, default=60, help="Forecast length H in samples.")
    g.add_argument("--reconstruct-steps", type=int, default=180, help="R: the decoder also reconstructs the last R context steps (0 = forecast only; at most --context-len).")
    g.add_argument("--modalities", nargs="+", default=list(MODALITIES), help="Modalities the model is built for (any subset of the prepared ones).")
    g.add_argument("--columns", nargs="*", type=_column_selection, default=[], metavar="MODALITY=COLUMN[,COLUMN]", help="Restrict a modality to some of its features, matched by column name or its first word; e.g. internal=T external=T (absolute temperatures only) or internal=dT external=dT (differentials only).")

    g = parser.add_argument_group("model: experts")
    g.add_argument("--spectra-hidden-dim", type=int, default=128, help="Spectral expert LSTM width.")
    g.add_argument("--spectra-layers", type=int, default=2, help="Spectral expert LSTM depth.")
    g.add_argument("--spectra-conv-channels", type=int, nargs="+", default=[16, 32, 64], help="Channels of the stride-2 Conv1d layers over frequency (mirrored by the spectral head).")
    g.add_argument("--spectra-conv-kernel", type=int, default=5, help="Kernel size of the spectral (de)convolutions.")
    g.add_argument("--spectra-pooled-bins", type=int, default=16, help="Adaptive max-pool length after the spectral CNN.")
    g.add_argument("--spectra-bottleneck-dim", type=int, default=256, help="Linear+ReLU between the spectral CNN and its LSTM; 0 disables.")
    g.add_argument("--spectra-time-pool", type=int, default=3, help="Average spectral CNN features over end-aligned blocks of N frames before the LSTM.")
    g.add_argument("--spectra-min-var", type=float, default=0.0, help="Variance floor of the spectral expert's posterior (caps its PoE weight); 0 disables.")
    g.add_argument("--temperature-hidden-dim", type=int, default=32, help="Temperature expert LSTM width.")
    g.add_argument("--temperature-layers", type=int, default=1, help="Temperature expert LSTM depth.")
    g.add_argument("--temperature-min-var", type=float, default=0.005, help="Variance floor of the temperature experts' posteriors (caps their PoE weight); 0 disables.")
    g.add_argument("--expert-dropout", type=float, default=0.1, help="Dropout between stacked expert LSTM layers.")

    g = parser.add_argument_group("model: fusion and decoder")
    g.add_argument("--z-dim", type=int, default=64, help="Latent dimension.")
    g.add_argument("--fusion", choices=FUSION_MODES, default="mopoe", help="mopoe: every training row is decoded from a random modality subset's posterior; poe: always from all given modalities.")
    g.add_argument("--trunk-hidden-dim", type=int, default=192, help="Decoder trunk LSTM width.")
    g.add_argument("--trunk-layers", type=int, default=1, help="Decoder trunk LSTM depth.")
    g.add_argument("--trunk-dropout", type=float, default=0.25, help="Dropout on the trunk output (and between trunk layers).")
    g.add_argument("--head-hidden-dim", type=int, default=64, help="Temperature head LSTM width.")
    g.add_argument("--head-layers", type=int, default=1, help="Temperature head LSTM depth.")
    g.add_argument("--head-dropout", type=float, default=0.1, help="Dropout on the temperature head output.")
    g.add_argument("--step-features", type=int, default=16, help="Even number of sinusoidal step-offset features fed to the trunk; 0 disables.")
    g.add_argument("--residual", action="store_true", help="Residual decoding: predictions are offsets from each present modality's anchor (temperatures: last value; spectrum: mean of the last --spectra-anchor-frames frames). Better short-term forecasts, weaker shared representation.")
    g.add_argument("--spectra-anchor-frames", type=int, default=180, help="With --residual: spectral anchor = mean of the last N context frames.")

    g = parser.add_argument_group("loss (standardised units; total = sum over modalities + beta * KL)")
    g.add_argument("--recon-loss", choices=LOSS_KINDS, default="huber", help="Elementwise reconstruction loss.")
    g.add_argument("--reconstruction-step-weight", type=float, default=0.33, help="Weight of each reconstructed context step relative to a forecast step.")
    g.add_argument("--beta", type=float, default=3e-2, help="KL weight (KL is averaged over latent dimensions).")
    g.add_argument("--kl-free-bits", type=float, default=0.1, help="Per-dimension KL floor in nats.")
    g.add_argument("--kl-warmup-epochs", type=int, default=15, help="beta ramps linearly from 0 over this many epochs; 0 disables.")
    g.add_argument("--kl-scope", choices=KL_SCOPES, default="subsets", help="Posteriors the KL term regularises: every input subset's (MoPoE objective) or only the posterior of all given inputs.")
    g.add_argument("--spectra-loss-weight", type=float, default=1.5, help="Weight of the spectral term (mean over bins).")
    g.add_argument("--spectra-huber-delta", type=float, default=0.5, help="Huber delta of the spectral terms.")
    g.add_argument("--spectra-diff-weight", type=float, default=0.05, help="Weight of the spectral step-to-step difference term.")
    g.add_argument("--temperature-absolute-weight", type=float, default=3.0, help="Weight of the T column of each temperature modality.")
    g.add_argument("--temperature-delta-weight", type=float, default=5.0, help="Weight of the dT column of each temperature modality.")
    g.add_argument("--temperature-huber-delta", type=float, default=0.15, help="Huber delta of the temperature terms.")
    g.add_argument("--temperature-diff-weight", type=float, default=0.6, help="Weight of the temperature step-to-step difference term (mean over T and dT).")

    g = parser.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=80, help="Maximum epochs.")
    g.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    g.add_argument("--lr", type=float, default=2e-4, help="AdamW learning rate.")
    g.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW decoupled weight decay.")
    g.add_argument("--grad-clip", type=float, default=1.0, help="Gradient-norm clipping; 0 disables.")
    g.add_argument("--epoch-fraction", type=float, default=0.2, help="Share of the training windows drawn afresh for every epoch (neighbouring windows overlap almost completely).")
    g.add_argument("--train-blocks-fraction", type=float, default=1.0, help="Train on a random fraction of the training day blocks (learning curves; seeded by --split-random-state). Validation, test, baselines and climatology are unchanged.")
    g.add_argument("--lr-plateau-patience", type=int, default=4, help="Reduce the LR after this many epochs without validation improvement (after KL warm-up); 0 disables.")
    g.add_argument("--lr-plateau-factor", type=float, default=0.5, help="LR reduction factor.")
    g.add_argument("--early-stopping-patience", type=int, default=20, help="Stop after this many epochs without validation improvement; 0 disables.")
    g.add_argument("--modality-dropout", nargs="*", type=_probability, default=[], metavar="NAME=P", help="Per-batch probability of withholding a modality from the encoder, e.g. spectra=0.3. Redundant with --fusion mopoe (which already trains every subset); use it with --fusion poe.")
    g.add_argument("--val-windows", type=int, default=2048, help="Evenly spaced validation windows scored every epoch (the objective decodes every input subset); 0 = all.")
    g.add_argument("--train-eval-windows", type=int, default=2048, help="Also score the validation objective on this many training windows (train/validation gap diagnostic); 0 disables.")
    g.add_argument("--seed", type=int, default=42, help="Seed for weights, window sampling, dropout and latent sampling.")
    g.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Compute device.")

    g = parser.add_argument_group("evaluation, plots and latent export")
    g.add_argument("--eval-split", choices=SPLITS, default="test", help="Split scored by the evaluation and the plots. Compare configurations on val; report test once.")
    g.add_argument("--eval-batch-size", type=int, default=256, help="Windows per inference batch.")
    g.add_argument("--max-eval-windows", type=int, default=4096, help="Evenly spaced --eval-split windows scored by the evaluation tables; 0 = all.")
    g.add_argument("--season-start", default="01.01", help="Start of the season reconstruction plots (05_*): DD.MM (first such day on or after the first recorded day) or a date such as 2026-01-15; empty = start of the data.")
    g.add_argument("--season-end", default="01.03", help="End (exclusive) of the season plots: DD.MM (first such day after the start) or a date; empty = end of the data.")
    g.add_argument("--season-bin-minutes", type=float, default=60.0, help="Time-bin width (minutes) of the season plots.")
    g.add_argument("--season-origin-stride", type=int, default=10, help="The season plots reconstruct the state every N minutes.")
    g.add_argument("--scatter-points", type=int, default=5000, help="Windows shown in the reconstruction scatter plot (06).")
    g.add_argument("--latent-windows", type=int, default=0, help="--eval-split windows used by the latent plots (evenly spaced); 0 = all.")
    g.add_argument("--latent-probe-windows", type=int, default=20000, help="Training windows (evenly spaced) the linear probes are fitted on.")
    g.add_argument("--latent-tsne-windows", type=int, default=12000, help="Windows embedded by t-SNE.")
    g.add_argument("--latent-tsne-perplexity", type=float, default=50.0, help="t-SNE perplexity.")
    g.add_argument("--latent-bootstrap", type=int, default=200, help="Day-block bootstrap resamples for the probe confidence intervals; 0 = none.")
    g.add_argument("--skip-latent-plots", action="store_true", help="Skip the latent-space plots (07-13).")
    g.add_argument("--export-latents", action="store_true", help="Write latents.npz: posteriors of every window of every split.")

    g = parser.add_argument_group("outputs and pipeline control")
    g.add_argument("--models-dir", type=Path, default=EXPERIMENT_ROOT / "run" / "models", help="Checkpoints, history.csv and run_config.json.")
    g.add_argument("--output-dir", type=Path, default=EXPERIMENT_ROOT / "run" / "plots", help="Evaluation tables, plots and latents.")
    g.add_argument("--skip-prepare", action="store_true", help="Reuse the dataset in --prepared-dir.")
    g.add_argument("--prepare-only", action="store_true", help="Build the dataset and stop.")
    g.add_argument("--skip-train", action="store_true", help="Reuse models-dir/model_best.pt (its architecture, context and horizon are used).")
    g.add_argument("--skip-evaluate", action="store_true", help="Skip the evaluation tables.")
    g.add_argument("--skip-plots", action="store_true", help="Skip all plots.")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    problems = []
    if args.context_len <= 0 or args.horizon <= 0:
        problems.append("--context-len and --horizon must be > 0")
    if not 0 <= args.reconstruct_steps <= args.context_len:
        problems.append("--reconstruct-steps must be between 0 and --context-len")
    if args.kl_free_bits < 0:
        problems.append("--kl-free-bits must be >= 0")
    if len(set(args.modalities)) != len(args.modalities):
        problems.append("--modalities lists a modality twice")
    if not 0.0 < args.train_blocks_fraction <= 1.0:
        problems.append("--train-blocks-fraction must be in (0, 1]")
    if problems:
        parser.error("; ".join(problems))
    args.modality_dropout = dict(args.modality_dropout)
    args.columns = dict(args.columns)
    return args
