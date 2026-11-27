# Multimodal colony-state VAE

A multimodal sequence variational autoencoder that turns a time window of a wintering honey-bee colony into one
latent **colony state**. The current modalities are the **hive sound spectrum**, the **internal (in-hive)
temperature** and the **external temperature**. From that state the decoder

1. **reconstructs** the last *R* minutes of every modality, including modalities the encoder did not see
   (cross-modal reconstruction), and
2. **forecasts** every modality over the next *H* minutes.

The model accepts **any subset of its modalities** at inference: a window with only sound, or sound and weather,
gives a state in the same latent space.

The code is split into a reusable, data-agnostic network package (`mmvae`) and the bee-colony application
(`beehive`).

## Quick start

All commands run from this folder (Python ≥ 3.10, PyTorch, NumPy, pandas, SciPy, scikit-learn, matplotlib,
openpyxl for the study workbook).

```powershell
$PY = "python"
$RAW = "--spectra-dir", "WinterBeeData\spectra", "--internal-dir", "WinterBeeData\internal", "--external-dir", "WinterBeeData\external"
$DS = "experiment\prepared_data"
$RUN = "experiment\run"

# Every option with its default (the defaults are the recommended configuration)
& $PY run_nn.py --help

# 1. Prepare the dataset once. Splits, scalers and excluded periods are fixed here.
& $PY run_nn.py --prepare-only --prepared-dir $DS @RAW --exclude-period 2025-11-01 2025-11-23

# 2. Train, evaluate, plot and export latents
& $PY run_nn.py --skip-prepare --prepared-dir $DS `
    --models-dir $RUN\models --output-dir $RUN\plots --export-latents

# 3. Re-evaluate / re-plot a trained model (architecture, context and horizon come from the checkpoint)
& $PY run_nn.py --skip-prepare --skip-train --prepared-dir $DS `
    --models-dir $RUN\models --output-dir $RUN\plots

# 4. A model of a subset of the modalities, e.g. sound + hive temperature only
& $PY run_nn.py --skip-prepare --prepared-dir $DS --modalities spectra internal `
    --models-dir $RUN\models_si --output-dir $RUN\plots_si

# 5. Restrict modalities to some of their features, e.g. absolute temperatures only (no dT)
& $PY run_nn.py --skip-prepare --prepared-dir $DS --columns internal=T external=T `
    --models-dir $RUN\models_abs --output-dir $RUN\plots_abs

# 6. The study (see "Study battery")
.\study_colony_state.bat
```

Without `--skip-prepare`, the dataset in `--prepared-dir` is rebuilt first; pass the raw-data folders
(`WinterBeeData\...`, as in step 1) whenever the dataset is built, because the built-in defaults of `--spectra-dir`,
`--internal-dir` and `--external-dir` point outside this folder. Stages can be skipped with
`--skip-train`, `--skip-evaluate`, `--skip-plots` and `--skip-latent-plots`; `--prepare-only` stops after
preparation. Figures 03/04 are drawn from the evaluation of the same run, so `--skip-evaluate` also skips them.
When comparing configurations, evaluate with `--eval-split val` and report the test split once, for
the chosen configuration only.

## Project layout

```
MMVAE_WINTER_BEES/
├── run_nn.py            entry point (beehive pipeline)
├── study_colony_state.bat  the study battery (see "Study battery")
├── mmvae/               generic multimodal sequence VAE: knows nothing about bees, files or units
│   ├── modality.py      ModalitySpec (one modality) and the registry of modality kinds
│   ├── networks.py      experts (encoders) and decoder heads of each kind
│   ├── model.py         ModelConfig, product of experts, decoder trunk, MultimodalVAE, KL
│   ├── loss.py          LossConfig, per-modality reconstruction/forecast loss
│   ├── windows.py       SequenceData (aligned arrays + segments + splits), window origins, GPU window loader
│   ├── training.py      TrainConfig, training loop, validation objective, checkpoints, history
│   ├── evaluation.py    errors for every input subset + persistence/linear baselines; predict()
│   ├── latent.py        posteriors of all input subsets, latent diagnostics, latents.npz
│   └── checkpoint.py    save/load (model configuration + weights + metadata)
├── beehive/             the bee-colony application
│   ├── config.py        command line (all defaults)
│   ├── data_prep.py     raw spectra + logger CSVs -> prepared dataset
│   ├── dataset.py       prepared dataset -> SequenceData + physical units (ModalityInfo)
│   ├── modalities.py    this project's ModalitySpecs and the configs built from the command line
│   ├── pipeline.py      prepare -> train -> evaluate -> plots -> latent export
│   ├── run.py           what the report and plots share (model, data, window settings)
│   ├── report.py        evaluation tables, eval_summary.csv
│   ├── plots.py         figures 01-06
│   ├── latent_plots.py  figures 07-13, latent_summary.csv
│   └── collect.py       merges the results of many runs into study-wide tables and study_efficacy.xlsx
├── WinterBeeData/       raw inputs: spectra\, internal\, external\ (see "Data")
└── experiment/          prepared datasets (prepared_study\main, \chrono) and study runs (study_colony_state\)
```

`mmvae` never imports `beehive`. Everything bee-specific (file formats, clocks, the spectral band, physical
units, figure labels, command-line flags) lives in `beehive`.

## Data

### Raw data (`WinterBeeData/`)

The raw data come from the WinterBee-1.0 release. Copy the contents of its `WinterBeeData\` folder (`external\`,
`internal\`, `spectra\`) into this folder's `WinterBeeData\`; the release's top-level files
(`Files_description.txt`, `example_spectra.png`, `read_example_data.py`) are not needed. Expected layout:

```
WinterBeeData/
├── external/
│   └── WinterBeeExternal.csv                    weather station
├── internal/
│   └── WinterBeeInternal.csv                    in-hive logger
└── spectra/
    ├── WinterBee_spectra_ch1_batch_0.npy … WinterBee_spectra_ch1_batch_7.npy
    └── WinterBee_spectra_datetimes_batch_0.npy … WinterBee_spectra_datetimes_batch_7.npy
```

The spectra files must sit directly in `spectra\` (that folder is not searched recursively); every
`*_spectra_ch1_batch_N.npy` needs its matching `*_spectra_datetimes_batch_N.npy`. All `*.csv` files under
`internal\` and `external\` are read.

* Spectra: 2-channel audio, high-pass filtered at 100 Hz, resampled to 4 kHz, one Welch power spectrum
  (`nperseg=800`) per 60 s window: **one 401-bin spectrum (0–2000 Hz, 5 Hz resolution) per minute**, saved in
  batches with its start time.
* Internal logger CSV (`datetime, temperature, pressure, humidity`, 1 sample/min) on the recorder's local clock;
  external station CSV (`datetime, temperature, pressure, humidity, rainfall`, 1 sample/min) on a fixed UTC+2 clock.

### Preparation (`beehive/data_prep.py`)

1. Load the spectra of `--spectrum-channel`, pair every spectra batch with its datetime file by name, sort by time,
   drop duplicate timestamps.
2. Keep the bins in `[--spectra-min-hz, --spectra-max-hz]` (default 100–2000 Hz, 381 bins; the bins below 100 Hz
   hold only the high-pass roll-off).
3. Put the spectra on the 1-minute grid. Pauses up to `--max-pause-minutes` are filled by repeating the last
   recording (`--pause-fill hold`, causal; rows flagged `recorded=False`); longer pauses end a continuous segment.
4. Drop rows inside `--exclude-period` (after step 3, so an excluded period is never filled over).
5. Convert the external clock to the recording clock, interpolate both temperatures onto the grid, drop rows
   bracketed by a logger gap longer than `--max-env-gap-minutes`.
6. Add ΔT = T(t) − T(t − `--temperature-delta-minutes`) within segments.
7. Assign midnight-aligned day blocks to train/val/test (`interleaved`: every cycle of 10 blocks gets the 70/10/20
   proportions, so all splits cover the whole season) and **purge** rows closer than context + horizon (240 min)
   to a higher-priority split (test > val > train), so no training window is within 4 h of a held-out window.
8. log10 of the spectral power (floored at the 0.1th percentile of the training power), then standardise every
   feature with **training-row statistics only**.

### Prepared dataset (`--prepared-dir`)

| File | Content |
|---|---|
| `prepared_dataset.npz` | `spectra` [N, 381], `internal` [N, 2], `external` [N, 2] (standardised; temperature columns T, ΔT); `internal_raw`/`external_raw` (°C); `time`, `segment_id`, `split` (0/1/2 = train/val/test, −1 = purged), `split_block`, `recorded`, `spectra_freqs` |
| `scalers.npz` | `{modality}_mean`, `{modality}_scale` (training rows), `spectra_log10_floor` |
| `prepare_config.json` | all preparation settings, the purge gap, and `modalities`: label, kind, column names, unit and transform of every modality |
| `segments.csv`, `aligned_meta.csv` | segment list; per-row temperatures, split and `recorded` flag |

On the 2025/26 data with the November exclusion: 118,122 rows in 2 segments; 72,030 / 8,576 / 18,732
train/val/test windows (180 + 60 min) from 60 / 8 / 17 day blocks.

## Study battery

[study_colony_state.bat](study_colony_state.bat) runs the study: 17 runs in 4 parts.
It is self-contained (every path is relative to its folder). Every run changes the reference configuration (the
defaults) in one respect; the reference is repeated with 3 seeds to give the noise floor.

| Part | Question | Runs |
|---|---|---|
| A | Reference and seed spread (A01 also exports the latents) | A01–A03 (seeds 42, 7, 123) |
| B | Which inputs carry the colony state: sound, hive temperature, weather alone and combined ("inside" = sound + hive T, "outside" = weather); absolute temperatures only vs 60-min changes only | B01–B12 |
| E | Residual decoding | E04_residual |
| G | Chronological split (extrapolation to the end of the season) | G01_chronological |

* **Datasets** (`experiment\prepared_study\`). Two prepared datasets, both purged with a 480-min gap, so every run
  on a dataset is scored on the same held-out rows: `main` (interleaved 70/10/20, November excluded; parts A, B, E)
  and `chrono` (chronological split, November excluded; part G).
* **Two evaluations per run:** test with all figures (`plots\`, log `run.log`) and validation, tables only
  (`plots_val\`, log `eval_val.log`). Choose between configurations on validation; report test once for the
  chosen configuration.
* **Control** (environment variables): `PARTS=B E`, `ONLY=<run names>`, `DRYRUN=1` (print the commands),
  `EXTRA=<flags>` (appended to every run, e.g. `--epochs 1 --epoch-fraction 0.01` as a smoke test),
  `STUDY=`/`DATA_ROOT=`/`DATA=` (other folders for the runs / prepared datasets / raw data), `PY=` (Python
  interpreter). Finished runs are skipped, so the script resumes after an interruption.
* **Results:** `experiment\study_colony_state\<run>\` per run; `study_log.txt` (one-line summaries);
  `study_training.csv` (epochs, best epoch, minutes, parameters and the settings of every run), `study_eval.csv`
  (every MSE and skill of every run on test and validation), `study_latent.csv` (every latent statistic) and
  `study_efficacy.xlsx`, written at the end by `python -m beehive.collect experiment\study_colony_state` (run it
  from this folder at any time; `--skip-collect` only rebuilds the workbook).

### Efficacy workbook (`study_efficacy.xlsx`)

| Sheet | Content |
|---|---|
| Summary | Headline metrics per configuration (runs with identical settings except the seed are averaged), test and validation |
| Notes | Definition of every metric, the colour rule and the flags |
| A, B, E, G | One sheet per study part: run, change vs the reference (derived from the full run configuration), seed, epochs, parameters, flags, and three tables per split — **forecasting** (MSE per output, skill vs persistence and vs the linear model, forecast of the hive temperature without the hive logger), **reconstruction** (self-reconstruction skill per output; cross-modal skill: hive T/dT from sound, from weather, from both, the sound gain, spectrum from temperatures and a negative control) and **latent representation** (expert agreement, active units, KL, linear probes from the sound-only and the joint posterior; test split only, where the latent figures are made) |
| Baselines | Persistence and linear-model forecast MSE per dataset, window length and split |

Every value is compared with the reference band: the mean of the reference runs (part A) ± 2 pooled seed SD,
where the pooled SD is the within-configuration SD over every configuration that was run with several seeds
(degenerate runs selected at epoch ≤ 3 excluded). Green / red = better / worse than the band, grey = another
dataset (MSE in other units).

## Outputs

`--models-dir`: `model_best.pt` (selected epoch), `model_last.pt`, `history.csv`, `run_config.json` (model, loss
and training configuration, and the dataset's `prepare_config`).

`--output-dir`:

| File | Content |
|---|---|
| `eval_summary.csv` | Tidy table: method (`vae`, `persistence`, `linear`) × encoder inputs × output (modality or feature) × scope (`forecast` = steps 1…H, `end` = step H, `step0`, `reconstruction` = steps −R+1…0) → MSE and skill |
| `eval_errors.npz` | Sums of squared errors per method, input subset, output modality, step and feature (`mmvae.Evaluation.load`) |
| `latents.npz` | With `--export-latents`: for every window of every split, the inference posterior (`{split}_mu`, `{split}_logvar`), the single-modality posterior means (`{split}_{modality}_mu`), origins and times |
| `latent_summary.csv` | The latent statistics of figures 07–11 as a table (statistic, source, target, value, 95 % CI): kNN preservation, active units, KL, precision shares, cross-modal agreement, probe R² |
| `01_training_history` | Objective, KL, losses and per-modality validation terms per epoch; the selected epoch |
| `02_forecast_example` | One window: observed vs decoded context (reconstruction) and forecast, with persistence |
| `03_skill_by_inputs` | Forecast and reconstruction skill of every output from every combination of inputs (drawn from this run's evaluation; skipped with `--skip-evaluate`) |
| `04_error_by_step` | MSE per decoded step for all inputs, each single input, persistence and the linear model (as 03: needs this run's evaluation) |
| `05_season_<modality>` | The modality withheld from the encoder, reconstructed at step 0 from the others over `--season-start`…`--season-end` (held-out blocks shaded; MAE on held-out rows only) |
| `06_reconstruction_scatter` | Observed vs cross-modally reconstructed temperature (step 0) with R² and MAE |
| `07_latent_tsne` | t-SNE of the joint posterior mean coloured by every state variable, hour and date |
| `08_latent_dimensions` | Per latent dimension: KL, activity (variance of μ), mean σ, for the joint and every single-modality posterior |
| `09_latent_expert_shares` | Share of the joint precision held by each expert and the prior, per dimension and by hour of day |
| `10_latent_cross_modal_agreement` | Distances between the single-modality posterior means for the same vs a random window |
| `11_latent_linear_probes` | R² of the current state from every input subset's posterior (ridge, fit on train), 95 % day-block bootstrap CIs |
| `12_latent_time_dynamics` | State variables and the top joint PCs over the eval split, single-modality posteriors projected |
| `13_latent_decoder_traversal` | Decoded change of every modality when moving along the top joint PCs |

All figures are saved as PNG and PDF. The run log repeats the tables and the key latent statistics.

## Parameters

Every option of `run_nn.py` (`--help` prints the same list). Preparation options only take effect when the
dataset is (re)built. Loss values are in standardised units.

#### Input data and preparation (used when the dataset is (re)built)

| Parameter | Default | Description |
|---|---|---|
| `--spectra-dir` | `<outside this folder>` | Folder with *_spectra_ch{N}_batch_*.npy and *_spectra_datetimes_batch_*.npy. Here: `WinterBeeData/spectra`. |
| `--external-dir` | `<outside this folder>` | External weather-station CSVs (datetime, temperature, pressure, humidity, rainfall). Here: `WinterBeeData/external`. |
| `--internal-dir` | `<outside this folder>` | In-hive logger CSVs (datetime, temperature, pressure, humidity). Here: `WinterBeeData/internal`. |
| `--prepared-dir` | `experiment/prepared_data` | Prepared dataset directory (written by preparation, read by all other stages). |
| `--spectrum-channel` | `1` | Audio channel of the spectra batches. |
| `--spectra-transform` | `log10` | log10 compresses power (floored at the 0.1th percentile of positive training power) before standardisation. Choices: `log10`, `none`. |
| `--spectra-sample-rate` | `4000.0` | Audio sample rate (Hz) of the Welch spectra; defines the frequency of every bin. |
| `--spectra-min-hz` | `100.0` | Drop spectral bins below this frequency (feature extraction high-passes the audio at 100 Hz). |
| `--spectra-max-hz` | `0.0` | Drop spectral bins above this frequency; 0 keeps all bins up to Nyquist. |
| `--max-observations` | `0` | Load at most this many spectra (smoke tests); 0 loads all. |
| `--expected-interval-minutes` | `1` | Spacing of the regular recording grid. |
| `--max-pause-minutes` | `60.0` | Recording pauses up to this long are filled per --pause-fill (recorded=False); longer pauses end a continuous segment. |
| `--pause-fill` | `hold` | hold: repeat the last recorded spectrum (causal); linear: interpolate between the recordings around the pause (uses later audio). Choices: `hold`, `linear`. |
| `--temperature-delta-minutes` | `60` | Lag of the temperature differentials dT = T(t) - T(t - lag). |
| `--max-env-gap-minutes` | `60.0` | Drop rows whose temperature would be interpolated across a longer logger gap; 0 disables. |
| `--exclude-period` | `-` | Drop all rows with START <= time < END (recording clock) at preparation; repeat for several periods. 2025/26: 2025-11-01 2025-11-23 removes the faulty recording period. Values: START END. |
| `--external-clock-tz` | `Etc/GMT-2` | Fixed clock of the external station (Etc/GMT-2 = UTC+2); empty disables conversion. |
| `--recording-tz` | `Europe/Warsaw` | DST-following clock of the recorder and internal logger. |

#### Splits (fixed at preparation)

| Parameter | Default | Description |
|---|---|---|
| `--split-mode` | `interleaved` | interleaved: every cycle of --split-cycle-blocks blocks gets the train/val/test fractions; chronological: last blocks held out; shuffled: random blocks. Choices: `interleaved`, `chronological`, `shuffled`. |
| `--train-frac` | `0.7` | Fraction of blocks used for training. |
| `--val-frac` | `0.1` | Fraction of blocks used for validation; the rest is test. |
| `--split-cycle-blocks` | `10` | Blocks per interleaved cycle. |
| `--split-block-hours` | `24.0` | Midnight-aligned blocks of this length are assigned to splits; 0 uses continuous segments (not with interleaved). |
| `--split-gap-minutes` | `-` | Rows closer than this to a higher-priority split (test > val > train) are purged; default context-len + horizon. |
| `--split-random-state` | `42` | Seed of the block assignment. |
| `--split-reference` | `-` | Prepared dataset whose (purged) split is copied row by row via the timestamp; rows absent from it are purged. |

#### Windows and modalities

| Parameter | Default | Description |
|---|---|---|
| `--context-len` | `180` | Encoder context length C in samples (minutes). |
| `--horizon` | `60` | Forecast length H in samples. |
| `--reconstruct-steps` | `180` | R: the decoder also reconstructs the last R context steps (0 = forecast only; at most --context-len). |
| `--modalities` | `spectra internal external` | Modalities the model is built for (any subset of the prepared ones). |
| `--columns` | `-` | Restrict a modality to some of its features, matched by column name or its first word; e.g. internal=T external=T (absolute temperatures only) or internal=dT external=dT (differentials only). |

#### Model: experts

| Parameter | Default | Description |
|---|---|---|
| `--spectra-hidden-dim` | `128` | Spectral expert LSTM width. |
| `--spectra-layers` | `2` | Spectral expert LSTM depth. |
| `--spectra-conv-channels` | `16 32 64` | Channels of the stride-2 Conv1d layers over frequency (mirrored by the spectral head). |
| `--spectra-conv-kernel` | `5` | Kernel size of the spectral (de)convolutions. |
| `--spectra-pooled-bins` | `16` | Adaptive max-pool length after the spectral CNN. |
| `--spectra-bottleneck-dim` | `256` | Linear+ReLU between the spectral CNN and its LSTM; 0 disables. |
| `--spectra-time-pool` | `3` | Average spectral CNN features over end-aligned blocks of N frames before the LSTM. |
| `--spectra-min-var` | `0.0` | Variance floor of the spectral expert's posterior (caps its PoE weight); 0 disables. |
| `--temperature-hidden-dim` | `32` | Temperature expert LSTM width. |
| `--temperature-layers` | `1` | Temperature expert LSTM depth. |
| `--temperature-min-var` | `0.005` | Variance floor of the temperature experts' posteriors (caps their PoE weight); 0 disables. |
| `--expert-dropout` | `0.1` | Dropout between stacked expert LSTM layers. |

#### Model: fusion and decoder

| Parameter | Default | Description |
|---|---|---|
| `--z-dim` | `64` | Latent dimension. |
| `--fusion` | `mopoe` | mopoe: every training row is decoded from a random modality subset's posterior; poe: always from all given modalities. Choices: `mopoe`, `poe`. |
| `--trunk-hidden-dim` | `192` | Decoder trunk LSTM width. |
| `--trunk-layers` | `1` | Decoder trunk LSTM depth. |
| `--trunk-dropout` | `0.25` | Dropout on the trunk output (and between trunk layers). |
| `--head-hidden-dim` | `64` | Temperature head LSTM width. |
| `--head-layers` | `1` | Temperature head LSTM depth. |
| `--head-dropout` | `0.1` | Dropout on the temperature head output. |
| `--step-features` | `16` | Even number of sinusoidal step-offset features fed to the trunk; 0 disables. |
| `--residual` | `off` | Residual decoding: predictions are offsets from each present modality's anchor (temperatures: last value; spectrum: mean of the last --spectra-anchor-frames frames). Better short-term forecasts, weaker shared representation. |
| `--spectra-anchor-frames` | `180` | With --residual: spectral anchor = mean of the last N context frames. |

#### Loss (standardised units; total = sum over modalities + beta * KL)

| Parameter | Default | Description |
|---|---|---|
| `--recon-loss` | `huber` | Elementwise reconstruction loss. Choices: `huber`, `mse`. |
| `--reconstruction-step-weight` | `0.33` | Weight of each reconstructed context step relative to a forecast step. |
| `--beta` | `0.03` | KL weight (KL is averaged over latent dimensions). |
| `--kl-free-bits` | `0.1` | Per-dimension KL floor in nats. |
| `--kl-warmup-epochs` | `15` | beta ramps linearly from 0 over this many epochs; 0 disables. |
| `--kl-scope` | `subsets` | Posteriors the KL term regularises: every input subset's (MoPoE objective) or only the posterior of all given inputs. Choices: `subsets`, `joint`. |
| `--spectra-loss-weight` | `1.5` | Weight of the spectral term (mean over bins). |
| `--spectra-huber-delta` | `0.5` | Huber delta of the spectral terms. |
| `--spectra-diff-weight` | `0.05` | Weight of the spectral step-to-step difference term. |
| `--temperature-absolute-weight` | `3.0` | Weight of the T column of each temperature modality. |
| `--temperature-delta-weight` | `5.0` | Weight of the dT column of each temperature modality. |
| `--temperature-huber-delta` | `0.15` | Huber delta of the temperature terms. |
| `--temperature-diff-weight` | `0.6` | Weight of the temperature step-to-step difference term (mean over T and dT). |

#### Training

| Parameter | Default | Description |
|---|---|---|
| `--epochs` | `80` | Maximum epochs. |
| `--batch-size` | `128` | Mini-batch size. |
| `--lr` | `0.0002` | AdamW learning rate. |
| `--weight-decay` | `0.001` | AdamW decoupled weight decay. |
| `--grad-clip` | `1.0` | Gradient-norm clipping; 0 disables. |
| `--epoch-fraction` | `0.2` | Share of the training windows drawn afresh for every epoch (neighbouring windows overlap almost completely). |
| `--train-blocks-fraction` | `1.0` | Train on a random fraction of the training day blocks (learning curves; seeded by --split-random-state). Validation, test, baselines and climatology are unchanged. |
| `--lr-plateau-patience` | `4` | Reduce the LR after this many epochs without validation improvement (after KL warm-up); 0 disables. |
| `--lr-plateau-factor` | `0.5` | LR reduction factor. |
| `--early-stopping-patience` | `20` | Stop after this many epochs without validation improvement; 0 disables. |
| `--modality-dropout` | `-` | Per-batch probability of withholding a modality from the encoder, e.g. spectra=0.3. Redundant with --fusion mopoe (which already trains every subset); use it with --fusion poe. |
| `--val-windows` | `2048` | Evenly spaced validation windows scored every epoch (the objective decodes every input subset); 0 = all. |
| `--train-eval-windows` | `2048` | Also score the validation objective on this many training windows (train/validation gap diagnostic); 0 disables. |
| `--seed` | `42` | Seed for weights, window sampling, dropout and latent sampling. |
| `--device` | `auto` | Compute device. Choices: `auto`, `cuda`, `cpu`. |

#### Evaluation, plots and latent export

| Parameter | Default | Description |
|---|---|---|
| `--eval-split` | `test` | Split scored by the evaluation and the plots. Compare configurations on val; report test once. Choices: `train`, `val`, `test`. |
| `--eval-batch-size` | `256` | Windows per inference batch. |
| `--max-eval-windows` | `4096` | Evenly spaced --eval-split windows scored by the evaluation tables; 0 = all. |
| `--season-start` | `01.01` | Start of the season reconstruction plots (05_*): DD.MM (first such day on or after the first recorded day) or a date such as 2026-01-15; empty = start of the data. |
| `--season-end` | `01.03` | End (exclusive) of the season plots: DD.MM (first such day after the start) or a date; empty = end of the data. |
| `--season-bin-minutes` | `60.0` | Time-bin width (minutes) of the season plots. |
| `--season-origin-stride` | `10` | The season plots reconstruct the state every N minutes. |
| `--scatter-points` | `5000` | Windows shown in the reconstruction scatter plot (06). |
| `--latent-windows` | `0` | --eval-split windows used by the latent plots (evenly spaced); 0 = all. |
| `--latent-probe-windows` | `20000` | Training windows (evenly spaced) the linear probes are fitted on. |
| `--latent-tsne-windows` | `12000` | Windows embedded by t-SNE. |
| `--latent-tsne-perplexity` | `50.0` | t-SNE perplexity. |
| `--latent-bootstrap` | `200` | Day-block bootstrap resamples for the probe confidence intervals; 0 = none. |
| `--skip-latent-plots` | `off` | Skip the latent-space plots (07-13). |
| `--export-latents` | `off` | Write latents.npz: posteriors of every window of every split. |

#### Outputs and pipeline control

| Parameter | Default | Description |
|---|---|---|
| `--models-dir` | `experiment/run/models` | Checkpoints, history.csv and run_config.json. |
| `--output-dir` | `experiment/run/plots` | Evaluation tables, plots and latents. |
| `--skip-prepare` | `off` | Reuse the dataset in --prepared-dir. |
| `--prepare-only` | `off` | Build the dataset and stop. |
| `--skip-train` | `off` | Reuse models-dir/model_best.pt (its architecture, context and horizon are used). |
| `--skip-evaluate` | `off` | Skip the evaluation tables. |
| `--skip-plots` | `off` | Skip all plots. |
