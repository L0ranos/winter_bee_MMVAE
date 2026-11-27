"""Collect the results of many runs (a battery/study) into study-wide tables and a formatted efficacy workbook.

    python -m beehive.collect STUDY_DIR [--reference-part A]    (run from APPLSCI_WINTER/NEURAL_NETS)

Every sub-folder of STUDY_DIR with ``models/history.csv`` is a run. Written to STUDY_DIR:

study_training.csv  run, epochs, best_epoch, best_val_loss, minutes, parameters, settings
study_eval.csv      run, split, method, inputs, output, scope, mse, skill  (every <run>/plots*/eval_summary.csv)
study_latent.csv    run, split, statistic, source, target, value, lo, hi  (every <run>/plots*/latent_summary.csv)
study_efficacy.xlsx efficacy tables per study part (see :func:`efficacy`)

Run names start with their part letter (A01_..., B03_...); part ``--reference-part`` holds the reference runs
(repeats of the default configuration with different seeds) that every other run is compared with.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def _settings(run_dir: Path) -> dict:
    """The main settings of a run from its run_config.json (for filtering the study tables)."""
    path = run_dir / "models" / "run_config.json"
    if not path.exists():
        return {}
    cfg = json.loads(path.read_text(encoding="utf-8"))
    model, train, loss, data = cfg["model_config"], cfg["train_config"], cfg["loss_config"], cfg.get("data", {})
    specs = model["modalities"]
    return {
        "modalities": "+".join(s["name"] for s in specs),
        "columns": json.dumps(data.get("columns", {})),
        "dataset": Path(data.get("prepared_dir", "")).name,
        "params_dims": " ".join(f"{s['name']}:{s['hidden_dim']}x{s['layers']}" for s in specs),
        "z_dim": model["z_dim"],
        "trunk": f"{model['trunk_hidden_dim']}x{model['trunk_layers']}",
        "head": f"{model['head_hidden_dim']}x{model['head_layers']}",
        "fusion": model["fusion"],
        "residual": model["residual"],
        "reconstruct_steps": model["reconstruct_steps"],
        "context_len": train["context_len"],
        "horizon": train["horizon"],
        "beta": loss["beta"],
        "free_bits": loss["free_bits"],
        "kl_scope": loss["kl_scope"],
        "kl_warmup_epochs": train["kl_warmup_epochs"],
        "seed": train["seed"],
        "train_blocks_fraction": data.get("train_blocks_fraction", 1.0),
    }


def _flat_config(run_dir: Path) -> dict:
    """Every setting of a run (model, loss, training, data selection) as a flat {name: value} dict; modality spec
    fields are named ``<modality>.<field>``. Used to describe and group runs exactly."""
    path = run_dir / "models" / "run_config.json"
    if not path.exists():
        return {}
    cfg = json.loads(path.read_text(encoding="utf-8"))
    flat: dict = {}
    model = dict(cfg["model_config"])
    specs = model.pop("modalities")
    flat["modalities"] = "+".join(spec["name"] for spec in specs)
    for spec in specs:
        for key, value in spec.items():
            if key == "options":
                flat.update({f"{spec['name']}.{k}": v for k, v in value.items()})
            elif key not in ("name", "dim"):
                flat[f"{spec['name']}.{key}"] = value
    flat.update(model)
    flat.update(cfg["loss_config"])
    flat.update({k: v for k, v in cfg["train_config"].items() if k not in ("device",)})
    data = cfg.get("data", {})
    flat["dataset"] = Path(data.get("prepared_dir", "")).name
    flat["columns"] = data.get("columns", {})
    flat["train_blocks_fraction"] = data.get("train_blocks_fraction", 1.0)
    return {k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in flat.items()}


def _parameters(run_dir: Path) -> float | None:
    """Model size in millions of parameters, from the run log."""
    log = run_dir / "run.log"
    if log.exists():
        match = re.search(r"Model: ([\d.]+) M parameters", log.read_text(encoding="utf-8", errors="replace"))
        if match:
            return float(match.group(1))
    return None


def collect(study_dir: Path) -> None:
    training, evals, latents = [], [], []
    for run_dir in sorted(p for p in study_dir.iterdir() if (p / "models" / "history.csv").exists()):
        history = pd.read_csv(run_dir / "models" / "history.csv")
        best = history.loc[history["val_loss"].idxmin()]
        training.append({
            "run": run_dir.name,
            "epochs": int(history["epoch"].iloc[-1]),
            "best_epoch": int(best["epoch"]),
            "best_val_loss": best["val_loss"],
            "best_val_recon_all_inputs": best.get("val_recon_joint"),
            "best_train_eval_recon": best.get("train_eval_recon"),
            "minutes": history["seconds"].iloc[-1] / 60.0 if "seconds" in history else None,
            "params_M": _parameters(run_dir),
            **_settings(run_dir),
            "config": json.dumps(_flat_config(run_dir), sort_keys=True),
        })
        for folder in sorted(run_dir.glob("plots*")):
            for name, rows in (("eval_summary.csv", evals), ("latent_summary.csv", latents)):
                if (folder / name).exists():
                    frame = pd.read_csv(folder / name)
                    frame.insert(0, "run", run_dir.name)
                    rows.append(frame)
    if not training:
        print(f"No runs with models/history.csv under {study_dir}")
        return
    pd.DataFrame(training).to_csv(study_dir / "study_training.csv", index=False)
    for name, rows in (("study_eval.csv", evals), ("study_latent.csv", latents)):
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(study_dir / name, index=False, encoding="utf-8")
    print(f"Collected {len(training)} runs into {study_dir / 'study_training.csv'}, study_eval.csv and study_latent.csv")


# =====================================================================================================================
# Efficacy tables
# =====================================================================================================================
PART_TITLES = {
    "A": "Reference configuration and seed spread",
    "B": "Input presence (which sensors carry the colony state)",
    "C": "KL regularisation (strength, free bits, warm-up, scope)",
    "D": "Network size (width, depth, latent size, spectral front-end)",
    "E": "Architecture and objective ablations",
    "F": "Window lengths (context, horizon)",
    "G": "Generalisation and amount of training data",
    "S": "Seed replicates of key comparisons",
}
SPLIT_TITLES = {"test": "test split (report)", "val": "validation split (model selection)"}
# Canonical outputs: (label, modality, column key). A modality restricted to one column is reported under that column.
OUTPUTS = (
    ("Internal T", "internal", "T"),
    ("Internal dT", "internal", "dT"),
    ("External T", "external", "T"),
    ("External dT", "external", "dT"),
    ("Spectrum", "spectra", None),
)
PROBE_TARGETS = {"Internal T": "Internal temperature: T ", "Internal dT": "Internal temperature: dT", "External T": "External temperature: T ",
                 "External dT": "External temperature: dT", "Spectral level": "Sound spectrum level"}


@dataclass(frozen=True)
class Metric:
    """One column of an efficacy table. ``higher`` = larger values are better."""

    group: str
    label: str
    higher: bool
    fmt: str = "0.000"
    description: str = ""


def _canonical_outputs(evals: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    """Add column ``out`` (a label of OUTPUTS) to the evaluation rows; whole-modality averages of multi-column
    modalities are dropped (they are not comparable between runs with different column selections)."""
    columns = {run: json.loads(c) if isinstance(c, str) and c else {} for run, c in zip(training["run"], training["columns"])}
    labels = {(m, k): label for label, m, k in OUTPUTS}

    def canonical(run: str, output: str) -> str | None:
        if output == "spectra":
            return "Spectrum"
        if output in ("internal", "external"):
            selected = columns.get(run, {}).get(output)
            if selected and len(selected) == 1:
                return labels.get((output, selected[0].split()[0]))
            return None
        name, _, column = output.partition(" ")
        return labels.get((name, column.split()[0])) if column else None

    out = evals.copy()
    out["out"] = [canonical(r, o) for r, o in zip(out["run"], out["output"])]
    return out.dropna(subset=["out"])


class _Lookup:
    """Fast access to the collected results of every run."""

    def __init__(self, evals: pd.DataFrame, latents: pd.DataFrame, training: pd.DataFrame) -> None:
        self.all_inputs = dict(zip(training["run"], training["modalities"]))
        ev = _canonical_outputs(evals, training)
        self.eval = ev.set_index(["run", "split", "method", "inputs", "out", "scope"]).sort_index()
        self.latent = latents.copy()

    def _get(self, run, split, method, inputs, out, scope, column):
        try:
            value = self.eval.loc[(run, split, method, inputs, out, scope), column]
        except KeyError:
            return np.nan
        return float(value.iloc[0]) if isinstance(value, pd.Series) else float(value)

    def mse(self, run, split, out, inputs="all", scope="forecast", method="vae"):
        inputs = self.all_inputs[run] if inputs == "all" else inputs
        return self._get(run, split, method, inputs if method == "vae" else self.all_inputs[run], out, scope, "mse")

    def skill(self, run, split, out, inputs="all", scope="reconstruction"):
        inputs = self.all_inputs[run] if inputs == "all" else inputs
        return self._get(run, split, "vae", inputs, out, scope, "skill")

    def skill_vs(self, run, split, out, baseline="persistence", inputs="all"):
        """Forecast skill against a baseline: 1 - MSE(VAE) / MSE(baseline), same windows."""
        return 1.0 - self.mse(run, split, out, inputs) / self.mse(run, split, out, method=baseline)

    def latent_value(self, run, split, statistic, source=None, target_prefix=None):
        rows = self.latent[(self.latent["run"] == run) & (self.latent["split"] == split) & (self.latent["statistic"] == statistic)]
        if source is not None:
            rows = rows[rows["source"] == source]
        if target_prefix is not None:
            rows = rows[rows["target"].astype(str).str.startswith(target_prefix)]
        return float(rows["value"].iloc[0]) if len(rows) else np.nan

    def agreement(self, run, split):
        """Mean P(same window closer than a random window) over the pairs of single-modality posteriors."""
        rows = self.latent[(self.latent["run"] == run) & (self.latent["split"] == split) & (self.latent["statistic"] == "agreement_auc")
                           & (self.latent["target"] != "joint")]
        return float(rows["value"].mean()) if len(rows) else np.nan


FORECAST_METRICS = [
    *(Metric("Forecast MSE, all inputs (steps 1..H)", label, False, "0.0000", f"MSE of the {label} forecast, standardised units") for label, *_ in OUTPUTS),
    *(Metric("Forecast skill vs persistence", label, True, "0.00", f"1 - MSE(VAE)/MSE(persistence), {label}") for label, *_ in OUTPUTS),
    Metric("Forecast skill vs linear", "Internal dT", True, "0.00", "1 - MSE(VAE)/MSE(linear one-step model), internal dT"),
    Metric("Forecast skill vs linear", "Spectrum", True, "0.00", "1 - MSE(VAE)/MSE(linear one-step model), spectrum"),
    Metric("Virtual hive sensor: forecast without hive logger", "Int. T vs persist.", True, "0.00",
           "Internal T forecast from sound + weather only, skill vs persistence of the observed hive T"),
    Metric("Virtual hive sensor: forecast without hive logger", "Int. dT vs persist.", True, "0.00",
           "Internal dT forecast from sound + weather only, skill vs persistence of the observed hive dT"),
]
RECONSTRUCTION_METRICS = [
    *(Metric("Self-reconstruction skill, all inputs", label, True, "0.00", f"1 - MSE/climatology of the reconstructed context, {label}") for label, *_ in OUTPUTS),
    Metric("Cross-modal reconstruction skill (output withheld)", "Int. T <- sound", True, "0.00", "Internal T reconstructed from the spectrum alone"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Int. dT <- sound", True, "0.00", "Internal dT reconstructed from the spectrum alone"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Int. T <- weather", True, "0.00", "Internal T reconstructed from external temperature alone"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Int. T <- sound+weather", True, "0.00", "Internal T reconstructed from spectrum + external temperature"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Sound gain, int. T", True, "0.00", "Skill(sound+weather) - skill(weather) for internal T: what the sound adds"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Sound gain, int. dT", True, "0.00", "Skill(sound+weather) - skill(weather) for internal dT"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Spectrum <- weather", True, "0.00", "Spectrum reconstructed from external temperature alone"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Spectrum <- temperatures", True, "0.00", "Spectrum reconstructed from internal + external temperature"),
    Metric("Cross-modal reconstruction skill (output withheld)", "Ext. dT <- sound (control)", True, "0.00",
           "Negative control: weather changes reconstructed from the sound; should be near 0"),
]
LATENT_METRICS = [
    Metric("Latent space", "Expert agreement (AUC)", True, "0.000", "Mean P(same window closer than a random one) over pairs of single-modality posteriors; 0.5 = no agreement"),
    Metric("Latent space", "Active units", True, "0", "Latent dimensions whose posterior mean varies (Var > 0.01)"),
    Metric("Latent space", "KL (nats)", False, "0.0", "Total KL of the joint posterior to the prior (information in the latent)"),
    Metric("Linear-probe R² from the sound-only posterior", "Internal T", True, "0.00", "Ridge probe of the current hive T from the sound-only latent"),
    Metric("Linear-probe R² from the sound-only posterior", "Internal dT", True, "0.00", "Ridge probe of the current hive dT from the sound-only latent"),
    Metric("Linear-probe R² from the sound-only posterior", "External dT (control)", True, "0.00", "Negative control: weather dT from the sound-only latent"),
    Metric("Linear-probe R² from the joint posterior", "Internal T", True, "0.00", "Ridge probe of the hive T from the all-inputs latent"),
    Metric("Linear-probe R² from the joint posterior", "Internal dT", True, "0.00", "Ridge probe of the hive dT from the all-inputs latent"),
    Metric("Linear-probe R² from the joint posterior", "Spectral level", True, "0.00", "Ridge probe of the band-mean sound level from the all-inputs latent"),
]


def _metric_values(look: _Lookup, run: str, split: str) -> dict[tuple[str, str], float]:
    v: dict[tuple[str, str], float] = {}
    for label, *_ in OUTPUTS:
        v[("Forecast MSE, all inputs (steps 1..H)", label)] = look.mse(run, split, label)
        v[("Forecast skill vs persistence", label)] = look.skill_vs(run, split, label)
        v[("Self-reconstruction skill, all inputs", label)] = look.skill(run, split, label)
    v[("Forecast skill vs linear", "Internal dT")] = look.skill_vs(run, split, "Internal dT", "linear")
    v[("Forecast skill vs linear", "Spectrum")] = look.skill_vs(run, split, "Spectrum", "linear")
    group = "Virtual hive sensor: forecast without hive logger"
    v[(group, "Int. T vs persist.")] = look.skill_vs(run, split, "Internal T", inputs="spectra+external")
    v[(group, "Int. dT vs persist.")] = look.skill_vs(run, split, "Internal dT", inputs="spectra+external")
    group = "Cross-modal reconstruction skill (output withheld)"
    t_snd, t_ext, t_both = (look.skill(run, split, "Internal T", i) for i in ("spectra", "external", "spectra+external"))
    d_ext, d_both = (look.skill(run, split, "Internal dT", i) for i in ("external", "spectra+external"))
    v[(group, "Int. T <- sound")] = t_snd
    v[(group, "Int. dT <- sound")] = look.skill(run, split, "Internal dT", "spectra")
    v[(group, "Int. T <- weather")] = t_ext
    v[(group, "Int. T <- sound+weather")] = t_both
    v[(group, "Sound gain, int. T")] = t_both - t_ext
    v[(group, "Sound gain, int. dT")] = d_both - d_ext
    v[(group, "Spectrum <- weather")] = look.skill(run, split, "Spectrum", "external")
    v[(group, "Spectrum <- temperatures")] = look.skill(run, split, "Spectrum", "internal+external")
    v[(group, "Ext. dT <- sound (control)")] = look.skill(run, split, "External dT", "spectra")
    v[("Latent space", "Expert agreement (AUC)")] = look.agreement(run, split)
    v[("Latent space", "Active units")] = look.latent_value(run, split, "active_units")
    v[("Latent space", "KL (nats)")] = look.latent_value(run, split, "kl_nats_total")
    for group, source in (("Linear-probe R² from the sound-only posterior", "spectra"), ("Linear-probe R² from the joint posterior", "spectra+internal+external")):
        for label in ("Internal T", "Internal dT", "External dT", "Spectral level"):
            key = (group, f"{label} (control)" if label == "External dT" else label)
            v[key] = look.latent_value(run, split, "probe_r2", source, PROBE_TARGETS[label])
    return v


def _settings_change(config: dict, reference: dict) -> str:
    """The settings in which a run differs from the reference (seed excluded). Per-modality settings are only
    compared for modalities both runs have; loss weights that follow from a column selection are not listed."""
    changes = []
    derived = (".column_weights", ".loss_weight") if config.get("columns") != reference.get("columns") else ()
    for key in sorted(set(config) | set(reference)):
        if key == "seed" or key.endswith(derived or ("\0",)):
            continue
        if "." in key and (key not in config or key not in reference):
            continue
        if config.get(key) != reference.get(key):
            changes.append(f"{key}={config.get(key, '-')}")
    return "; ".join(changes) or "reference"


def _config_key(config: dict) -> str:
    return json.dumps({k: v for k, v in config.items() if k != "seed"}, sort_keys=True)


def efficacy(study_dir: Path, reference_part: str = "A") -> Path:
    """Write study_efficacy.xlsx: per study part, forecasting, reconstruction and latent tables on the test and the
    validation split, every value compared with the reference band (mean ± 2 SD of the reference seeds)."""
    from openpyxl import Workbook

    training = pd.read_csv(study_dir / "study_training.csv")
    evals = pd.read_csv(study_dir / "study_eval.csv")
    latent_path = study_dir / "study_latent.csv"
    latents = pd.read_csv(latent_path, encoding="utf-8") if latent_path.exists() else pd.DataFrame(
        columns=["run", "split", "statistic", "source", "target", "value", "lo", "hi"])
    look = _Lookup(evals, latents, training)
    training["part"] = training["run"].str[0]
    configs = {run: json.loads(c) for run, c in zip(training["run"], training["config"])}
    reference_runs = training.loc[training["part"] == reference_part, "run"].tolist()
    if not reference_runs:
        raise ValueError(f"No runs of the reference part '{reference_part}' in {study_dir}")
    reference_dataset = configs[reference_runs[0]]["dataset"]
    training["change"] = [_settings_change(configs[run], configs[reference_runs[0]]) for run in training["run"]]
    training["config_key"] = [_config_key(configs[run]) for run in training["run"]]
    splits = [s for s in ("test", "val") if s in set(evals["split"])]
    values = {(run, split): _metric_values(look, run, split) for run in training["run"] for split in splits}
    # Seed replicates: configurations on the reference dataset that were run with more than one seed (degenerate runs,
    # selected at epoch <= 3, are excluded: they would define the noise floor by a failure mode).
    replicates = [group["run"].tolist() for _, group in training.groupby("config_key")
                  if len(group) > 1 and configs[group["run"].iloc[0]]["dataset"] == reference_dataset and group["best_epoch"].min() > 3]

    def band(split: str, key) -> tuple[float, float]:
        """Reference mean and the pooled within-configuration seed SD (all replicated configurations)."""
        ref = np.array([values[(r, split)].get(key, np.nan) for r in reference_runs], dtype=float)
        ref = ref[np.isfinite(ref)]
        squares, dof = 0.0, 0
        for runs in replicates:
            x = np.array([values[(r, split)].get(key, np.nan) for r in runs], dtype=float)
            x = x[np.isfinite(x)]
            if x.size > 1:
                squares += float(((x - x.mean()) ** 2).sum())
                dof += x.size - 1
        mean = float(ref.mean()) if ref.size else np.nan
        return mean, float(np.sqrt(squares / dof)) if dof else np.nan

    wb = Workbook()
    wb.remove(wb.active)
    _write_notes(wb, reference_runs, reference_dataset)
    _write_summary(wb, training, values, splits, band, reference_runs, reference_dataset)
    for part in sorted(training["part"].unique()):
        runs = training[training["part"] == part]
        sheet = wb.create_sheet(f"{part} {PART_TITLES.get(part, 'Part ' + part)}"[:31])
        _write_part(sheet, part, runs, values, splits, band, reference_dataset)
    _write_baselines(wb, look, training, splits)
    path = study_dir / "study_efficacy.xlsx"
    wb.save(path)
    print(f"Wrote {path}")
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Workbook formatting
# ---------------------------------------------------------------------------------------------------------------------
def _styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    thin = Side(style="thin", color="BFBFBF")
    return {
        "title": Font(bold=True, size=14),
        "subtitle": Font(bold=True, size=12, color="1F4E78"),
        "header": Font(bold=True, color="FFFFFF"),
        "header_fill": PatternFill("solid", fgColor="1F4E78"),
        "group_fill": PatternFill("solid", fgColor="2E75B6"),
        "ref_fill": PatternFill("solid", fgColor="DDEBF7"),
        "better": PatternFill("solid", fgColor="C6EFCE"),
        "worse": PatternFill("solid", fgColor="FFC7CE"),
        "other_data": PatternFill("solid", fgColor="EDEDED"),
        "flag": Font(color="C00000", italic=True),
        "italic": Font(italic=True, color="595959"),
        "bold": Font(bold=True),
        "border": Border(left=thin, right=thin, top=thin, bottom=thin),
        "center": Alignment(horizontal="center", vertical="center", wrap_text=True),
        "wrap": Alignment(vertical="top", wrap_text=True),
    }


def _flag(row: pd.Series) -> str:
    flags = []
    if row["best_epoch"] <= 3:
        flags.append("selected at epoch <= 3 (validation objective does not suit this configuration)")
    if isinstance(row.get("change"), str) and "dataset=" in row["change"]:
        flags.append("other dataset: compare skills, not MSE")
    return "; ".join(flags)


def _write_table(ws, start_row: int, title: str, metrics: list[Metric], runs: pd.DataFrame, values, split: str, band, reference_dataset: str) -> int:
    """One block: two header rows (metric group / label), reference mean and SD rows, one row per run."""
    st = _styles()
    meta = [("Run", 24), ("Change vs reference", 44), ("Seed", 6), ("Epochs (best)", 10), ("Params (M)", 9), ("Notes", 30)]
    ws.cell(start_row, 1, title).font = st["subtitle"]
    r1, r2 = start_row + 1, start_row + 2
    for c, (name, width) in enumerate(meta, start=1):
        ws.merge_cells(start_row=r1, start_column=c, end_row=r2, end_column=c)
        cell = ws.cell(r1, c, name)
        cell.font, cell.fill, cell.alignment = st["header"], st["header_fill"], st["center"]
        ws.column_dimensions[cell.column_letter].width = max(ws.column_dimensions[cell.column_letter].width or 0, width)
    col = len(meta) + 1
    groups: list[tuple[str, int, int]] = []
    for m in metrics:
        if groups and groups[-1][0] == m.group:
            groups[-1] = (m.group, groups[-1][1], col)
        else:
            groups.append((m.group, col, col))
        cell = ws.cell(r2, col, m.label + (" ↑" if m.higher else " ↓"))
        cell.font, cell.fill, cell.alignment, cell.border = st["header"], st["header_fill"], st["center"], st["border"]
        letter = cell.column_letter
        ws.column_dimensions[letter].width = max(ws.column_dimensions[letter].width or 0, 11)
        col += 1
    for name, first, last in groups:
        if last > first:
            ws.merge_cells(start_row=r1, start_column=first, end_row=r1, end_column=last)
        cell = ws.cell(r1, first, name)
        cell.font, cell.fill, cell.alignment = st["header"], st["group_fill"], st["center"]
    ws.row_dimensions[r2].height = 42
    ws.row_dimensions[r1].height = 30

    row = r2 + 1
    for label, which in (("Reference mean", 0), ("Pooled seed SD", 1)):
        ws.cell(row, 1, label).font = st["bold"]
        for j, m in enumerate(metrics):
            value = band(split, (m.group, m.label))[which]
            cell = ws.cell(row, len(meta) + 1 + j, None if np.isnan(value) else value)
            cell.number_format, cell.fill, cell.border = m.fmt, st["ref_fill"], st["border"]
        for c in range(1, len(meta) + 1):
            ws.cell(row, c).fill = st["ref_fill"]
        row += 1
    for _, run in runs.iterrows():
        same_data = run["dataset"] == reference_dataset
        cells = [run["run"], run["change"], run["seed"], f"{run['epochs']} ({run['best_epoch']})", run.get("params_M"), _flag(run)]
        for c, value in enumerate(cells, start=1):
            cell = ws.cell(row, c, None if isinstance(value, float) and np.isnan(value) else value)
            cell.alignment = st["wrap"]
            cell.border = st["border"]
        if cells[-1]:
            ws.cell(row, len(meta)).font = st["flag"]
        for j, m in enumerate(metrics):
            value = values[(run["run"], split)].get((m.group, m.label), np.nan)
            cell = ws.cell(row, len(meta) + 1 + j, None if np.isnan(value) else value)
            cell.number_format, cell.border = m.fmt, st["border"]
            if np.isnan(value):
                continue
            mean, sd = band(split, (m.group, m.label))
            unit_bound = m.group.startswith("Forecast MSE") or m.label == "KL (nats)"
            if not same_data and unit_bound:
                cell.fill = st["other_data"]
            elif np.isfinite(mean) and np.isfinite(sd) and sd > 0:
                delta = (value - mean) if m.higher else (mean - value)
                if delta > 2 * sd:
                    cell.fill = st["better"]
                elif delta < -2 * sd:
                    cell.fill = st["worse"]
        row += 1
    return row + 1


def _write_part(ws, part: str, runs: pd.DataFrame, values, splits, band, reference_dataset: str) -> None:
    st = _styles()
    ws.cell(1, 1, f"Part {part}: {PART_TITLES.get(part, '')}").font = st["title"]
    ws.cell(2, 1, "Green / red: better / worse than the reference mean by more than 2 pooled seed SD (see Notes). Grey: other dataset "
                  "(standardised errors in other units). Arrows: direction of improvement.").font = st["italic"]
    row = 4
    for split in splits:
        tables = [("Forecasting", FORECAST_METRICS), ("Reconstruction", RECONSTRUCTION_METRICS)]
        has_latent = any(np.isfinite(values[(run, split)].get(("Latent space", "Active units"), np.nan)) for run in runs["run"])
        if has_latent:
            tables.append(("Latent representation", LATENT_METRICS))
        for title, metrics in tables:
            row = _write_table(ws, row, f"{title} — {SPLIT_TITLES.get(split, split)}", metrics, runs, values, split, band, reference_dataset)
        row += 1
    ws.freeze_panes = "B4"


def _write_summary(wb, training, values, splits, band, reference_runs, reference_dataset: str) -> None:
    """Seed-averaged headline metrics of every configuration (runs with equal settings except the seed)."""
    st = _styles()
    ws = wb.create_sheet("Summary", 0)
    ws.cell(1, 1, "Headline metrics per configuration (mean over seeds)").font = st["title"]
    ws.cell(2, 1, "Configurations = runs with identical settings except the seed. Colours as in the part sheets "
                  "(compared with the reference band). Use the validation split to choose; report the test split.").font = st["italic"]
    headline = [m for m in FORECAST_METRICS if m.group == "Forecast skill vs persistence"] + [
        m for m in RECONSTRUCTION_METRICS if m.label in ("Int. T <- sound", "Int. dT <- sound", "Sound gain, int. T", "Sound gain, int. dT", "Spectrum <- temperatures", "Ext. dT <- sound (control)")
    ] + [m for m in LATENT_METRICS if m.label in ("Expert agreement (AUC)",) or (m.group.endswith("sound-only posterior") and m.label == "Internal dT")]
    configs = []
    for _, group in training.groupby("config_key", sort=False):
        first = group.sort_values("run").iloc[0]
        configs.append((first, group.sort_values("run")["run"].tolist()))
    configs.sort(key=lambda c: c[0]["run"])
    row = 4
    for split in splits:
        seeds = pd.DataFrame([{**c[0].to_dict(), "seed": f"{len(c[1])} seeds" if len(c[1]) > 1 else c[0]["seed"], "run": " / ".join(c[1])} for c in configs])
        averaged = {}
        for first, runs in configs:
            label = " / ".join(runs)
            keys = values[(runs[0], split)].keys()
            averaged[(label, split)] = {k: float(np.nanmean([values[(r, split)].get(k, np.nan) for r in runs])) if any(
                np.isfinite(values[(r, split)].get(k, np.nan)) for r in runs) else np.nan for k in keys}
        row = _write_table(ws, row, f"Headline metrics — {SPLIT_TITLES.get(split, split)}", headline, seeds, averaged, split, band, reference_dataset)
    ws.column_dimensions["A"].width = 40
    ws.freeze_panes = "B4"


def _write_baselines(wb, look: _Lookup, training: pd.DataFrame, splits) -> None:
    """Forecast MSE of persistence and the linear one-step model on each dataset (same windows as the VAE runs)."""
    st = _styles()
    ws = wb.create_sheet("Baselines")
    ws.cell(1, 1, "Forecast baselines (MSE, standardised units, steps 1..H) per dataset and split").font = st["title"]
    headers = ["Dataset", "Split", "Context / horizon", "Method", *(label for label, *_ in OUTPUTS)]
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(3, c, h)
        cell.font, cell.fill, cell.alignment = st["header"], st["header_fill"], st["center"]
        ws.column_dimensions[cell.column_letter].width = 16
    row = 4
    full = training[training["modalities"] == training["modalities"].mode().iloc[0]]
    for (dataset, context, horizon), group in full.groupby(["dataset", "context_len", "horizon"]):
        run = group.sort_values("run")["run"].iloc[0]
        for split in splits:
            for method in ("persistence", "linear"):
                cells = [dataset, split, f"{context} / {horizon} min", method, *(look.mse(run, split, label, method=method) for label, *_ in OUTPUTS)]
                for c, value in enumerate(cells, start=1):
                    cell = ws.cell(row, c, None if isinstance(value, float) and np.isnan(value) else value)
                    cell.border = st["border"]
                    if c > 4:
                        cell.number_format = "0.0000"
                row += 1


def _write_notes(wb, reference_runs: list[str], reference_dataset: str) -> None:
    st = _styles()
    ws = wb.create_sheet("Notes")
    ws.column_dimensions["A"].width = 46
    ws.column_dimensions["B"].width = 120
    ws.cell(1, 1, "How to read study_efficacy.xlsx").font = st["title"]
    rows = [
        ("Reference", f"Runs {', '.join(reference_runs)} (default configuration, different seeds) on dataset '{reference_dataset}'. "
                      "The reference mean is shown at the top of every table."),
        ("Colours", "Green / red = better / worse than the reference mean by more than 2 pooled seed SD. The pooled SD is the "
                    "within-configuration SD over every configuration run with several seeds (reference and the seed "
                    "replicates), shown under the reference mean. A screening rule for single runs, not a significance test. "
                    "Grey = run on another dataset: standardised MSE is in other units, compare the skills."),
        ("Splits", "test = held-out days used for reporting; val = validation days used for model selection (early stopping). "
                   "Choose configurations on val, report test once for the chosen configuration."),
        ("Forecast MSE", "Mean squared error of the forecast over steps 1..H in standardised units (training mean 0, SD 1)."),
        ("Skill vs persistence / linear", "1 - MSE(VAE) / MSE(baseline) on the same windows. Persistence = last observed value; "
                                          "linear = one-step linear regression rolled out. > 0: the VAE beats the baseline."),
        ("Virtual hive sensor", "Forecast of the hive temperature when the hive logger is withheld from the encoder (sound + weather "
                                "only), scored against persistence of the observed hive temperature (which has the logger)."),
        ("Reconstruction skill", "1 - MSE / MSE(training mean) of the reconstructed context (last R steps). 'Self' = all inputs; "
                                 "cross-modal = the output modality is withheld from the encoder and reconstructed from the others."),
        ("Sound gain", "Skill(sound + weather) - skill(weather): the information the sound adds about the hive beyond the weather."),
        ("Controls", "Ext. dT <- sound and the probe of external dT from the sound latent: the sound should not know fast weather "
                     "changes; values near 0 show that cross-modal skill is not an artefact."),
        ("Expert agreement (AUC)", "P(the single-modality posteriors of the same window are closer than those of a random window), "
                                   "after centring each cloud; mean over modality pairs. 0.5 = no shared code, 1 = perfect agreement."),
        ("Linear probes", "Ridge regression from the posterior mean to the current state, fitted on training windows, R² on the split."),
        ("Outputs", "Columns restricted with --columns are reported under their column (e.g. Internal T); whole-modality averages "
                    "are not used because they differ between column selections."),
        ("Flags", "'selected at epoch <= 3': the validation objective (mean over input subsets) rewards cross-modal reconstruction; "
                  "configurations that never train single-modality posteriors (PoE without modality dropout) stop immediately."),
    ]
    for r, (name, text) in enumerate(rows, start=3):
        ws.cell(r, 1, name).font = st["bold"]
        cell = ws.cell(r, 2, text)
        cell.alignment = st["wrap"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a study and write study-wide tables and study_efficacy.xlsx.")
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("--reference-part", default="A", help="Part letter of the reference runs (default A).")
    parser.add_argument("--skip-collect", action="store_true", help="Only rebuild study_efficacy.xlsx from the existing study_*.csv.")
    args = parser.parse_args()
    if not args.skip_collect:
        collect(args.study_dir)
    if (args.study_dir / "study_eval.csv").exists():
        efficacy(args.study_dir, args.reference_part)


if __name__ == "__main__":
    main()
