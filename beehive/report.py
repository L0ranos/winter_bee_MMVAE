"""Evaluation report: printed tables, ``eval_summary.csv`` (tidy) and ``eval_errors.npz`` (raw error sums).

All errors are mean squared errors in standardised units (1.0 ~ the spread of the training data); skill is
1 - MSE / MSE of predicting the training mean. Tables:

1. forecast of every output by the VAE (all inputs), persistence and the linear one-step model;
2. forecast MSE by encoder inputs: which modalities the forecast of each output relies on;
3. reconstruction skill by encoder inputs (step 0 and the whole reconstructed context): a withheld modality is
   reconstructed purely from the others, i.e. cross-modal information.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mmvae import Evaluation, modality_subsets, vae_method

from .run import Run, inputs_label

SCOPES = {
    "forecast": "forecast steps 1..H",
    "end": "forecast step H",
    "step0": "reconstruction of step 0",
    "reconstruction": "reconstruction of the last R context steps",
}


def _short_label(run: Run, name: str, columns: slice) -> str:
    if columns == slice(None):
        return name
    return f"{name} {run.info(name).columns[columns.start]}"


def summary_table(run: Run, ev: Evaluation) -> pd.DataFrame:
    """One row per split x method x encoder inputs x output (modality or feature) x scope, with MSE and skill."""
    rows = []
    for method in ev.methods:
        inputs = method[len("vae:") :] if method.startswith("vae:") else "+".join(run.names)
        for name, _, columns in run.outputs():
            for scope in SCOPES:
                mse = ev.mse(method, name, scope, columns)
                if mse == mse:  # skip NaN (baselines do not reconstruct; R = 0 has no reconstruction)
                    rows.append(
                        {
                            "split": run.args.eval_split,
                            "method": method.split(":")[0],
                            "inputs": inputs,
                            "output": _short_label(run, name, columns),
                            "scope": scope,
                            "mse": mse,
                            "skill": ev.skill(method, name, scope, columns),
                        }
                    )
    return pd.DataFrame(rows)


def _print_table(title: str, frame: pd.DataFrame, fmt: str = "{:.4f}") -> None:
    print(f"\n{title}")
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", fmt.format):
        print(frame.to_string())


def report_evaluation(run: Run, ev: Evaluation, output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    ev.save(output_dir / "eval_errors.npz")
    table = summary_table(run, ev)
    table.to_csv(output_dir / "eval_summary.csv", index=False)

    outputs = [(_short_label(run, n, c), n, c) for n, _, c in run.outputs()]
    all_inputs = vae_method(run.names)
    print(f"\n--- Evaluation: {ev.n_windows} {run.args.eval_split} windows, context {run.context_len}, horizon {run.horizon}, "
          f"reconstructed steps {run.reconstruct_steps} ---")
    print(f"VAE (all inputs) forecast MSE, horizon average: {sum(ev.mse(all_inputs, n) * run.info(n).dim for n in run.names) / sum(run.info(n).dim for n in run.names):.6f}")

    forecast = pd.DataFrame(
        {
            f"{method} {scope}": [ev.mse(key, n, scope, c) for _, n, c in outputs]
            for method, key in (("VAE", all_inputs), ("persistence", "persistence"), ("linear", "linear"))
            for scope in ("forecast", "end")
        },
        index=[label for label, _, _ in outputs],
    )
    forecast.columns = [c.replace(" forecast", " 1..H").replace(" end", " step H") for c in forecast.columns]
    _print_table("Forecast MSE (VAE with all inputs vs baselines; lower is better):", forecast)

    conditions = modality_subsets(run.names)
    by_inputs = pd.DataFrame(
        {label: [ev.mse(vae_method(cond), n, "forecast", c) for cond in conditions] for label, n, c in outputs},
        index=[inputs_label(cond) for cond in conditions],
    )
    _print_table("Forecast MSE by encoder inputs (rows) for every output (columns), steps 1..H:", by_inputs)

    if run.reconstruct_steps > 0:
        for scope in ("step0", "reconstruction"):
            skill = pd.DataFrame(
                {label: [ev.skill(vae_method(cond), n, scope, c) for cond in conditions] for label, n, c in outputs},
                index=[inputs_label(cond) for cond in conditions],
            )
            _print_table(f"Skill (1 - MSE/climatology) of the {SCOPES[scope]} by encoder inputs; an output missing from the "
                         "inputs is reconstructed cross-modally:", skill, "{:.3f}")
    print(f"\nSaved {output_dir / 'eval_summary.csv'} and {output_dir / 'eval_errors.npz'}")
    return table
