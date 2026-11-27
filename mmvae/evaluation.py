"""Held-out evaluation: forecast and reconstruction errors for every combination of input modalities, plus
persistence and a linear one-step baseline.

Errors are accumulated per method, output modality, decoded step and feature as sums of squared errors, so every
summary (horizon average, end step, step 0, single features, per-step curves) follows without storing
predictions. Methods are ``"vae:<inputs>"`` (inputs joined by "+"), ``"persistence"`` and ``"linear"``; the
baselines only forecast (their reconstruction steps are NaN). Skill = 1 - MSE / MSE of predicting the
training mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LinearRegression

from .model import MultimodalVAE, modality_subsets
from .windows import SequenceData, to_tensors

BASELINES = ("persistence", "linear")


def vae_method(inputs: tuple[str, ...] | list[str]) -> str:
    return "vae:" + "+".join(inputs)


@dataclass
class Evaluation:
    names: tuple[str, ...]  # output modalities
    steps: np.ndarray  # decoded step offsets -R+1 .. H
    n_windows: int
    sse: dict[str, dict[str, np.ndarray]]  # method -> modality -> [T, dim]
    climatology: dict[str, np.ndarray]  # modality -> [T, dim] squared error of the training mean

    @property
    def methods(self) -> list[str]:
        return list(self.sse)

    def _rows(self, steps: str | int) -> np.ndarray:
        selections = {
            "forecast": self.steps >= 1,
            "end": self.steps == self.steps.max(),
            "reconstruction": self.steps <= 0,
            "step0": self.steps == 0,
        }
        return selections[steps] if isinstance(steps, str) else self.steps == steps

    def mse(self, method: str, name: str, steps: str | int = "forecast", columns=slice(None)) -> float:
        """Mean squared error over the selected steps ("forecast", "end", "reconstruction", "step0" or an offset)."""
        values = self.sse[method][name][self._rows(steps)][:, columns]
        return float(values.sum() / (self.n_windows * values.size)) if values.size else float("nan")

    def climatology_mse(self, name: str, steps: str | int = "forecast", columns=slice(None)) -> float:
        values = self.climatology[name][self._rows(steps)][:, columns]
        return float(values.sum() / (self.n_windows * values.size)) if values.size else float("nan")

    def skill(self, method: str, name: str, steps: str | int = "forecast", columns=slice(None)) -> float:
        return 1.0 - self.mse(method, name, steps, columns) / self.climatology_mse(name, steps, columns)

    def curve(self, method: str, name: str, columns=slice(None)) -> np.ndarray:
        """MSE per decoded step [T]."""
        values = self.sse[method][name][:, columns]
        return values.reshape(values.shape[0], -1).mean(axis=1) / self.n_windows

    def save(self, path: Path) -> None:
        arrays = {f"sse/{m}/{n}": a for m, per in self.sse.items() for n, a in per.items()}
        arrays.update({f"climatology/{n}": a for n, a in self.climatology.items()})
        np.savez(path, names=np.asarray(self.names), steps=self.steps, n_windows=np.asarray(self.n_windows), **arrays)

    @classmethod
    def load(cls, path: Path) -> "Evaluation":
        with np.load(path) as f:
            sse: dict[str, dict[str, np.ndarray]] = {}
            climatology = {}
            for key in f.files:
                parts = key.split("/")
                if parts[0] == "sse":
                    sse.setdefault(parts[1], {})[parts[2]] = f[key]
                elif parts[0] == "climatology":
                    climatology[parts[1]] = f[key]
            return cls(tuple(str(n) for n in f["names"]), f["steps"], int(f["n_windows"]), sse, climatology)


def transition_pairs(data: SequenceData, rows: np.ndarray, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Consecutive (x_t, x_t+1) rows, both in ``rows`` and in one segment, with all modalities concatenated."""
    x = np.hstack([data.arrays[n] for n in names])
    rows = np.sort(rows)
    member = np.zeros(x.shape[0], dtype=bool)
    member[rows] = True
    src = rows[rows + 1 < x.shape[0]]
    src = src[member[src + 1] & (data.segment_ids[src] == data.segment_ids[src + 1])]
    return x[src], x[src + 1]


def _split_columns(x: np.ndarray, dims: dict[str, int]) -> dict[str, np.ndarray]:
    out, start = {}, 0
    for name, dim in dims.items():
        out[name] = x[..., start : start + dim]
        start += dim
    return out


@torch.no_grad()
def evaluate(
    model: MultimodalVAE,
    data: SequenceData,
    origins: np.ndarray,
    context_len: int,
    horizon: int,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
    conditions: list[tuple[str, ...]] | None = None,
    baselines: bool = True,
) -> Evaluation:
    """Score the model from every non-empty subset of its modalities (or the given conditions) on ``origins``.

    Baselines and the climatology use the "train" split of ``data``.
    """
    model.eval()
    names = model.names
    data = data.select(names)
    dims = {n: data.dims[n] for n in names}
    conditions = conditions or modality_subsets(names)
    steps = model.steps(horizon).numpy()
    r = model.config.reconstruct_steps
    methods = [vae_method(c) for c in conditions] + (list(BASELINES) if baselines else [])
    sse = {m: {n: np.zeros((steps.size, dims[n])) for n in names} for m in methods}
    train_mean = {n: data.arrays[n][data.splits["train"]].mean(axis=0) for n in names}
    climatology = {n: np.zeros((steps.size, dims[n])) for n in names}
    linear = None
    if baselines:
        linear = LinearRegression().fit(*transition_pairs(data, data.splits["train"], names))

    for _, context, target in data.batches(origins, context_len, batch_size, int(steps[0]), horizon):
        tensors = to_tensors(context, device)
        experts = model.encode_experts(tensors)
        for condition in conditions:
            out = model.decode_experts({n: experts[n] for n in condition}, tensors, horizon)
            for n in names:
                sse[vae_method(condition)][n] += ((out.predictions[n].cpu().numpy() - target[n]) ** 2).sum(axis=0)
        for n in names:
            climatology[n] += ((target[n] - train_mean[n]) ** 2).sum(axis=0)
        if baselines:
            last = np.hstack([context[n][:, -1] for n in names])
            rollout = [last]
            for _ in range(horizon):
                rollout.append(linear.predict(rollout[-1]))
            linear_pred = _split_columns(np.stack(rollout[1:], axis=1), dims)
            for n in names:
                sse["persistence"][n][r:] += ((target[n][:, r:] - context[n][:, -1:]) ** 2).sum(axis=0)
                sse["linear"][n][r:] += ((target[n][:, r:] - linear_pred[n]) ** 2).sum(axis=0)
    for method in BASELINES if baselines else ():
        for n in names:
            sse[method][n][:r] = np.nan
    return Evaluation(names, steps, int(origins.size), sse, climatology)


@torch.no_grad()
def predict(
    model: MultimodalVAE,
    data: SequenceData,
    origins: np.ndarray,
    context_len: int,
    horizon: int,
    inputs: tuple[str, ...] | list[str] | None = None,
    keep_steps: list[int] | None = None,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Predictions {name: [N, T, dim]} from the given input modalities (default all) at the kept step offsets
    (default all decoded steps -R+1 .. horizon)."""
    model.eval()
    inputs = tuple(inputs or model.names)
    steps = model.steps(horizon).numpy()
    rows = np.arange(steps.size) if keep_steps is None else np.array([int(np.flatnonzero(steps == k)[0]) for k in keep_steps])
    parts: dict[str, list[np.ndarray]] = {n: [] for n in model.names}
    for _, context, _ in data.select(inputs).batches(origins, context_len, batch_size):
        out = model(to_tensors(context, device), horizon)
        for n in model.names:
            parts[n].append(out.predictions[n][:, rows].cpu().numpy())
    return {n: np.concatenate(v) for n, v in parts.items()}
