"""Aligned multimodal time series and the windows cut from them.

A window with origin t (its last context row) has context rows t-C+1 .. t and decoded steps t-R+1 .. t+H
(C = context length, R = reconstructed context steps, H = horizon). A window is valid only if all its rows lie in
one continuous segment and in one split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def build_origins(segment_ids: np.ndarray, rows: np.ndarray, context_len: int, horizon: int) -> np.ndarray:
    """Origins of every window whose rows t-C+1 .. t+H all lie in ``rows`` and in one segment."""
    if context_len <= 0 or horizon < 0:
        raise ValueError("context_len must be > 0 and horizon >= 0")
    total = context_len + horizon
    n_starts = segment_ids.size - total + 1
    if rows.size == 0 or n_starts <= 0:
        return np.empty(0, dtype=np.int64)
    in_rows = np.zeros(segment_ids.size, dtype=bool)
    in_rows[rows] = True
    outside = np.r_[0, np.cumsum(~in_rows, dtype=np.int64)]
    changes = np.r_[0, np.cumsum(np.r_[False, segment_ids[1:] != segment_ids[:-1]], dtype=np.int64)]
    starts = np.arange(n_starts, dtype=np.int64)
    ends = starts + total
    valid = (outside[ends] == outside[starts]) & (changes[ends] == changes[starts + 1])
    return starts[valid] + context_len - 1


def evenly_spaced(origins: np.ndarray, max_count: int) -> np.ndarray:
    """At most max_count evenly spaced entries (0 = all)."""
    if max_count > 0 and origins.size > max_count:
        return origins[np.linspace(0, origins.size - 1, num=max_count, dtype=np.int64)]
    return origins


@dataclass
class SequenceData:
    """Modality arrays on a common regular time grid, with continuous segments and named splits."""

    arrays: dict[str, np.ndarray]  # name -> [N, dim] float32
    segment_ids: np.ndarray  # [N]; windows never cross a change of segment
    splits: dict[str, np.ndarray]  # split name -> row indices

    def __post_init__(self) -> None:
        n = self.segment_ids.shape[0]
        for name, values in self.arrays.items():
            if values.ndim != 2 or values.shape[0] != n:
                raise ValueError(f"Modality '{name}' must have shape [{n}, dim], got {values.shape}")

    @property
    def dims(self) -> dict[str, int]:
        return {name: int(values.shape[1]) for name, values in self.arrays.items()}

    def select(self, names: list[str] | tuple[str, ...]) -> "SequenceData":
        missing = [n for n in names if n not in self.arrays]
        if missing:
            raise KeyError(f"Modalities {missing} are not in the data (available: {list(self.arrays)})")
        return SequenceData({n: self.arrays[n] for n in names}, self.segment_ids, self.splits)

    def origins(self, split: str, context_len: int, horizon: int) -> np.ndarray:
        return build_origins(self.segment_ids, self.splits[split], context_len, horizon)

    def windows(self, origins: np.ndarray, first: int, last: int) -> dict[str, np.ndarray]:
        """Rows first .. last (inclusive, relative to each origin) of every modality: {name: [N, T, dim]}."""
        index = origins[:, None] + np.arange(first, last + 1, dtype=np.int64)
        return {name: values[index] for name, values in self.arrays.items()}

    def batches(self, origins: np.ndarray, context_len: int, batch_size: int, first: int | None = None, last: int | None = None):
        """Yield (slice, context, target) numpy batches; target spans steps first .. last when both are given."""
        for start in range(0, origins.size, batch_size):
            batch = origins[start : start + batch_size]
            target = self.windows(batch, first, last) if first is not None and last is not None else None
            yield slice(start, start + batch.size), self.windows(batch, -context_len + 1, 0), target


def to_tensors(windows: dict[str, np.ndarray], device: torch.device | str) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(np.ascontiguousarray(v)).to(device) for name, v in windows.items()}


class WindowLoader:
    """Mini-batches of (context, target) dicts gathered by index arithmetic from device-resident arrays.

    With ``windows_per_epoch`` > 0, every pass draws a fresh random subset of that many windows, so all windows are
    used over training while an epoch stays short. With ``shuffle`` the order is random, otherwise chronological.
    """

    def __init__(
        self,
        arrays: dict[str, torch.Tensor],
        origins: np.ndarray,
        context_len: int,
        horizon: int,
        reconstruct_steps: int,
        batch_size: int,
        shuffle: bool = False,
        windows_per_epoch: int = 0,
        generator: torch.Generator | None = None,
    ) -> None:
        if reconstruct_steps > context_len:
            raise ValueError("reconstruct_steps cannot exceed context_len")
        self.arrays = arrays
        device = next(iter(arrays.values())).device
        self.origins = torch.as_tensor(np.asarray(origins, dtype=np.int64), device=device)
        self.context_offsets = torch.arange(-context_len + 1, 1, device=device)
        self.target_offsets = torch.arange(-reconstruct_steps + 1, horizon + 1, device=device)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.windows_per_epoch = int(windows_per_epoch) if 0 < windows_per_epoch < self.origins.numel() else 0
        self.generator = generator

    @property
    def num_windows(self) -> int:
        return self.windows_per_epoch or int(self.origins.numel())

    def __len__(self) -> int:
        return -(-self.num_windows // self.batch_size)

    def __iter__(self):
        n = int(self.origins.numel())
        if self.shuffle or self.windows_per_epoch:
            order = torch.randperm(n, generator=self.generator).to(self.origins.device)[: self.num_windows]
        else:
            order = torch.arange(n, device=self.origins.device)
        for start in range(0, order.numel(), self.batch_size):
            origins = self.origins[order[start : start + self.batch_size]]
            context = {k: v[origins[:, None] + self.context_offsets] for k, v in self.arrays.items()}
            target = {k: v[origins[:, None] + self.target_offsets] for k, v in self.arrays.items()}
            yield context, target
