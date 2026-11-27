"""Load a prepared dataset (see :mod:`beehive.data_prep`) as :class:`mmvae.SequenceData` plus the metadata needed to
show values in physical units. Every modality listed in ``prepare_config.json["modalities"]`` is loaded."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from mmvae import SequenceData

from .data_prep import SPLIT_NAMES


@dataclass
class ModalityInfo:
    name: str
    label: str  # human-readable name
    kind: str  # suggested mmvae modality kind ("spectrum" or "sequence")
    columns: list[str]  # feature names
    unit: str  # physical unit after to_physical()
    transform: str  # "log10" (values are log10 power; shown in dB) or "none"
    mean: np.ndarray  # standardisation statistics of the training rows, [dim]
    scale: np.ndarray

    @property
    def dim(self) -> int:
        return len(self.columns)

    def to_physical(self, values: np.ndarray, columns=slice(None)) -> np.ndarray:
        """Standardised values [..., len(columns)] -> physical units (dB for log10 power)."""
        physical = values * self.scale[columns] + self.mean[columns]
        return 10.0 * physical if self.transform == "log10" else physical

    def column_indices(self, keys: list[str]) -> list[int]:
        """Indices of the columns named by keys; a key matches a column name or its first word ("dT" -> "dT 60 min")."""
        indices = []
        for key in keys:
            matches = [j for j, column in enumerate(self.columns) if column == key or column.split()[0] == key]
            if not matches:
                raise ValueError(f"Modality '{self.name}' has no column '{key}' (columns: {self.columns})")
            indices += [j for j in matches if j not in indices]
        return indices

    def select(self, indices: list[int]) -> "ModalityInfo":
        return replace(self, columns=[self.columns[j] for j in indices], mean=self.mean[indices], scale=self.scale[indices])


@dataclass
class BeehiveDataset:
    directory: Path
    data: SequenceData  # standardised modality arrays (all prepared modalities and columns), segments and splits
    modalities: dict[str, ModalityInfo]
    times: np.ndarray  # datetime64[ns] of every row
    recorded: np.ndarray  # False for rows filled across a recording pause
    split_block: np.ndarray  # block id (day) each row was assigned to a split by
    spectra_freqs: np.ndarray  # Hz
    config: dict  # prepare_config.json

    @classmethod
    def load(cls, directory: Path) -> "BeehiveDataset":
        config = json.loads((directory / "prepare_config.json").read_text(encoding="utf-8"))
        if "modalities" not in config:
            raise ValueError(f"{directory} was prepared by an earlier code version; prepare it again.")
        with np.load(directory / "prepared_dataset.npz") as npz, np.load(directory / "scalers.npz") as scalers:
            split = npz["split"]
            data = SequenceData(
                arrays={name: npz[name].astype(np.float32) for name in config["modalities"]},
                segment_ids=npz["segment_id"].astype(np.int64),
                splits={name: np.flatnonzero(split == code) for code, name in enumerate(SPLIT_NAMES)},
            )
            modalities = {
                name: ModalityInfo(name=name, mean=scalers[f"{name}_mean"], scale=scalers[f"{name}_scale"], **meta)
                for name, meta in config["modalities"].items()
            }
            return cls(directory, data, modalities, npz["time"], npz["recorded"], npz["split_block"], npz["spectra_freqs"], config)

    def view(self, names: list[str] | tuple[str, ...], columns: dict[str, list[str]] | None = None) -> tuple[SequenceData, dict[str, ModalityInfo]]:
        """The data a model sees: the named modalities, each optionally restricted to some of its columns
        (``columns`` = {modality: [column keys]}, see :meth:`ModalityInfo.column_indices`)."""
        columns = columns or {}
        unknown = [n for n in [*names, *columns] if n not in self.modalities]
        if unknown:
            raise ValueError(f"Modalities {unknown} are not in {self.directory} (prepared: {list(self.modalities)})")
        if set(columns) - set(names):
            raise ValueError(f"Column selection for {sorted(set(columns) - set(names))}, which are not among the modalities {list(names)}")
        arrays, infos = {}, {}
        for name in names:
            info = self.modalities[name]
            indices = info.column_indices(columns[name]) if name in columns else list(range(info.dim))
            arrays[name] = self.data.arrays[name][:, indices]
            infos[name] = info.select(indices)
        return SequenceData(arrays, self.data.segment_ids, self.data.splits), infos

    def with_training_blocks(self, data: SequenceData, fraction: float, seed: int) -> SequenceData:
        """``data`` with its training rows restricted to a seeded random fraction of the training blocks (days)."""
        train = data.splits["train"]
        blocks = np.unique(self.split_block[train])
        keep = np.random.default_rng(seed).choice(blocks, size=max(1, int(round(fraction * blocks.size))), replace=False)
        return SequenceData(data.arrays, data.segment_ids, {**data.splits, "train": train[np.isin(self.split_block[train], keep)]})

    @property
    def delta_minutes(self) -> int:
        return int(self.config.get("temperature_delta_minutes", 60))
