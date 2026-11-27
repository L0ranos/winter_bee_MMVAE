"""What the report and plot stages share: the trained model, the dataset and the window settings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch

from mmvae import MultimodalVAE, SequenceData, evenly_spaced, predict

from .dataset import BeehiveDataset, ModalityInfo

# Modalities with at most this many features are also reported and plotted feature by feature.
MAX_COLUMNS_SHOWN = 8


@dataclass
class Run:
    args: argparse.Namespace
    dataset: BeehiveDataset  # everything prepared (all modalities and columns)
    model: MultimodalVAE
    device: torch.device
    context_len: int
    horizon: int
    data: SequenceData  # what the model sees: its modalities, restricted to its columns
    infos: dict[str, ModalityInfo]  # descriptions of exactly those modalities/columns

    @property
    def names(self) -> tuple[str, ...]:
        return self.model.names

    @property
    def reconstruct_steps(self) -> int:
        return self.model.config.reconstruct_steps

    def info(self, name: str) -> ModalityInfo:
        return self.infos[name]

    def origins(self, split: str | None = None, horizon: int | None = None, max_windows: int = 0) -> np.ndarray:
        """Evenly spaced origins of complete windows (default: --eval-split, the model's horizon, all windows)."""
        split = split or self.args.eval_split
        horizon = self.horizon if horizon is None else horizon
        return evenly_spaced(self.data.origins(split, self.context_len, horizon), max_windows)

    def predict(self, origins: np.ndarray, inputs=None, keep_steps=None, horizon: int | None = None) -> dict[str, np.ndarray]:
        horizon = self.horizon if horizon is None else horizon
        return predict(self.model, self.data, origins, self.context_len, horizon, inputs, keep_steps, self.args.eval_batch_size, self.device)

    def outputs(self) -> list[tuple[str, str, slice]]:
        """(modality, label, columns) rows of the reports: every modality, and each feature of small modalities."""
        rows = []
        for name in self.names:
            info = self.info(name)
            rows.append((name, info.label, slice(None)))
            if 1 < info.dim <= MAX_COLUMNS_SHOWN:
                rows += [(name, f"{info.label}: {col}", slice(j, j + 1)) for j, col in enumerate(info.columns)]
        return rows


def inputs_label(inputs: tuple[str, ...] | list[str]) -> str:
    return " + ".join(inputs)
