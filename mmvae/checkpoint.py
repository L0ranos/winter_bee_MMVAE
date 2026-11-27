"""Checkpoints: the model configuration and weights, plus free-form metadata (training settings, data provenance)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .model import ModelConfig, MultimodalVAE

FORMAT = "mmvae.v2"


def save_checkpoint(path: Path, model: MultimodalVAE, epoch: int | None = None, **metadata: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format": FORMAT, "model_config": model.config.to_dict(), "state_dict": model.state_dict(), "epoch": epoch, "metadata": metadata},
        path,
    )


def load_checkpoint(path: Path, map_location: Any = "cpu") -> tuple[MultimodalVAE, dict[str, Any]]:
    """(model in eval mode, {"epoch": ..., **metadata})."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
        raise ValueError(f"{path} is not an {FORMAT} checkpoint (checkpoints of earlier code versions are not supported)")
    model = MultimodalVAE(ModelConfig.from_dict(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), {"epoch": checkpoint.get("epoch"), **checkpoint.get("metadata", {})}
