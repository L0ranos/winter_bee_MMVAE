"""Modality specification and the registry of modality kinds.

A *modality* is one aligned time series with ``dim`` features per time step (a sound spectrum, a temperature
sensor, ...). Each modality is encoded by its own expert and decoded by its own head; what the expert and head
look like is decided by the modality's *kind*:

=========  ================================================  ==============================================
kind       expert (encoder)                                  head (decoder)
=========  ================================================  ==============================================
sequence   LSTM over the raw features                        LSTM over the decoder trunk output + Linear
spectrum   per-frame Conv1d stack over the feature axis,     Linear -> ConvTranspose1d stack -> Linear,
           max-pool, bottleneck, time pooling, LSTM          applied to every decoded step
=========  ================================================  ==============================================

A modality's decoded target is its own input features, so every modality is both an input and an output.
To add a new kind, implement an expert and a head in ``networks.py`` and call :func:`register_kind`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .networks import LSTMEncoder, LSTMHead, SpectralEncoder, SpectralHead


@dataclass(frozen=True)
class ModalityKind:
    """Expert and head classes of a kind, and the kind-specific options with their defaults."""

    encoder: type
    head: type
    default_options: dict[str, Any] = field(default_factory=dict)


MODALITY_KINDS: dict[str, ModalityKind] = {
    "sequence": ModalityKind(LSTMEncoder, LSTMHead),
    "spectrum": ModalityKind(
        SpectralEncoder,
        SpectralHead,
        {
            "conv_channels": [16, 32, 64],  # stride-2 Conv1d layers over the feature axis (mirrored by the head)
            "conv_kernel": 5,
            "pooled_bins": 16,  # adaptive max-pool length after the convolutions
            "bottleneck_dim": 256,  # Linear+ReLU between the CNN and the LSTM; 0 disables
            "time_pool": 3,  # average CNN features over blocks of this many frames before the LSTM
        },
    ),
}


def register_kind(name: str, encoder: type, head: type, default_options: dict[str, Any] | None = None) -> None:
    """Make a new modality kind available to :class:`ModalitySpec`.

    ``encoder(spec, z_dim, dropout)`` must map ``[B, T, spec.dim]`` to ``(mu, logvar)`` of shape ``[B, z_dim]``;
    ``head(spec, trunk_dim, hidden_dim, layers, dropout)`` must map ``[B, T, trunk_dim]`` to ``[B, T, spec.dim]``.
    """
    MODALITY_KINDS[name] = ModalityKind(encoder, head, dict(default_options or {}))


@dataclass
class ModalitySpec:
    """Everything the model and the loss need to know about one modality."""

    name: str
    dim: int  # features per time step
    kind: str = "sequence"  # key of MODALITY_KINDS
    # Expert
    hidden_dim: int = 64  # expert LSTM width
    layers: int = 1  # expert LSTM depth
    min_var: float = 0.0  # smooth floor on the expert's posterior variance (caps its weight in the PoE); 0 disables
    options: dict[str, Any] = field(default_factory=dict)  # kind-specific options, see MODALITY_KINDS
    # Residual decoding (ModelConfig.residual): this modality's anchor is the mean of its last anchor_frames inputs
    anchor_frames: int = 1
    # Loss: loss_weight * (column-weighted mean over features of the step-weighted loss) + diff_weight * (loss of
    # step-to-step differences). column_weights are relative (normalised to sum 1); None weights features equally.
    loss_weight: float = 1.0
    column_weights: tuple[float, ...] | None = None
    diff_weight: float = 0.0
    huber_delta: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in MODALITY_KINDS:
            raise ValueError(f"Modality '{self.name}': unknown kind '{self.kind}' (known: {sorted(MODALITY_KINDS)})")
        defaults = MODALITY_KINDS[self.kind].default_options
        unknown = set(self.options) - set(defaults)
        if unknown:
            raise ValueError(f"Modality '{self.name}': unknown {self.kind} options {sorted(unknown)}")
        self.options = {**defaults, **self.options}
        if self.column_weights is not None:
            self.column_weights = tuple(float(w) for w in self.column_weights)
            if len(self.column_weights) != self.dim or sum(self.column_weights) <= 0:
                raise ValueError(f"Modality '{self.name}': need {self.dim} non-negative column weights with a positive sum")
        checks = (
            (self.dim > 0, "dim must be > 0"),
            (self.hidden_dim > 0 and self.layers > 0, "hidden_dim and layers must be > 0"),
            (self.min_var >= 0, "min_var must be >= 0"),
            (self.anchor_frames > 0, "anchor_frames must be > 0"),
            (self.loss_weight >= 0 and self.diff_weight >= 0, "loss weights must be >= 0"),
            (self.huber_delta > 0, "huber_delta must be > 0"),
        )
        for ok, message in checks:
            if not ok:
                raise ValueError(f"Modality '{self.name}': {message}")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["column_weights"] = list(self.column_weights) if self.column_weights is not None else None
        return out

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModalitySpec":
        return cls(**values)
