"""Multimodal sequence VAE for any set of modalities.

    inputs {name: [B, C, dim]} -- one expert per given modality --> (mu, logvar) per expert
        -- product of experts (with a N(0, I) prior expert) --> latent z [B, z_dim]
        -- decoder trunk LSTM over the steps -R+1 .. H (z repeated, + sinusoidal step features) --
        -- one head per modality --> predictions {name: [B, R + H, dim]}

Steps -R+1 .. 0 reconstruct the last R context steps (R = ``reconstruct_steps``), steps 1 .. H forecast.
Every modality is decoded, including modalities missing from ``inputs`` (cross-modal reconstruction).

Fusion:
- ``mopoe`` (Mixture of Products of Experts): in training every batch row is decoded from the posterior of one
  random non-empty subset of the given modalities, so every subset posterior learns to describe the whole state;
  the KL term averages over all subset posteriors.
- ``poe``: training always decodes from the product of all given experts.
At inference both decode from the posterior mean of the product of all given experts.

Residual decoding (``residual=True``): every modality's prediction is added to its anchor (mean of its last
``anchor_frames`` context frames); modalities that did not inform z get a zero anchor, and the decoder trunk
receives the presence mask so it knows which anchors are real.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import torch
from torch import nn

from .modality import MODALITY_KINDS, ModalitySpec
from .networks import step_encoding

FUSION_MODES = ("mopoe", "poe")


@dataclass
class ModelConfig:
    """Complete architecture; stored in every checkpoint."""

    modalities: tuple[ModalitySpec, ...]
    z_dim: int = 64
    fusion: str = "mopoe"
    expert_dropout: float = 0.1  # between stacked expert LSTM layers
    trunk_hidden_dim: int = 192
    trunk_layers: int = 1
    trunk_dropout: float = 0.25  # on the trunk output (and between trunk layers)
    head_hidden_dim: int = 64  # sequence heads
    head_layers: int = 1
    head_dropout: float = 0.1  # on the sequence-head LSTM output
    step_features: int = 16  # even number of sinusoidal step-offset features fed to the trunk; 0 disables
    reconstruct_steps: int = 0  # R: also decode the last R context steps
    residual: bool = False

    def __post_init__(self) -> None:
        self.modalities = tuple(m if isinstance(m, ModalitySpec) else ModalitySpec.from_dict(m) for m in self.modalities)
        checks = (
            (len(self.modalities) > 0, "at least one modality is required"),
            (len(set(self.names)) == len(self.names), "modality names must be unique"),
            (self.fusion in FUSION_MODES, f"fusion must be one of {FUSION_MODES}"),
            (self.z_dim > 0, "z_dim must be > 0"),
            (self.trunk_hidden_dim > 0 and self.trunk_layers > 0, "trunk size must be > 0"),
            (self.head_hidden_dim > 0 and self.head_layers > 0, "head size must be > 0"),
            (self.step_features >= 0 and self.step_features % 2 == 0, "step_features must be an even number >= 0"),
            (self.reconstruct_steps >= 0, "reconstruct_steps must be >= 0"),
            (all(0.0 <= p < 1.0 for p in (self.expert_dropout, self.trunk_dropout, self.head_dropout)), "dropout must be in [0, 1)"),
        )
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.modalities)

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "modalities"}
        out["modalities"] = [m.to_dict() for m in self.modalities]
        return out

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        return cls(**values)


def product_of_experts(mus: list[torch.Tensor], logvars: list[torch.Tensor], eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Precision-weighted fusion of Gaussian experts together with a N(0, I) prior expert."""
    mu = torch.stack(mus)
    # Bounded so exp() cannot overflow into inf and produce NaN gradients.
    precision = torch.exp(-torch.stack(logvars).clamp(-20.0, 20.0))
    precision_sum = 1.0 + precision.sum(dim=0)  # the prior contributes precision 1 and mean 0
    return (mu * precision).sum(dim=0) / precision_sum, -torch.log(precision_sum.clamp_min(eps))


def modality_subsets(names: tuple[str, ...] | list[str]) -> list[tuple[str, ...]]:
    """Every non-empty subset of names, smallest first, in name order; the full set is last."""
    return [tuple(names[i] for i in c) for size in range(1, len(names) + 1) for c in combinations(range(len(names)), size)]


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor, free_bits: float = 0.0) -> torch.Tensor:
    """KL[q || N(0, I)] per latent dimension, averaged over all leading axes, floored at free_bits, then averaged over
    dimensions (a mean, not a sum: beta is relative to a per-dimension KL)."""
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    per_dim = kl.reshape(-1, kl.shape[-1]).mean(dim=0)
    if free_bits > 0:
        per_dim = per_dim.clamp(min=free_bits)
    return per_dim.mean()


@dataclass
class VAEOutput:
    predictions: dict[str, torch.Tensor]  # name -> [B, R + H, dim] for steps -R+1 .. H
    mu: torch.Tensor  # [B, Z] posterior of all given modalities
    logvar: torch.Tensor
    subsets: list[tuple[str, ...]] = field(default_factory=list)  # order of subset_mu; full set last
    subset_mu: torch.Tensor | None = None  # [S, B, Z]
    subset_logvar: torch.Tensor | None = None


class Decoder(nn.Module):
    """Shared LSTM trunk over the decoded steps, with one head per modality."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.step_features = cfg.step_features
        presence_dim = len(cfg.modalities) if cfg.residual else 0
        self.trunk = nn.LSTM(
            cfg.z_dim + presence_dim + cfg.step_features,
            cfg.trunk_hidden_dim,
            num_layers=cfg.trunk_layers,
            dropout=cfg.trunk_dropout if cfg.trunk_layers > 1 else 0.0,
            batch_first=True,
        )
        # Applied to the trunk output, so the dropout also acts with a single trunk layer.
        self.trunk_dropout = nn.Dropout(cfg.trunk_dropout)
        self.heads = nn.ModuleDict(
            {
                spec.name: MODALITY_KINDS[spec.kind].head(spec, cfg.trunk_hidden_dim, cfg.head_hidden_dim, cfg.head_layers, cfg.head_dropout)
                for spec in cfg.modalities
            }
        )

    def forward(self, z: torch.Tensor, steps: torch.Tensor, presence: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t = z.shape[0], steps.numel()
        latent = z if presence is None else torch.cat([z, presence], dim=1)
        x = latent.unsqueeze(1).expand(-1, t, -1)
        if self.step_features:
            x = torch.cat([x, step_encoding(steps, self.step_features).to(z.dtype).unsqueeze(0).expand(b, -1, -1)], dim=2)
        h = self.trunk_dropout(self.trunk(x)[0])
        return {name: head(h) for name, head in self.heads.items()}


class MultimodalVAE(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.specs = {spec.name: spec for spec in config.modalities}
        self.experts = nn.ModuleDict(
            {spec.name: MODALITY_KINDS[spec.kind].encoder(spec, config.z_dim, config.expert_dropout) for spec in config.modalities}
        )
        self.decoder = Decoder(config)

    @property
    def names(self) -> tuple[str, ...]:
        return self.config.names

    def steps(self, horizon: int, device: torch.device | str | None = None) -> torch.Tensor:
        """Decoded step offsets -R+1 .. horizon."""
        return torch.arange(-self.config.reconstruct_steps + 1, horizon + 1, device=device)

    def encode_experts(self, inputs: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """(mu, logvar) of every given modality's expert, in model order. Missing modalities are simply absent."""
        unknown = set(inputs) - set(self.names)
        if unknown:
            raise KeyError(f"Unknown modalities {sorted(unknown)}; the model has {list(self.names)}")
        if not inputs:
            raise ValueError("At least one modality is required")
        return {name: self.experts[name](inputs[name]) for name in self.names if name in inputs}

    def posterior(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference posterior (product of the given experts and the prior), [B, Z] each."""
        experts = self.encode_experts(inputs)
        return product_of_experts([e[0] for e in experts.values()], [e[1] for e in experts.values()])

    def forward(self, inputs: dict[str, torch.Tensor], horizon: int) -> VAEOutput:
        return self.decode_experts(self.encode_experts(inputs), inputs, horizon)

    def decode_experts(
        self,
        experts: dict[str, tuple[torch.Tensor, torch.Tensor]],
        inputs: dict[str, torch.Tensor],
        horizon: int,
    ) -> VAEOutput:
        """Fuse the given experts and decode every modality. Lets callers reuse one expert pass for several subsets."""
        present = tuple(experts)
        subsets = modality_subsets(present)
        fused = [product_of_experts([experts[n][0] for n in s], [experts[n][1] for n in s]) for s in subsets]
        subset_mu = torch.stack([f[0] for f in fused])
        subset_logvar = torch.stack([f[1] for f in fused])
        mu, logvar = subset_mu[-1], subset_logvar[-1]
        b = mu.shape[0]

        table = torch.tensor([[n in s for n in self.names] for s in subsets], dtype=mu.dtype, device=mu.device)
        if self.training and self.config.fusion == "mopoe":
            # Balanced random assignment of batch rows to subset posteriors.
            component = torch.randperm(b, device=mu.device) % len(subsets)
            rows = torch.arange(b, device=mu.device)
            z = self._sample(subset_mu[component, rows], subset_logvar[component, rows])
            presence = table[component]
        else:
            z = self._sample(mu, logvar) if self.training else mu
            presence = table[-1].expand(b, -1)

        steps = self.steps(horizon, mu.device)
        predictions = self.decoder(z, steps, presence if self.config.residual else None)
        if self.config.residual:
            for i, name in enumerate(self.names):
                if name in inputs:
                    frames = self.specs[name].anchor_frames
                    anchor = inputs[name][:, -frames:].mean(dim=1, keepdim=True)
                    predictions[name] = predictions[name] + anchor * presence[:, i, None, None]
        return VAEOutput(predictions, mu, logvar, subsets, subset_mu, subset_logvar)

    def decode(self, z: torch.Tensor, horizon: int) -> dict[str, torch.Tensor]:
        """Raw decoder output for latent codes z [B, Z] (all modalities flagged present, no residual anchors)."""
        presence = torch.ones((z.shape[0], len(self.names)), dtype=z.dtype, device=z.device) if self.config.residual else None
        return self.decoder(z, self.steps(horizon, z.device), presence)

    def kl_loss(self, out: VAEOutput, free_bits: float = 0.0, scope: str = "subsets") -> torch.Tensor:
        """KL term of the objective: averaged over every input subset's posterior ("subsets", the MoPoE objective), or
        on the posterior of all given inputs only ("joint")."""
        if scope == "subsets":
            return kl_divergence(out.subset_mu, out.subset_logvar, free_bits)
        return kl_divergence(out.mu, out.logvar, free_bits)

    @staticmethod
    def _sample(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
