"""Reconstruction/forecast loss over the decoded steps (R reconstructed context steps, then H forecast steps).

For every modality m with prediction p and target t of shape [B, T, dim]:

    loss_m = loss_weight_m * sum_c w_c * mean_{b,k}( s_k * l(p, t)[b, k, c] )        (w: normalised column weights)
           + diff_weight_m * mean( l(p[:, 1:] - p[:, :-1], t[:, 1:] - t[:, :-1]) )

l is the Huber loss (delta = the modality's huber_delta) or the squared error, and s_k are step weights: each
reconstructed step gets ``reconstruction_step_weight``, each forecast step 1, normalised to mean 1. The total is
the sum over modalities; the KL term is added by the training loop.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .modality import ModalitySpec

LOSS_KINDS = ("huber", "mse")
KL_SCOPES = ("subsets", "joint")


@dataclass
class LossConfig:
    kind: str = "huber"
    reconstruction_step_weight: float = 0.33  # weight of each reconstructed context step relative to a forecast step
    beta: float = 3e-2  # KL weight
    free_bits: float = 0.1  # per-dimension KL floor (nats)
    kl_scope: str = "subsets"  # KL on every input subset's posterior (MoPoE) or on the all-inputs posterior only

    def __post_init__(self) -> None:
        if self.kind not in LOSS_KINDS:
            raise ValueError(f"loss kind must be one of {LOSS_KINDS}")
        if self.kl_scope not in KL_SCOPES:
            raise ValueError(f"kl_scope must be one of {KL_SCOPES}")
        if self.reconstruction_step_weight < 0 or self.beta < 0 or self.free_bits < 0:
            raise ValueError("reconstruction_step_weight, beta and free_bits must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)


class ReconstructionLoss:
    def __init__(self, modalities: tuple[ModalitySpec, ...], config: LossConfig, reconstruct_steps: int) -> None:
        self.modalities = modalities
        self.config = config
        self.reconstruct_steps = reconstruct_steps
        self._column_weights = {
            m.name: None if m.column_weights is None else torch.tensor(m.column_weights) / sum(m.column_weights) for m in modalities
        }

    def step_weights(self, n_steps: int, device: torch.device) -> torch.Tensor:
        """[1, T, 1] weights of the decoded steps, mean 1."""
        r = min(self.reconstruct_steps, n_steps)
        w = torch.ones(n_steps, device=device)
        w[:r] = self.config.reconstruction_step_weight
        return (w / w.mean()).view(1, n_steps, 1)

    def _elementwise(self, p: torch.Tensor, t: torch.Tensor, delta: float) -> torch.Tensor:
        if self.config.kind == "huber":
            return F.huber_loss(p, t, reduction="none", delta=delta)
        return F.mse_loss(p, t, reduction="none")

    def modality_terms(self, spec: ModalitySpec, p: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(reconstruction term, difference term) of one modality, both unweighted by loss_weight/diff_weight."""
        per_column = (self._elementwise(p, t, spec.huber_delta) * self.step_weights(p.shape[1], p.device)).mean(dim=(0, 1))
        weights = self._column_weights[spec.name]
        recon = per_column.mean() if weights is None else (per_column * weights.to(p.device)).sum()
        if spec.diff_weight > 0 and p.shape[1] > 1:
            diff = self._elementwise(p[:, 1:] - p[:, :-1], t[:, 1:] - t[:, :-1], spec.huber_delta).mean()
        else:
            diff = p.new_zeros(())
        return recon, diff

    def __call__(self, predictions: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Total weighted loss and the per-modality reconstruction terms (for logging)."""
        total = None
        parts: dict[str, torch.Tensor] = {}
        for spec in self.modalities:
            recon, diff = self.modality_terms(spec, predictions[spec.name], targets[spec.name])
            term = spec.loss_weight * recon + spec.diff_weight * diff
            total = term if total is None else total + term
            parts[spec.name] = recon
        return total, parts
