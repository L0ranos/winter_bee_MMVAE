"""Latent posteriors of windows and model-agnostic diagnostics of the latent space.

For every window the experts are run once; the product-of-experts posterior of every non-empty modality subset is
derived from them. The full set (last subset) is the inference latent.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from .model import MultimodalVAE, modality_subsets, product_of_experts
from .windows import SequenceData, to_tensors

ACTIVE_VARIANCE = 0.01  # a latent dimension is "active" if its posterior mean varies more than this over windows


@dataclass
class LatentSet:
    names: tuple[str, ...]  # modalities, model order
    origins: np.ndarray
    subsets: list[tuple[str, ...]]  # full set last
    subset_mu: np.ndarray  # [S, N, Z]
    subset_logvar: np.ndarray
    expert_logvar: np.ndarray  # [M, N, Z] raw expert log-variances (without the prior)

    @property
    def mu(self) -> np.ndarray:
        return self.subset_mu[-1]

    @property
    def logvar(self) -> np.ndarray:
        return self.subset_logvar[-1]

    def single(self, name: str) -> np.ndarray:
        """Posterior mean from one modality alone (expert x prior)."""
        return self.subset_mu[self.subsets.index((name,))]


@torch.no_grad()
def encode_latents(model: MultimodalVAE, data: SequenceData, origins: np.ndarray, context_len: int, batch_size: int = 256, device: torch.device | str = "cpu") -> LatentSet:
    model.eval()
    subsets = modality_subsets(model.names)
    parts: dict[str, list[np.ndarray]] = {"mu": [], "logvar": [], "expert_logvar": []}
    for _, context, _ in data.select(model.names).batches(origins, context_len, batch_size):
        experts = model.encode_experts(to_tensors(context, device))
        fused = [product_of_experts([experts[n][0] for n in s], [experts[n][1] for n in s]) for s in subsets]
        parts["mu"].append(torch.stack([f[0] for f in fused]).cpu().numpy())
        parts["logvar"].append(torch.stack([f[1] for f in fused]).cpu().numpy())
        parts["expert_logvar"].append(torch.stack([experts[n][1] for n in model.names]).cpu().numpy())
    stacked = {k: np.concatenate(v, axis=1) for k, v in parts.items()}
    return LatentSet(model.names, origins, subsets, stacked["mu"], stacked["logvar"], stacked["expert_logvar"])


def save_latents(path: Path, latents: dict[str, LatentSet], times: dict[str, np.ndarray] | None = None) -> None:
    """latents.npz: per split ``{split}_origins``, ``{split}_mu``/``_logvar`` (inference posterior) and
    ``{split}_{modality}_mu`` (single-modality posteriors), plus ``{split}_times`` when given."""
    out: dict[str, np.ndarray] = {}
    for split, lat in latents.items():
        out[f"{split}_origins"] = lat.origins
        out[f"{split}_mu"], out[f"{split}_logvar"] = lat.mu, lat.logvar
        for name in lat.names:
            out[f"{split}_{name}_mu"] = lat.single(name)
        if times is not None:
            out[f"{split}_times"] = times[split]
    np.savez(path, **out)


def kl_per_dim(mu: np.ndarray, logvar: np.ndarray) -> np.ndarray:
    """Mean KL to N(0, 1) per latent dimension."""
    return (-0.5 * (1.0 + logvar - mu**2 - np.exp(logvar))).mean(axis=0)


def expert_precision_shares(lat: LatentSet) -> np.ndarray:
    """[M + 1, N, Z] share of the full-set posterior precision held by every expert and (last) the prior."""
    precision = np.exp(-np.clip(lat.expert_logvar, -20.0, 20.0))
    total = precision.sum(axis=0) + 1.0
    return np.concatenate([precision / total, (1.0 / total)[None]], axis=0)


def _auc_smaller(matched: np.ndarray, reference: np.ndarray) -> float:
    """P(matched < reference) (Mann-Whitney)."""
    ranks = rankdata(np.concatenate([matched, reference]))
    n1, n2 = matched.size, reference.size
    return float(1.0 - (ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2))


def cross_modal_agreement(lat: LatentSet, seed: int = 0, max_pairs: int = 5000) -> dict[tuple[str, str], dict[str, np.ndarray | float]]:
    """Do the single-modality posteriors place a window at the same point?

    For every pair of single-modality posteriors (and each against the joint one): squared distance of the means for
    the same window ("matched") and for a random other window ("shuffled"), raw and with each cloud's centroid
    removed ("centred"), normalised by the total variance of the joint mean. ``auc`` = P(centred matched <
    centred shuffled): 1 = the experts agree on every window, 0.5 = no agreement.
    """
    rng = np.random.default_rng(seed)
    total = max(float(lat.mu.var(axis=0).sum()), 1e-12)
    means = {n: lat.single(n) for n in lat.names}
    means["joint"] = lat.mu
    perm = rng.permutation(lat.mu.shape[0])
    sub = np.linspace(0, lat.mu.shape[0] - 1, num=min(max_pairs, lat.mu.shape[0]), dtype=np.int64)
    pairs = [*combinations(lat.names, 2), *((n, "joint") for n in lat.names)]
    out = {}
    for a, b in pairs:
        ma, mb = means[a], means[b]
        ca, cb = ma - ma.mean(axis=0), mb - mb.mean(axis=0)

        def dist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return np.sum((x - y) ** 2, axis=1) / total

        stats: dict[str, np.ndarray | float] = {
            "matched": dist(ma, mb),
            "shuffled": dist(ma, mb[perm]),
            "centred": dist(ca, cb),
            "centred_shuffled": dist(ca, cb[perm]),
        }
        stats["auc"] = _auc_smaller(stats["centred"][sub], stats["centred_shuffled"][sub])
        out[(a, b)] = stats
    return out
