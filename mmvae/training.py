"""Training loop: KL warm-up, optional modality dropout, early stopping on a cross-modal validation objective.

Validation objective (monitored for early stopping, LR schedule and the best checkpoint):

    mean over every non-empty subset S of the modalities of loss(decode(posterior mean of S)) + beta * KL

i.e. how well *every* combination of available modalities describes the whole window, evaluated at the full
beta. This is the eval-mode counterpart of the MoPoE training objective, so model selection rewards a latent that
works for missing modalities, not only the all-modalities latent.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import save_checkpoint
from .loss import LossConfig, ReconstructionLoss
from .model import ModelConfig, MultimodalVAE, modality_subsets
from .windows import SequenceData, WindowLoader, evenly_spaced


@dataclass
class TrainConfig:
    context_len: int = 180
    horizon: int = 60
    epochs: int = 80
    batch_size: int = 128
    lr: float = 2e-4
    weight_decay: float = 1e-3  # AdamW decoupled weight decay
    grad_clip: float = 1.0  # gradient-norm clipping; 0 disables
    epoch_fraction: float = 0.2  # share of the training windows drawn (afresh) for every epoch
    kl_warmup_epochs: int = 15  # beta ramps linearly from 0 over this many epochs
    lr_plateau_patience: int = 4  # multiply the LR by lr_plateau_factor after this many epochs without improvement (after warm-up); 0 disables
    lr_plateau_factor: float = 0.5
    early_stopping_patience: int = 20  # 0 disables
    modality_dropout: dict[str, float] = field(default_factory=dict)  # per-batch probability of withholding a modality
    val_windows: int = 0  # evenly spaced validation windows scored every epoch (0 = all; neighbours overlap almost fully)
    train_eval_windows: int = 2048  # also score the validation objective on this many training windows (gap diagnostic)
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.context_len <= 0 or self.horizon < 0:
            raise ValueError("context_len must be > 0 and horizon >= 0")
        if not 0.0 < self.epoch_fraction <= 1.0:
            raise ValueError("epoch_fraction must be in (0, 1]")
        if not all(0.0 <= p < 1.0 for p in self.modality_dropout.values()):
            raise ValueError("modality dropout probabilities must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainResult:
    best_path: Path
    last_path: Path
    best_epoch: int
    best_loss: float


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def drop_modalities(context: dict[str, torch.Tensor], probabilities: dict[str, float]) -> dict[str, torch.Tensor]:
    """Withhold modalities from the encoder for this batch, each with its probability; at least one is kept."""
    if not probabilities:
        return context
    names = list(context)
    keep = [name for name in names if torch.rand(()) >= probabilities.get(name, 0.0)]
    if not keep:
        keep = [names[int(torch.randint(len(names), ()))]]
    return {name: context[name] for name in keep}


@torch.no_grad()
def validation_objective(model: MultimodalVAE, loss_fn: ReconstructionLoss, loader: WindowLoader, horizon: int, loss_config: LossConfig) -> dict[str, float]:
    """Eval-mode subset-mean reconstruction loss ("recon"), its per-modality terms, the all-modalities loss
    ("recon_joint") and the KL term, averaged over windows."""
    model.eval()
    subsets = modality_subsets(model.names)
    sums: dict[str, float] = {}
    n = 0
    for context, target in loader:
        experts = model.encode_experts(context)
        b = next(iter(context.values())).shape[0]
        recon_total = 0.0
        part_totals = dict.fromkeys(model.names, 0.0)
        for subset in subsets:
            out = model.decode_experts({name: experts[name] for name in subset}, context, horizon)
            recon, parts = loss_fn(out.predictions, target)
            recon_total += float(recon) / len(subsets)
            for name, value in parts.items():
                part_totals[name] += float(value) / len(subsets)
        # The last subset is the full set: its output carries every subset posterior for the KL term.
        values = {"recon": recon_total, "recon_joint": float(recon), "kl": float(model.kl_loss(out, loss_config.free_bits, loss_config.kl_scope))}
        values.update({f"recon_{name}": v for name, v in part_totals.items()})
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + value * b
        n += b
    return {key: value / n for key, value in sums.items()}


def _write_history(path: Path, rows: list[dict[str, float]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(
    model_config: ModelConfig,
    loss_config: LossConfig,
    train_config: TrainConfig,
    data: SequenceData,
    out_dir: Path,
    metadata: dict[str, Any] | None = None,
) -> TrainResult:
    """Train a model on the "train" split, select on "val", and write to out_dir:
    model_best.pt, model_last.pt, history.csv and run_config.json."""
    cfg = train_config
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = data.select(model_config.names)
    for spec in model_config.modalities:
        if data.dims[spec.name] != spec.dim:
            raise ValueError(f"Modality '{spec.name}' has {data.dims[spec.name]} features in the data but dim={spec.dim} in the model")
    if "val" not in data.splits or data.origins("val", cfg.context_len, cfg.horizon).size == 0:
        raise ValueError("A non-empty 'val' split is required for model selection")
    r = model_config.reconstruct_steps
    arrays = {name: torch.from_numpy(values).to(device) for name, values in data.arrays.items()}
    origins = {split: data.origins(split, cfg.context_len, cfg.horizon) for split in ("train", "val")}
    loader = dict(context_len=cfg.context_len, horizon=cfg.horizon, reconstruct_steps=r, batch_size=cfg.batch_size)
    train_loader = WindowLoader(
        arrays, origins["train"], shuffle=True, windows_per_epoch=math.ceil(origins["train"].size * cfg.epoch_fraction), generator=generator, **loader
    )
    val_loader = WindowLoader(arrays, evenly_spaced(origins["val"], cfg.val_windows), **loader)
    train_eval_loader = WindowLoader(arrays, evenly_spaced(origins["train"], cfg.train_eval_windows), **loader) if cfg.train_eval_windows > 0 else None

    model = MultimodalVAE(model_config).to(device)
    loss_fn = ReconstructionLoss(model_config.modalities, loss_config, r)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.lr_plateau_patience > 0:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=cfg.lr_plateau_factor, patience=cfg.lr_plateau_patience, min_lr=1e-6)

    meta = {"train_config": cfg.to_dict(), "loss_config": loss_config.to_dict(), **(metadata or {})}
    run_config = {"model_config": model_config.to_dict(), **meta}
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Modalities: {', '.join(f'{s.name} ({s.kind}, {s.dim})' for s in model_config.modalities)}; device {device}")
    print(f"Windows: train {origins['train'].size} ({train_loader.num_windows} per epoch), val {origins['val'].size} ({val_loader.num_windows} scored)")
    print(f"Model: {n_params / 1e6:.2f} M parameters, fusion {model_config.fusion}, z {model_config.z_dim}, residual {model_config.residual}")

    best_path, last_path = out_dir / "model_best.pt", out_dir / "model_last.pt"
    history: list[dict[str, float]] = []
    best_epoch, best_loss, since_best = 0, math.inf, 0
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        beta = loss_config.beta * min(1.0, epoch / cfg.kl_warmup_epochs) if cfg.kl_warmup_epochs > 0 else loss_config.beta
        model.train()
        totals = torch.zeros(3, device=device)
        n_seen = 0
        for context, target in train_loader:
            out = model(drop_modalities(context, cfg.modality_dropout), horizon=cfg.horizon)
            recon, _ = loss_fn(out.predictions, target)
            kl = model.kl_loss(out, loss_config.free_bits, loss_config.kl_scope)
            loss = recon + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            b = target[model.names[0]].shape[0]
            totals += torch.stack([loss.detach(), recon.detach(), kl.detach()]) * b
            n_seen += b
        train_loss, train_recon, train_kl = (totals / n_seen).tolist()

        val = validation_objective(model, loss_fn, val_loader, cfg.horizon, loss_config)
        # Monitored at the full beta, so warm-up epochs (small beta) are not favoured.
        monitor = val["recon"] + loss_config.beta * val["kl"]
        row = {"epoch": epoch, "beta": beta, "lr": opt.param_groups[0]["lr"], "train_loss": train_loss, "train_recon": train_recon,
               "train_kl": train_kl, "val_loss": monitor, **{f"val_{k}": v for k, v in val.items()}, "seconds": 0.0}
        if train_eval_loader is not None:
            row["train_eval_recon"] = validation_objective(model, loss_fn, train_eval_loader, cfg.horizon, loss_config)["recon"]
        row["seconds"] = time.time() - start  # elapsed since the start of training
        history.append(row)
        _write_history(out_dir / "history.csv", history)
        print(
            f"Epoch {epoch}/{cfg.epochs} | beta {beta:.2e} | lr {row['lr']:.2e} | train {train_loss:.5f} (recon {train_recon:.5f}, kl {train_kl:.3f})"
            f" | val {monitor:.5f} (recon {val['recon']:.5f}, all-modalities {val['recon_joint']:.5f}, kl {val['kl']:.3f})"
            + (f" | train eval-mode recon {row['train_eval_recon']:.5f}" if "train_eval_recon" in row else ""),
            flush=True,
        )

        if math.isfinite(monitor) and monitor < best_loss:
            best_epoch, best_loss, since_best = epoch, monitor, 0
            save_checkpoint(best_path, model, epoch=epoch, **meta)
        else:
            since_best += 1
        if scheduler is not None and epoch > cfg.kl_warmup_epochs:
            scheduler.step(monitor)
        if cfg.early_stopping_patience > 0 and since_best >= cfg.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}: no improvement for {cfg.early_stopping_patience} epochs.")
            break

    save_checkpoint(last_path, model, epoch=epoch, **meta)
    print(f"Best epoch={best_epoch}, validation loss={best_loss:.6f}. Checkpoints and history in {out_dir}")
    return TrainResult(best_path, last_path, best_epoch, best_loss)
