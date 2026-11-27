"""This project's modalities as :class:`mmvae.ModalitySpec` objects, and the model/loss/training configurations built
from the command line.

To add a modality, prepare it in :mod:`beehive.data_prep` (array + scalers + ``modality_metadata`` entry) and,
if it needs non-default settings, add a builder to ``SPEC_BUILDERS`` (see README "Adding a modality").
Modalities without a builder get the defaults of their kind.
"""

from __future__ import annotations

import argparse
from typing import Callable

from mmvae import LossConfig, ModalitySpec, ModelConfig, TrainConfig

from .dataset import ModalityInfo


def spectrum_spec(args: argparse.Namespace, info: ModalityInfo) -> ModalitySpec:
    return ModalitySpec(
        name=info.name,
        dim=info.dim,
        kind="spectrum",
        hidden_dim=args.spectra_hidden_dim,
        layers=args.spectra_layers,
        min_var=args.spectra_min_var,
        options={
            "conv_channels": list(args.spectra_conv_channels),
            "conv_kernel": args.spectra_conv_kernel,
            "pooled_bins": args.spectra_pooled_bins,
            "bottleneck_dim": args.spectra_bottleneck_dim,
            "time_pool": args.spectra_time_pool,
        },
        anchor_frames=args.spectra_anchor_frames,
        loss_weight=args.spectra_loss_weight,
        diff_weight=args.spectra_diff_weight,
        huber_delta=args.spectra_huber_delta,
    )


def temperature_spec(args: argparse.Namespace, info: ModalityInfo) -> ModalitySpec:
    """Columns T and/or dT (as selected). Column weights apply as given: loss = w_T * loss(T) + w_dT * loss(dT)."""
    by_key = {"T": args.temperature_absolute_weight, "dT": args.temperature_delta_weight}
    weights = tuple(by_key.get(column.split()[0], 1.0) for column in info.columns)
    return ModalitySpec(
        name=info.name,
        dim=info.dim,
        kind="sequence",
        hidden_dim=args.temperature_hidden_dim,
        layers=args.temperature_layers,
        min_var=args.temperature_min_var,
        anchor_frames=1,
        loss_weight=sum(weights),
        column_weights=weights if len(weights) > 1 else None,
        diff_weight=args.temperature_diff_weight,
        huber_delta=args.temperature_huber_delta,
    )


SPEC_BUILDERS: dict[str, Callable[[argparse.Namespace, ModalityInfo], ModalitySpec]] = {
    "spectra": spectrum_spec,
    "internal": temperature_spec,
    "external": temperature_spec,
}


def modality_specs(args: argparse.Namespace, infos: dict[str, ModalityInfo]) -> tuple[ModalitySpec, ...]:
    """Specs of the model's modalities; ``infos`` describe what the model sees (see BeehiveDataset.view)."""
    specs = []
    for name, info in infos.items():
        builder = SPEC_BUILDERS.get(name)
        if builder is None:
            print(f"Modality '{name}' has no entry in beehive.modalities.SPEC_BUILDERS; using the defaults of kind '{info.kind}'.")
            specs.append(ModalitySpec(name=name, dim=info.dim, kind=info.kind))
        else:
            specs.append(builder(args, info))
    return tuple(specs)


def build_configs(args: argparse.Namespace, infos: dict[str, ModalityInfo]) -> tuple[ModelConfig, LossConfig, TrainConfig]:
    model_config = ModelConfig(
        modalities=modality_specs(args, infos),
        z_dim=args.z_dim,
        fusion=args.fusion,
        expert_dropout=args.expert_dropout,
        trunk_hidden_dim=args.trunk_hidden_dim,
        trunk_layers=args.trunk_layers,
        trunk_dropout=args.trunk_dropout,
        head_hidden_dim=args.head_hidden_dim,
        head_layers=args.head_layers,
        head_dropout=args.head_dropout,
        step_features=args.step_features,
        reconstruct_steps=args.reconstruct_steps,
        residual=args.residual,
    )
    loss_config = LossConfig(
        kind=args.recon_loss,
        reconstruction_step_weight=args.reconstruction_step_weight,
        beta=args.beta,
        free_bits=args.kl_free_bits,
        kl_scope=args.kl_scope,
    )
    unknown = set(args.modality_dropout) - set(args.modalities)
    if unknown:
        raise ValueError(f"--modality-dropout names {sorted(unknown)} are not among --modalities {args.modalities}")
    train_config = TrainConfig(
        context_len=args.context_len,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        epoch_fraction=args.epoch_fraction,
        kl_warmup_epochs=args.kl_warmup_epochs,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_plateau_factor=args.lr_plateau_factor,
        early_stopping_patience=args.early_stopping_patience,
        modality_dropout=args.modality_dropout,
        val_windows=args.val_windows,
        train_eval_windows=args.train_eval_windows,
        seed=args.seed,
        device=args.device,
    )
    return model_config, loss_config, train_config
