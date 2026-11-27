"""mmvae: a multimodal sequence VAE for any set of aligned time-series modalities.

The package knows nothing about where the data come from. A caller provides
- :class:`ModalitySpec` per modality (name, features per step, kind, sizes, loss weights),
- a :class:`SequenceData` (one [N, dim] array per modality on a common time grid, segment ids and splits),
and uses :func:`train`, :func:`evaluate`, :func:`predict` and :func:`encode_latents`.

Minimal example::

    from mmvae import ModalitySpec, ModelConfig, LossConfig, TrainConfig, SequenceData, train, load_checkpoint
    specs = (ModalitySpec("audio", dim=64, kind="spectrum"), ModalitySpec("temperature", dim=2))
    config = ModelConfig(specs, reconstruct_steps=30)
    result = train(config, LossConfig(), TrainConfig(context_len=30, horizon=10), data, out_dir)
    model, meta = load_checkpoint(result.best_path)
    z_mu, z_logvar = model.posterior({"audio": audio_window})     # any subset of the modalities
"""

from .checkpoint import load_checkpoint, save_checkpoint
from .evaluation import Evaluation, evaluate, predict, vae_method
from .latent import LatentSet, cross_modal_agreement, encode_latents, expert_precision_shares, kl_per_dim, save_latents
from .loss import LossConfig, ReconstructionLoss
from .modality import MODALITY_KINDS, ModalitySpec, register_kind
from .model import ModelConfig, MultimodalVAE, VAEOutput, kl_divergence, modality_subsets, product_of_experts
from .training import TrainConfig, TrainResult, resolve_device, train
from .windows import SequenceData, WindowLoader, build_origins, evenly_spaced, to_tensors

__all__ = [
    "MODALITY_KINDS", "Evaluation", "LatentSet", "LossConfig", "ModalitySpec", "ModelConfig", "MultimodalVAE",
    "ReconstructionLoss", "SequenceData", "TrainConfig", "TrainResult", "VAEOutput", "WindowLoader", "build_origins",
    "cross_modal_agreement", "encode_latents", "evaluate", "evenly_spaced", "expert_precision_shares", "kl_divergence",
    "kl_per_dim", "load_checkpoint", "modality_subsets", "predict", "product_of_experts", "register_kind",
    "resolve_device", "save_checkpoint", "save_latents", "to_tensors", "train", "vae_method",
]
