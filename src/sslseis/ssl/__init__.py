# The comparison between SimCLR and MAE extends preliminary work by Samuel Pasquier:
# https://github.com/Samepsilon/SSL-SeismicData. No code is reused from that repository.
"""Self-supervised objectives."""

from __future__ import annotations

from ..data.augment import build_augmentation
from ..data.datasets import ContrastivePairDataset, MaskedDataset
from .mae import MaskedReconstructionModule
from .simclr import NTXentLoss, SimCLRModule

__all__ = [
    "METHODS", "VARIANTS", "base_method", "variant_config", "build_pretraining",
    "MaskedReconstructionModule", "SimCLRModule", "NTXentLoss",
]

METHODS = ("simclr", "mae")

# name -> config overrides
VARIANTS: dict[str, dict] = {
    "simclr": {},
    "simclr-freqmask": {"pretrain.simclr.augmentations.frequency_mask.enabled": True},
    "mae": {},
    "mae-stft": {"pretrain.mae.loss": "stft"},
}


def base_method(name: str) -> str:
    base = name.split("-")[0]
    if name not in VARIANTS or base not in METHODS:
        raise ValueError(f"unknown method: {name!r}. Available: {sorted(VARIANTS)}")
    return base


def variant_config(cfg, name: str):
    """Copy of the config with the overrides of the variant."""
    from ..config import apply_overrides

    base_method(name)
    out = cfg.copy()
    out["meta"] = cfg.meta.to_dict() if "meta" in cfg else {"config_files": [], "overrides": {}}
    return apply_overrides(out, VARIANTS[name])


def build_pretraining(method: str, cfg, encoder, x, groups, seed: int):
    """(module, dataset) for a method."""
    p = cfg.pretrain
    method = base_method(method)
    if method == "simclr":
        aug = p.simclr.augmentations
        module = SimCLRModule(
            encoder,
            projection_dim=p.simclr.projection_dim,
            temperature=p.simclr.temperature,
            event_aware_negatives=p.simclr.event_aware_negatives,
        )
        dataset = ContrastivePairDataset(
            x,
            build_augmentation(aug, cfg.data.sampling_rate),
            build_augmentation(aug, cfg.data.sampling_rate),
            groups,
            seed=seed,
        )
    elif method == "mae":
        module = MaskedReconstructionModule(
            encoder,
            mask_ratio=p.mae.mask_ratio,
            decoder_dim=p.mae.decoder_dim,
            decoder_depth=p.mae.decoder_depth,
            loss_type=p.mae.loss,
            stft_fft_sizes=tuple(p.mae.stft_fft_sizes),
            norm_target=p.mae.norm_target,
        )
        dataset = MaskedDataset(x, groups)
    else:
        raise ValueError(f"unknown method: {method!r}. Available: {METHODS}")
    return module, dataset
