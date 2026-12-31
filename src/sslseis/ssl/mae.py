# The comparison between SimCLR and MAE extends preliminary work by Samuel Pasquier:
# https://github.com/Samepsilon/SSL-SeismicData. No code is reused from that repository.
"""Masked reconstruction (MAE) on the shared encoder.

Losses: `waveform` (MSE on the masked patches) and `stft` (`multi_resolution_stft_loss`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import TemporalEncoder1D

__all__ = ["MaskedReconstructionModule", "multi_resolution_stft_loss", "LOSS_TYPES"]

LOSS_TYPES = ("waveform", "stft")


def multi_resolution_stft_loss(
    pred: torch.Tensor, target: torch.Tensor, fft_sizes: tuple[int, ...] = (64, 128, 256)
) -> torch.Tensor:
    """Mean L1 distance between linear STFT magnitudes at several resolutions.

    Simplified from Yamamoto et al. (2020, Parallel WaveGAN): no spectral convergence term, no log.
    """
    b, c, length = pred.shape
    pred_flat = pred.reshape(b * c, length)
    target_flat = target.reshape(b * c, length)
    total = pred.new_zeros(())
    for n_fft in fft_sizes:
        hop = max(n_fft // 4, 1)
        window = torch.hann_window(n_fft, device=pred.device, dtype=pred.dtype)
        kwargs = dict(n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True)
        sp = torch.stft(pred_flat, center=True, **kwargs).abs()
        st = torch.stft(target_flat, center=True, **kwargs).abs()
        total = total + F.l1_loss(sp, st)
    return total / len(fft_sizes)


class MaskedReconstructionModule(nn.Module):
    def __init__(
        self,
        encoder: TemporalEncoder1D,
        mask_ratio: float = 0.75,
        decoder_dim: int = 128,
        decoder_depth: int = 2,
        decoder_heads: int = 4,
        loss_type: str = "waveform",
        stft_fft_sizes: tuple[int, ...] = (64, 128, 256),
        norm_target: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in (0, 1)")
        if loss_type not in LOSS_TYPES:
            raise ValueError(f"unknown loss: {loss_type!r}")

        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.loss_type = loss_type
        self.stft_fft_sizes = tuple(stft_fft_sizes)
        self.norm_target = bool(norm_target)

        self.decoder_embed = nn.Linear(encoder.output_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos = nn.Parameter(torch.zeros(1, encoder.num_patches, decoder_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=decoder_heads,
            dim_feedforward=decoder_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=decoder_depth, enable_nested_tensor=False)
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.decoder_head = nn.Linear(decoder_dim, encoder.n_channels * encoder.patch_size)

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos, std=0.02)

    # -- masking ------------------------------------------------------------
    def sample_mask(self, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """(visible_idx, mask), mask = True on hidden patches."""
        t = self.encoder.num_patches
        n_keep = max(1, int(round(t * (1.0 - self.mask_ratio))))
        noise = torch.rand(batch, t, device=device)
        order = noise.argsort(dim=1)
        visible_idx = order[:, :n_keep]
        mask = torch.ones(batch, t, dtype=torch.bool, device=device)
        mask.scatter_(1, visible_idx, False)
        return visible_idx, mask

    def patchify_target(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, L) -> (B, T, C*P), the layout of the decoder output."""
        b, c, length = x.shape
        p = self.encoder.patch_size
        t = length // p
        return x.reshape(b, c, t, p).permute(0, 2, 1, 3).reshape(b, t, c * p)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        b, t, _ = patches.shape
        c, p = self.encoder.n_channels, self.encoder.patch_size
        return patches.reshape(b, t, c, p).permute(0, 2, 1, 3).reshape(b, c, t * p)

    # -- forward ------------------------------------------------------------
    def reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(predicted patches (B, T, C*P), mask)."""
        b = x.shape[0]
        visible_idx, mask = self.sample_mask(b, x.device)

        feats = self.encoder(x, visible_idx=visible_idx)  # (B, 1+T_keep, D)
        latent = self.decoder_embed(feats)
        cls_latent, latent = latent[:, :1], latent[:, 1:]

        t = self.encoder.num_patches
        full = self.mask_token.expand(b, t, -1).clone()
        idx = visible_idx.unsqueeze(-1).expand(-1, -1, latent.shape[-1])
        full = full.scatter(1, idx, latent) + self.decoder_pos

        # The CLS token goes through the decoder, otherwise its encoder output gets no gradient.
        decoded = self.decoder(torch.cat([cls_latent, full], dim=1))[:, 1:]
        return self.decoder_head(self.decoder_norm(decoded)), mask

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        pred_patches, mask = self.reconstruct(x)
        target_patches = self.patchify_target(x)
        if self.norm_target:
            mean = target_patches.mean(dim=-1, keepdim=True)
            var = target_patches.var(dim=-1, keepdim=True)
            target_patches = (target_patches - mean) / (var + 1e-6).sqrt()

        if self.loss_type == "waveform":
            per_patch = (pred_patches - target_patches).pow(2).mean(dim=-1)  # (B, T)
            loss = (per_patch * mask).sum() / mask.sum().clamp(min=1)
        else:
            pred_wave = self.unpatchify(pred_patches * mask.unsqueeze(-1))
            target_wave = self.unpatchify(target_patches * mask.unsqueeze(-1))
            loss = multi_resolution_stft_loss(pred_wave, target_wave, self.stft_fft_sizes)

        stats = {
            "loss": loss.item(),
            "masked_fraction": mask.float().mean().item(),
        }
        return loss, stats

    def step(self, batch, device):
        x = batch[0].to(device)
        loss, stats = self(x)
        return loss, stats, x.shape[0]
