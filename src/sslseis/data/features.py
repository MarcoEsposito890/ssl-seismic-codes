"""Representations without learning, with the interface of an encoder.

`HandcraftedEncoder`: log energy per band, component and time segment (3 x 6 x 5 = 90 values).
`RawWaveformEncoder`: the flattened window (3 x 1000 values).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

__all__ = ["HANDCRAFTED", "RAW", "feature_dim", "HandcraftedEncoder", "RawWaveformEncoder"]

HANDCRAFTED = "handcrafted"
RAW = "raw"


def feature_dim(n_channels: int, bands_hz, n_segments: int) -> int:
    return n_channels * (len(bands_hz) - 1) * n_segments


def _band_masks(seg_len: int, sampling_rate: int, bands_hz) -> list[np.ndarray]:
    freqs = np.fft.rfftfreq(seg_len, d=1.0 / sampling_rate)
    bands = np.asarray(bands_hz, dtype=float)
    masks = []
    for k, (lo, hi) in enumerate(zip(bands[:-1], bands[1:])):
        mask = (freqs >= lo) & (freqs < hi) if k < len(bands) - 2 else (freqs >= lo) & (freqs <= hi)
        masks.append(mask)
    return masks


class HandcraftedEncoder(nn.Module):
    """log10 of the mean energy per band. Mean and std are buffers, estimated by `fit` without labels."""

    def __init__(self, n_channels: int, n_samples: int, sampling_rate: int,
                 bands_hz=(1, 2, 4, 8, 16, 32, 50), n_segments: int = 5, standardize: bool = True,
                 eps: float = 1e-10) -> None:
        super().__init__()
        self.n_channels, self.n_samples = n_channels, n_samples
        self.sampling_rate, self.n_segments = sampling_rate, n_segments
        self.bands_hz = tuple(bands_hz)
        self.standardize = standardize
        self.eps = eps
        self.seg_len = n_samples // n_segments
        masks = _band_masks(self.seg_len, sampling_rate, bands_hz)
        self.register_buffer("band_masks", torch.tensor(np.stack(masks), dtype=torch.float32))
        self.register_buffer("window", torch.hann_window(self.seg_len, periodic=False, dtype=torch.float32))
        dim = feature_dim(n_channels, bands_hz, n_segments)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("fitted", torch.tensor(False))

    @property
    def output_dim(self) -> int:
        return int(self.mean.numel())

    def n_parameters(self) -> int:
        return 0

    def raw_features(self, x: torch.Tensor) -> torch.Tensor:
        # float64 is not available on MPS: compute on the CPU
        device = x.device
        calc = torch.device("cpu") if device.type == "mps" else device
        x = x.to(calc)
        b = x.shape[0]
        seg = x[..., : self.seg_len * self.n_segments].reshape(b, self.n_channels, self.n_segments, self.seg_len)
        window = self.window.to(calc).double()
        power = torch.fft.rfft(seg.double() * window, dim=-1).abs() ** 2                  # (B, C, S, F)
        masks = self.band_masks.to(calc).double()                                          # (K, F)
        band_mean = power @ masks.T / masks.sum(dim=1)                                     # (B, C, S, K)
        return torch.log10(band_mean + self.eps).reshape(b, -1).float().to(device)

    @torch.no_grad()
    def fit(self, x: np.ndarray, batch_size: int = 1024) -> "HandcraftedEncoder":
        if self.standardize:
            feats = torch.cat([self.raw_features(torch.as_tensor(np.asarray(x[i:i + batch_size]), dtype=torch.float32))
                               for i in range(0, len(x), batch_size)])
            self.mean.copy_(feats.mean(dim=0))
            self.std.copy_(feats.std(dim=0).clamp_min(1e-6))
        self.fitted.fill_(True)
        return self

    def represent(self, x: torch.Tensor) -> torch.Tensor:
        if self.standardize and not bool(self.fitted):
            raise RuntimeError("call HandcraftedEncoder.fit first")
        return (self.raw_features(x) - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.represent(x)


class RawWaveformEncoder(nn.Module):
    def __init__(self, n_channels: int, n_samples: int) -> None:
        super().__init__()
        self.n_channels, self.n_samples = int(n_channels), int(n_samples)
        self.register_buffer("fitted", torch.tensor(True))

    @property
    def output_dim(self) -> int:
        return self.n_channels * self.n_samples

    def n_parameters(self) -> int:
        return 0

    def represent(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1:] != (self.n_channels, self.n_samples):
            raise ValueError(f"window {tuple(x.shape[1:])}, expected {(self.n_channels, self.n_samples)}")
        return x.reshape(x.shape[0], -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.represent(x)
