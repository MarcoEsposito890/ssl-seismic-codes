"""Shared encoder and heads. The projection head and the MAE decoder are not transferred."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["TemporalEncoder1D", "build_encoder", "ProjectionHead", "LinearProbe", "MLPHead", "build_head"]


class TemporalEncoder1D(nn.Module):
    """Temporal patches and a Transformer: (B, C, L) -> (B, 1 + T, D), CLS at index 0.

    `visible_idx` (B, T_keep) selects the patches seen by the encoder (MAE).
    """

    def __init__(
        self,
        n_channels: int = 3,
        n_samples: int = 2000,
        patch_size: int = 100,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        pool: str = "cls",
    ) -> None:
        super().__init__()
        if n_samples % patch_size:
            raise ValueError(f"n_samples ({n_samples}) is not divisible by patch_size ({patch_size})")
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim ({embed_dim}) is not divisible by num_heads ({num_heads})")
        if pool not in {"cls", "mean"}:
            raise ValueError(f"unknown pool: {pool!r}")

        self.n_channels = n_channels
        self.n_samples = n_samples
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = n_samples // patch_size
        self.pool = pool

        self.patch_embed = nn.Conv1d(n_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.n_samples:
            raise ValueError(f"expected {self.n_samples} samples, got {x.shape[-1]}")
        return self.patch_embed(x).transpose(1, 2) + self.pos_embed

    def forward(self, x: torch.Tensor, visible_idx: torch.Tensor | None = None) -> torch.Tensor:
        tokens = self.patchify(x)
        if visible_idx is not None:
            idx = visible_idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
            tokens = torch.gather(tokens, dim=1, index=idx)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        return self.norm(self.blocks(torch.cat([cls, tokens], dim=1)))

    def represent(self, x: torch.Tensor) -> torch.Tensor:
        """(B, D), no masking. This is the evaluated representation."""
        feats = self.forward(x)
        return feats[:, 0] if self.pool == "cls" else feats[:, 1:].mean(dim=1)

    @property
    def output_dim(self) -> int:
        return self.embed_dim

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_encoder(cfg, n_channels: int, n_samples: int) -> TemporalEncoder1D:
    e = cfg.encoder
    return TemporalEncoder1D(
        n_channels=n_channels,
        n_samples=n_samples,
        patch_size=e.patch_size,
        embed_dim=e.embed_dim,
        depth=e.depth,
        num_heads=e.num_heads,
        mlp_ratio=e.mlp_ratio,
        dropout=e.dropout,
        pool=e.pool,
    )


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int | None = None, out_dim: int = 128) -> None:
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(h)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: list[int], num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.BatchNorm1d(width), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def build_head(cfg, in_dim: int, num_classes: int, protocol: str) -> nn.Module:
    if protocol == "linear_probe":
        return LinearProbe(in_dim, num_classes)
    if protocol == "finetune":
        return MLPHead(in_dim, list(cfg.downstream.head_hidden), num_classes)
    raise ValueError(f"unknown protocol: {protocol!r}")
