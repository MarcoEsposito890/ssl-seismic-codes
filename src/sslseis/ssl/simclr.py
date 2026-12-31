# The SimCLR/MAE comparison builds on preliminary experiments by Samuel Pasquier on STEAD
# (https://github.com/Samepsilon/SSL-SeismicData), which in turn followed Liu et al. (2023).
"""Contrastive objective (NT-Xent) on the shared encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import ProjectionHead, TemporalEncoder1D

__all__ = ["NTXentLoss", "SimCLRModule"]


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature = temperature

    def forward(self, z_i, z_j, group_ids=None) -> torch.Tensor:
        if z_i.shape != z_j.shape:
            raise ValueError(f"views with different shapes: {z_i.shape} vs {z_j.shape}")
        batch = z_i.shape[0]
        n = 2 * batch
        z = F.normalize(torch.cat([z_i, z_j], dim=0), dim=1)
        sim = (z @ z.t()) / self.temperature

        self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
        positives = torch.roll(self_mask, shifts=batch, dims=1)
        invalid = self_mask.clone()
        if group_ids is not None:
            g = torch.cat([group_ids, group_ids])
            invalid |= (g.unsqueeze(0) == g.unsqueeze(1)) & ~positives

        target = (torch.arange(n, device=z.device) + batch) % n
        return F.cross_entropy(sim.masked_fill(invalid, float("-inf")), target)


class SimCLRModule(nn.Module):
    def __init__(
        self,
        encoder: TemporalEncoder1D,
        projection_dim: int = 128,
        temperature: float = 0.5,
        event_aware_negatives: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.projector = ProjectionHead(encoder.output_dim, out_dim=projection_dim)
        self.criterion = NTXentLoss(temperature)
        self.event_aware_negatives = event_aware_negatives

    def forward(self, x_i, x_j, group_ids=None):
        z_i = self.projector(self.encoder.represent(x_i))
        z_j = self.projector(self.encoder.represent(x_j))
        loss = self.criterion(z_i, z_j, group_ids)
        with torch.no_grad():
            pos = (F.normalize(z_i, dim=1) * F.normalize(z_j, dim=1)).sum(dim=1).mean().item()
        return loss, {"loss": loss.item(), "positive_similarity": pos}

    def step(self, batch, device):
        x_i, x_j, groups = (t.to(device) for t in batch)
        loss, stats = self(x_i, x_j, groups if self.event_aware_negatives else None)
        return loss, stats, x_i.shape[0]
