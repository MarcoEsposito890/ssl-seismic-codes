"""Pretraining loop and downstream head. Checkpoints are selected on validation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .eval.metrics import MetricAccumulator

__all__ = ["EarlyStopping", "pretrain", "fit_head", "predict", "embed", "cpu_state"]


def cpu_state(module: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


class EarlyStopping:
    """Counts the epochs without improvement."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            return True
        self.counter += 1
        self.should_stop = self.counter >= self.patience
        return False


def _cosine_warmup(optimizer, warmup_epochs: int, total_epochs: int):
    def factor(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def pretrain(
    module: torch.nn.Module,
    loader: DataLoader,
    cfg,
    device: torch.device,
    on_epoch: Callable[[dict], None] | None = None,
) -> dict:
    """`module.step(batch, device)` returns (loss, stats, n_samples)."""
    p = cfg.pretrain
    module.to(device).train()
    optimizer = torch.optim.AdamW(module.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    scheduler = _cosine_warmup(optimizer, p.warmup_epochs, p.epochs)
    stopper = EarlyStopping(patience=p.early_stopping_patience)
    max_steps = p.max_optimizer_steps
    steps = 0

    for epoch in range(p.epochs):
        if hasattr(loader.dataset, "set_epoch"):
            loader.dataset.set_epoch(epoch)
        losses: list[float] = []
        extra: dict[str, list[float]] = {}
        for batch in loader:
            loss, stats, _ = module.step(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=1.0)
            optimizer.step()
            steps += 1
            losses.append(float(loss.item()))
            for key, value in stats.items():
                extra.setdefault(key, []).append(float(value))
            if max_steps is not None and steps >= max_steps:
                break
        scheduler.step()

        record = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else float("nan"),
            "lr": optimizer.param_groups[0]["lr"],
            "optimizer_steps": steps,
            **{f"mean_{k}": float(np.mean(v)) for k, v in extra.items() if k != "loss"},
        }
        record["improved"] = stopper.step(record["loss"])
        if on_epoch is not None:
            on_epoch(record)
        budget_hit = max_steps is not None and steps >= max_steps
        if (p.early_stopping and stopper.should_stop) or budget_hit:
            break

    return {"best_loss": stopper.best, "epochs_run": epoch + 1,
            "early_stopped": bool(stopper.should_stop and p.early_stopping)}


@torch.no_grad()
def predict(encoder, head, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(y, probabilities, groups) over a loader."""
    encoder.eval()
    head.eval()
    ys, ps, gs = [], [], []
    for x, y, g in loader:
        logits = head(encoder.represent(x.to(device)))
        ys.append(y.numpy())
        ps.append(torch.softmax(logits, dim=1).cpu().numpy())
        gs.append(g.numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(gs)


@torch.no_grad()
def embed(encoder, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(embeddings, y, groups) with the frozen encoder."""
    encoder.eval()
    hs, ys, gs = [], [], []
    for x, y, g in loader:
        hs.append(encoder.represent(x.to(device)).cpu().numpy())
        ys.append(y.numpy())
        gs.append(g.numpy())
    return np.concatenate(hs), np.concatenate(ys), np.concatenate(gs)


def fit_head(
    encoder,
    head,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg,
    device: torch.device,
    freeze_encoder: bool,
    n_classes: int,
    on_improve: Callable[[dict], None],
    on_epoch: Callable[[dict], None] | None = None,
    metric: str | None = None,
) -> dict:
    """Linear probe (frozen encoder, dropout off) or fine-tuning.

    `on_improve(state)` is called when the validation metric improves.
    """
    d = cfg.downstream
    primary = metric or cfg.project.primary_metric
    encoder.to(device)
    head.to(device)
    for param in encoder.parameters():
        param.requires_grad = not freeze_encoder
    params = list(head.parameters()) + ([] if freeze_encoder else list(encoder.parameters()))
    optimizer = torch.optim.AdamW(params, lr=d.lr, weight_decay=d.weight_decay)
    best = -float("inf")

    for epoch in range(d.epochs):
        head.train()
        encoder.train(not freeze_encoder)
        losses: list[float] = []
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.set_grad_enabled(not freeze_encoder):
                h = encoder.represent(x)
            loss = F.cross_entropy(head(h), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        y_val, p_val, _ = predict(encoder, head, val_loader, device)
        acc = MetricAccumulator(n_classes)
        acc.update(y_val, p_val)
        val = acc.compute()
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items()}}
        if np.isfinite(val[primary]) and val[primary] > best:
            best = val[primary]
            on_improve({
                "encoder": cpu_state(encoder),
                "head": cpu_state(head),
                "epoch": epoch,
                "selection_metric": primary,
                "selection_value": best,
            })
            record["checkpointed"] = True
        if on_epoch is not None:
            on_epoch(record)

    return {"best_val": best, "selection_metric": primary, f"best_val_{primary}": best}
