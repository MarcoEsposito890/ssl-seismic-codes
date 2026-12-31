"""Metrics on the whole fold. A fold with a missing class gives NaN for AUROC and AUPRC."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

__all__ = [
    "MetricAccumulator", "classification_metrics", "ordinal_metrics", "expected_calibration_error",
    "best_threshold", "SCORE_KEYS",
]

# Task metric -> key reported as "score". *_opt use the threshold chosen on validation.
SCORE_KEYS = {"auroc": "auroc", "mcc": "mcc_opt", "macro_f1": "macro_f1", "f1": "f1_opt"}


def best_threshold(y: np.ndarray, p1: np.ndarray, metric: str = "mcc", n_candidates: int = 201) -> float:
    """Threshold on the class-1 probability that maximises MCC (or F1)."""
    y = np.asarray(y).astype(int)
    p1 = np.asarray(p1, dtype=float)
    candidates = np.unique(np.quantile(p1, np.linspace(0, 1, n_candidates)))
    best_t, best_v = 0.5, -np.inf
    for t in candidates:
        pred = (p1 >= t).astype(int)
        if metric == "mcc":
            v = matthews_corrcoef(y, pred) if len(np.unique(pred)) > 1 else 0.0
        else:
            v = f1_score(y, pred, zero_division=0)
        if v > best_v:
            best_t, best_v = float(t), float(v)
    return best_t


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 15) -> float:
    conf = prob.max(axis=1)
    correct = (prob.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def classification_metrics(y: np.ndarray, prob: np.ndarray, n_classes: int,
                           threshold: float | None = None, ordinal: bool = False) -> dict[str, float]:
    """`threshold` (binary only) adds MCC and F1 at that threshold; `ordinal` adds `ordinal_mae` and `qwk`."""
    if len(y) == 0:
        raise RuntimeError("no samples")
    labels = np.arange(n_classes)
    pred = prob.argmax(axis=1)
    out = {
        "n": float(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(np.concatenate([y, pred]))) > 1 else 0.0,
        "ece": expected_calibration_error(y, prob),
    }
    if ordinal and n_classes > 2:
        out.update(ordinal_metrics(y, pred, n_classes))
    if threshold is not None and n_classes == 2:
        pred_t = (prob[:, 1] >= threshold).astype(int)
        both = np.concatenate([y, pred_t])
        out["threshold"] = float(threshold)
        out["mcc_opt"] = float(matthews_corrcoef(y, pred_t)) if len(np.unique(both)) > 1 else 0.0
        out["f1_opt"] = float(f1_score(y, pred_t, zero_division=0))
    if len(np.unique(y)) < n_classes:
        out.update(auroc=float("nan"), auprc=float("nan"), degenerate_fold=1.0)
        return out
    if n_classes == 2:
        out["auroc"] = float(roc_auc_score(y, prob[:, 1]))
        out["auprc"] = float(average_precision_score(y, prob[:, 1]))
    else:
        out["auroc"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=labels))
        out["auprc"] = float(np.mean([average_precision_score(y == k, prob[:, k]) for k in labels]))
    out["degenerate_fold"] = 0.0
    return out


def ordinal_metrics(y: np.ndarray, pred: np.ndarray, n_classes: int) -> dict[str, float]:
    """Mean absolute error in classes and quadratic weighted kappa, for ordered classes."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    if len(y) == 0:
        raise RuntimeError("no samples")
    labels = np.arange(n_classes)
    both = np.concatenate([y, pred])
    qwk = float(cohen_kappa_score(y, pred, labels=labels, weights="quadratic")) if len(np.unique(both)) > 1 else 0.0
    return {"ordinal_mae": float(np.abs(pred - y).mean()), "qwk": qwk}


class MetricAccumulator:
    def __init__(self, n_classes: int = 2, threshold: float | None = None, ordinal: bool = False) -> None:
        self.n_classes = n_classes
        self.threshold = threshold
        self.ordinal = ordinal
        self._y: list[np.ndarray] = []
        self._p: list[np.ndarray] = []

    def update(self, y_true, prob) -> None:
        """`prob`: softmax outputs or votes, not logits."""
        y = np.asarray(y_true).reshape(-1)
        p = np.asarray(prob, dtype=float).reshape(len(y), -1)
        if p.shape[1] != self.n_classes:
            raise ValueError(f"expected {self.n_classes} probability columns, got {p.shape[1]}")
        self._y.append(y)
        self._p.append(p)

    @property
    def y_true(self) -> np.ndarray:
        return np.concatenate(self._y) if self._y else np.empty(0, dtype=int)

    @property
    def prob(self) -> np.ndarray:
        return np.concatenate(self._p) if self._p else np.empty((0, self.n_classes))

    def compute(self) -> dict[str, float]:
        return classification_metrics(self.y_true, self.prob, self.n_classes, self.threshold, self.ordinal)
