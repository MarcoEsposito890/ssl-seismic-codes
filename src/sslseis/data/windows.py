"""Windowing and preprocessing of a trace (C, L).

`joint_std` divides by one scale for the three components and keeps their amplitude ratios.
A window that cannot be placed is discarded and counted, never moved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "NORMALIZATIONS",
    "QualityReport",
    "detrend",
    "taper",
    "normalize",
    "extract_window",
    "check_quality",
    "preprocess_window",
]

NORMALIZATIONS = ("joint_std", "joint_peak", "per_channel_std")


@dataclass
class QualityReport:
    """Discarded windows, by reason."""

    n_requested: int = 0
    n_kept: int = 0
    n_bad_shape: int = 0
    n_unplaceable: int = 0
    n_nonfinite: int = 0
    n_flat_channel: int = 0  # counted but kept

    def as_dict(self) -> dict:
        return asdict(self)


def detrend(x: np.ndarray) -> np.ndarray:
    """Removes mean and linear trend per channel."""
    t = np.arange(x.shape[-1], dtype=np.float64)
    t = (t - t.mean()) / max(t.std(), 1e-12)
    y = x.astype(np.float64)
    y = y - y.mean(axis=-1, keepdims=True)
    slope = (y @ t) / len(t)
    return (y - slope[:, None] * t[None, :]).astype(np.float32)


def taper(x: np.ndarray, fraction: float = 0.05) -> np.ndarray:
    if fraction <= 0:
        return x.astype(np.float32)
    length = x.shape[-1]
    n = max(1, int(length * fraction))
    window = np.ones(length, dtype=np.float32)
    ramp = (0.5 * (1 - np.cos(np.pi * np.arange(n) / n))).astype(np.float32)
    window[:n] = ramp
    window[-n:] = ramp[::-1]
    return (x * window).astype(np.float32)


def normalize(x: np.ndarray, mode: str = "joint_std", eps: float = 1e-6) -> np.ndarray:
    if mode not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization: {mode!r}. Available: {NORMALIZATIONS}")
    centered = x.astype(np.float32) - x.mean(axis=-1, keepdims=True)
    if mode == "per_channel_std":
        scale = centered.std(axis=-1, keepdims=True)
    elif mode == "joint_std":
        scale = np.float32(centered.std())
    else:
        scale = np.float32(np.abs(centered).max())
    return (centered / (scale + eps)).astype(np.float32)


def extract_window(
    trace: np.ndarray,
    window_samples: int,
    anchor: float | None,
    offset_range_s: tuple[float, float] | None,
    sampling_rate: int,
    rng: np.random.Generator,
    min_start: float = 0,
    max_end: float | None = None,
) -> tuple[np.ndarray | None, int | None]:
    """(window, anchor position in the window), or (None, None) if no window fits.

    The window lies in [min_start, max_end), in samples. Without an anchor the start is uniform;
    with an anchor, the offset between window start and anchor is uniform in the feasible part
    of `offset_range_s`.
    """
    min_start = 0 if min_start is None or not np.isfinite(min_start) else int(np.ceil(min_start))
    end = trace.shape[-1] if max_end is None or not np.isfinite(max_end) else min(trace.shape[-1], int(max_end))
    max_start = end - window_samples
    if max_start < min_start:
        return None, None
    if anchor is None or not np.isfinite(anchor):
        start = int(rng.integers(min_start, max_start + 1))
        return trace[..., start : start + window_samples].astype(np.float32), None

    anchor = int(round(float(anchor)))
    lo = max(offset_range_s[0] * sampling_rate, anchor - max_start)
    hi = min(offset_range_s[1] * sampling_rate, anchor - min_start, window_samples - 1)
    if lo > hi:
        return None, None
    start = anchor - int(round(float(rng.uniform(lo, hi))))
    start = min(max(start, min_start), max_start)  # rounding only
    position = anchor - start
    return trace[..., start : start + window_samples].astype(np.float32), position


def check_quality(x: np.ndarray, report: QualityReport, flat_threshold: float = 1e-12) -> bool:
    if not np.isfinite(x).all():
        report.n_nonfinite += 1
        return False
    if (x.std(axis=-1) < flat_threshold).any():
        report.n_flat_channel += 1
    return True


def preprocess_window(
    x: np.ndarray,
    normalization: str = "joint_std",
    do_detrend: bool = True,
    taper_fraction: float = 0.05,
    eps: float = 1e-6,
) -> np.ndarray:
    if do_detrend:
        x = detrend(x)
    if taper_fraction:
        x = taper(x, taper_fraction)
    return normalize(x, normalization, eps)
