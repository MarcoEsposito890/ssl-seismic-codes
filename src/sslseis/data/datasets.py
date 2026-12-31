"""PyTorch datasets."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import Compose

__all__ = ["ContrastivePairDataset", "MaskedDataset", "SupervisedDataset", "encode_groups"]


def encode_groups(groups) -> np.ndarray:
    """Arbitrary group labels -> consecutive integers."""
    _, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return codes.astype(np.int64)


def _tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


class _Base(Dataset):
    def __init__(self, x: np.ndarray, groups=None) -> None:
        if x.ndim != 3:
            raise ValueError(f"expected shape (N, C, L), got {x.shape}")
        self.x = x
        if groups is None:
            self.groups = np.arange(len(x), dtype=np.int64)
        else:
            if len(groups) != len(x):
                raise ValueError("groups and x have different lengths")
            self.groups = encode_groups(groups)

    def __len__(self) -> int:
        return len(self.x)


class ContrastivePairDataset(_Base):
    """Two augmented views. Each view has its own RNG from (seed, epoch, index, view)."""

    def __init__(self, x, transform_a: Compose, transform_b: Compose | None = None, groups=None, seed: int = 0):
        super().__init__(x, groups)
        if transform_a is None:
            raise ValueError("transform_a is required")
        self.transform_a = transform_a
        self.transform_b = transform_b if transform_b is not None else transform_a
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, idx: int):
        base = self.x[idx]
        rng_a = np.random.default_rng((self.seed, self.epoch, idx, 0))
        rng_b = np.random.default_rng((self.seed, self.epoch, idx, 1))
        return (
            _tensor(self.transform_a(base, rng_a)),
            _tensor(self.transform_b(base, rng_b)),
            torch.tensor(self.groups[idx], dtype=torch.long),
        )


class MaskedDataset(_Base):
    """Single input; masking happens in the model."""

    def __getitem__(self, idx: int):
        return _tensor(self.x[idx]), torch.tensor(self.groups[idx], dtype=torch.long)


class SupervisedDataset(_Base):
    def __init__(self, x, y, groups=None) -> None:
        super().__init__(x, groups)
        y = np.asarray(y)
        if len(y) != len(x):
            raise ValueError(f"x and y have different lengths: {len(x)} vs {len(y)}")
        self.y = y.astype(np.int64)

    def __getitem__(self, idx: int):
        return (
            _tensor(self.x[idx]),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.groups[idx], dtype=torch.long),
        )
