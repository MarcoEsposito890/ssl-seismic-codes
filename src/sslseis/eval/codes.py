"""Binary codes and kNN classification in Hamming space.

Binarizers, fitted on training embeddings only:
- `random_sign`: sign of Gaussian random projections (SimHash);
- `pca_sign`: sign of the first principal components;
- `itq`: PCA followed by a learned rotation (Gong & Lazebnik, 2011).
"""

from __future__ import annotations

import numpy as np

__all__ = ["Binarizer", "BINARIZERS", "hamming_knn_proba", "cosine_knn_proba", "code_bytes"]

BINARIZERS = ("random_sign", "pca_sign", "itq")


def code_bytes(n_bits: int) -> int:
    return (int(n_bits) + 7) // 8


class Binarizer:
    def __init__(self, n_bits: int, method: str = "pca_sign", seed: int = 0, itq_iterations: int = 50,
                 nested_max: int | None = None) -> None:
        if method not in BINARIZERS:
            raise ValueError(f"unknown binarizer: {method!r}. Available: {BINARIZERS}")
        self.n_bits = int(n_bits)
        # random_sign only: take the first n_bits columns of a matrix with nested_max columns
        self.nested_max = None if nested_max is None else int(nested_max)
        self.method = method
        self.seed = int(seed)
        self.itq_iterations = int(itq_iterations)
        self.mean_: np.ndarray | None = None
        self.projection_: np.ndarray | None = None

    def fit(self, h: np.ndarray) -> "Binarizer":
        h = np.asarray(h, dtype=np.float64)
        dim = h.shape[1]
        self.mean_ = h.mean(axis=0)
        centered = h - self.mean_
        if self.method in ("pca_sign", "itq"):
            if self.n_bits > min(dim, len(h)):
                raise ValueError(f"{self.method}: {self.n_bits} bits > maximum rank {min(dim, len(h))}")
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            self.projection_ = vt[: self.n_bits].T
            if self.method == "itq":
                self.projection_ = self.projection_ @ self._itq_rotation(centered @ self.projection_)
        else:
            rng = np.random.default_rng(self.seed)
            if self.nested_max is not None:
                if self.n_bits > self.nested_max:
                    raise ValueError(f"nested random_sign: {self.n_bits} bits > nested_max {self.nested_max}")
                self.projection_ = rng.standard_normal((dim, self.nested_max))[:, : self.n_bits]
            else:
                self.projection_ = rng.standard_normal((dim, self.n_bits))
        return self

    def _itq_rotation(self, v: np.ndarray) -> np.ndarray:
        """Alternates B = sign(V R) and the Procrustes solution R of min ||B - V R||."""
        rng = np.random.default_rng(self.seed)
        r, _ = np.linalg.qr(rng.standard_normal((self.n_bits, self.n_bits)))
        for _ in range(self.itq_iterations):
            b = np.where(v @ r >= 0, 1.0, -1.0)
            u, _, wt = np.linalg.svd(v.T @ b)
            r = u @ wt
        return r

    def transform(self, h: np.ndarray) -> np.ndarray:
        if self.projection_ is None:
            raise RuntimeError("call fit before transform")
        return (np.asarray(h, dtype=np.float64) - self.mean_) @ self.projection_ > 0


def _vote(neighbour_labels: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.stack([(neighbour_labels == c).sum(axis=1) for c in range(n_classes)], axis=1)
    return counts / neighbour_labels.shape[1]


def _knn(dist_fn, train, train_y, query, k, n_classes, chunk):
    k = min(int(k), len(train))
    out = np.empty((len(query), n_classes))
    for start in range(0, len(query), chunk):
        d = dist_fn(query[start : start + chunk], train)
        nn = np.argpartition(d, k - 1, axis=1)[:, :k]
        out[start : start + chunk] = _vote(train_y[nn], n_classes)
    return out


def hamming_knn_proba(train_codes, train_y, query_codes, k: int, n_classes: int, chunk: int = 1024):
    """Fraction of votes per class among the k nearest codes."""
    t = np.asarray(train_codes, dtype=np.float32)
    q = np.asarray(query_codes, dtype=np.float32)

    def dist(qc, tc):
        return qc @ (1.0 - tc).T + (1.0 - qc) @ tc.T

    return _knn(dist, t, np.asarray(train_y), q, k, n_classes, chunk)


def cosine_knn_proba(train_h, train_y, query_h, k: int, n_classes: int, chunk: int = 1024):
    """Same kNN on the float32 representation, cosine similarity."""

    def unit(a):
        a = np.asarray(a, dtype=np.float32)
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    return _knn(lambda q, t: -(q @ t.T), unit(train_h), np.asarray(train_y), unit(query_h), k, n_classes, chunk)
