"""Group-aware splits and shared label subsets.

The split is made once on the trace table, before the tasks: no event crosses train/val/test.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "build_group_aware_splits",
    "overlap_report",
    "sample_label_subset",
    "table_hash",
    "write_table",
]


def _require(df: pd.DataFrame, *columns: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"missing columns: {missing}. Found: {sorted(df.columns)}")


def build_group_aware_splits(
    df: pd.DataFrame,
    group_key: str = "group",
    fractions: dict[str, float] | None = None,
    seed: int = 42,
    label_column: str = "is_event",
) -> pd.DataFrame:
    """Assigns `split` by group, greedily."""
    fractions = fractions or {"train": 0.8, "val": 0.1, "test": 0.1}
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions.values())}")
    _require(df, group_key, label_column)
    if df[group_key].isna().any():
        raise ValueError(f"{group_key!r} has missing values: every trace needs a group")

    rng = np.random.default_rng(seed)
    stats = df.groupby(group_key)[label_column].agg(["size", "mean"]).reset_index()
    stats = stats.iloc[rng.permutation(len(stats))].sort_values("mean", kind="stable")

    targets = {name: frac * len(df) for name, frac in fractions.items()}
    filled = dict.fromkeys(fractions, 0.0)
    assignment: dict[object, str] = {}
    for group, size in zip(stats[group_key], stats["size"]):
        deficit = {n: (targets[n] - filled[n]) / max(targets[n], 1.0) for n in fractions}
        chosen = max(deficit, key=deficit.get)
        assignment[group] = chosen
        filled[chosen] += size

    out = df.copy()
    out["split"] = out[group_key].map(assignment)
    return out


def overlap_report(df: pd.DataFrame, keys: list[str]) -> dict[str, dict]:
    """For each key, how many values appear in more than one split."""
    _require(df, "split")
    report: dict[str, dict] = {}
    for key in keys:
        if key not in df.columns:
            report[key] = {"status": "missing column", "n_overlapping": None}
            continue
        per_value = df.groupby(key)["split"].nunique()
        offenders = per_value[per_value > 1]
        report[key] = {
            "status": "ok" if offenders.empty else "OVERLAP",
            "n_unique": int(per_value.size),
            "n_overlapping": int(offenders.size),
            "examples": [str(v) for v in offenders.index[:10]],
        }
    return report


def sample_label_subset(
    df: pd.DataFrame,
    fraction: float,
    seed: int = 42,
    group_key: str = "group",
    label_column: str = "label",
    split: str = "train",
) -> pd.Index:
    """Labelled indices, stratified by class, in whole groups. Smaller fractions are nested in larger ones."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    _require(df, "split", group_key, label_column)
    subset = df[df["split"] == split]
    if fraction == 1.0:
        return subset.index

    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for _, chunk in subset.groupby(label_column, sort=True):
        groups = np.array(sorted(chunk[group_key].unique(), key=str), dtype=object)
        rng.shuffle(groups)
        target = max(1, int(round(len(chunk) * fraction)))
        by_group = chunk.groupby(group_key).groups
        picked: list = []
        for group in groups:
            picked.extend(by_group[group])
            if len(picked) >= target:
                break
        keep.append(np.asarray(picked))
    return pd.Index(np.concatenate(keep))


def table_hash(df: pd.DataFrame, key: str = "item_id") -> str:
    key = key if key in df.columns else "trace_id"
    payload = df.sort_values(key).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def write_table(df: pd.DataFrame, path: str | Path) -> tuple[Path, str]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = table_hash(df)
    df.to_csv(path, index=False)
    path.with_suffix(path.suffix + ".sha256").write_text(digest, encoding="utf-8")
    return path, digest
