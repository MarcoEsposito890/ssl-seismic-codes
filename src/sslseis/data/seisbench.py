"""SeisBench metadata -> trace table with our column names.

`seisbench` is imported in `load_dataset` only: `pip install -e ".[stead]"`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "COLUMN_CANDIDATES",
    "REQUIRED_KEYS",
    "load_dataset",
    "inspect_schema",
    "resolve_columns",
    "build_trace_table",
    "assert_pretrain_split",
]

COLUMN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "trace_id": ("trace_name", "trace_id"),
    "category": ("trace_category", "source_type"),
    "source_id": ("source_id", "source_origin_id", "event_id"),
    "station_code": ("station_code", "receiver_code", "trace_station"),
    "network_code": ("network_code", "receiver_network", "trace_network"),
    "p_arrival_sample": ("trace_p_arrival_sample", "trace_P_arrival_sample"),
    "s_arrival_sample": ("trace_s_arrival_sample", "trace_S_arrival_sample"),
    "snr": ("trace_snr_db", "trace_snr"),
    "magnitude": ("source_magnitude",),
    "magnitude_type": ("source_magnitude_type",),
    "distance_km": ("source_distance_km",),
    "official_split": ("split",),
}

REQUIRED_KEYS = ("trace_id", "category")
_PASSTHROUGH = ("station_code", "network_code", "snr", "magnitude", "magnitude_type")
_NUMERIC = ("p_arrival_sample", "s_arrival_sample", "distance_km")


def _looks_like_seisbench(folder: Path) -> bool:
    present = [p.name for p in folder.iterdir()] if folder.is_dir() else []
    return any(n.startswith("metadata") for n in present) and any(n.startswith("waveforms") for n in present)


def load_dataset(
    name: str,
    cache_root: str | Path,
    path: str | Path | None = None,
    allow_download: bool = False,
    **kwargs: Any,
):
    """SeisBench dataset from a folder (`path`) or by name from `<cache_root>/datasets/<name>`.

    The original STEAD format (`merge.csv` + `merge.hdf5`) must be converted first.
    """
    import seisbench  # noqa: PLC0415
    import seisbench.data as sbd  # noqa: PLC0415

    if path is not None:
        folder = Path(path).expanduser()
        present = sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
        if not _looks_like_seisbench(folder):
            raise FileNotFoundError(
                f"{folder} is not a SeisBench dataset (metadata*.csv and waveforms*.hdf5 expected). "
                f"Content: {present[:20]}"
            )
        return sbd.WaveformDataset(folder, **kwargs)

    cache_root = Path(cache_root).expanduser()
    expected = cache_root / "datasets" / name.lower()
    if not allow_download and not _looks_like_seisbench(expected):
        raise FileNotFoundError(
            f"{name} not found in {expected} and download is off. "
            "Set paths.dataset_path or paths.allow_download."
        )
    seisbench.cache_root = cache_root
    try:
        cls = getattr(sbd, name)
    except AttributeError as exc:
        available = [a for a in dir(sbd) if a[:1].isupper()]
        raise AttributeError(f"dataset {name!r} not in seisbench.data. Available: {available}") from exc
    return cls(**kwargs)


def inspect_schema(metadata: pd.DataFrame) -> dict[str, Any]:
    resolved = {
        key: next((c for c in candidates if c in metadata.columns), None)
        for key, candidates in COLUMN_CANDIDATES.items()
    }
    return {
        "n_rows": int(len(metadata)),
        "columns": sorted(metadata.columns.tolist()),
        "resolved": resolved,
        "missing_required": [k for k in REQUIRED_KEYS if resolved[k] is None],
        "missing_optional": [k for k, v in resolved.items() if v is None and k not in REQUIRED_KEYS],
    }


def resolve_columns(metadata: pd.DataFrame) -> dict[str, str]:
    schema = inspect_schema(metadata)
    resolved = {k: v for k, v in schema["resolved"].items() if v is not None}
    missing = [k for k in REQUIRED_KEYS if k not in resolved]
    if missing:
        raise KeyError(
            f"required keys not resolved: {missing}. Columns: {schema['columns']}. "
            "Add a candidate to COLUMN_CANDIDATES."
        )
    return resolved


def build_trace_table(
    metadata: pd.DataFrame,
    resolved: dict[str, str],
    earthquake_categories: tuple[str, ...] = ("earthquake_local", "earthquake"),
) -> pd.DataFrame:
    """One row per trace. `row_index` is the argument of `get_waveforms`.

    `group` is the source event, or the trace itself for noise.
    """
    out = pd.DataFrame({"trace_id": metadata[resolved["trace_id"]].astype(str).to_numpy()})
    out["category"] = metadata[resolved["category"]].astype(str).to_numpy()
    out["is_event"] = out["category"].isin(earthquake_categories).astype(int)

    for key in _PASSTHROUGH:
        out[key] = metadata[resolved[key]].to_numpy() if key in resolved else np.nan
    for key in _NUMERIC:
        out[key] = (
            pd.to_numeric(metadata[resolved[key]], errors="coerce").to_numpy() if key in resolved else np.nan
        )

    source = metadata[resolved["source_id"]] if "source_id" in resolved else pd.Series([None] * len(out))
    source = source.astype("object").to_numpy()
    out["source_id"] = source
    is_event = out["is_event"].to_numpy() == 1
    out["group"] = [
        f"event:{src}" if ev and pd.notna(src) else f"trace:{tid}"
        for src, ev, tid in zip(source, is_event, out["trace_id"])
    ]
    out["official_split"] = (
        metadata[resolved["official_split"]].to_numpy() if "official_split" in resolved else None
    )
    out["row_index"] = np.arange(len(out))
    return out


def assert_pretrain_split(table: pd.DataFrame) -> None:
    """Pretraining sees the training split only."""
    if "split" not in table.columns:
        raise KeyError("the table has no 'split' column")
    found = sorted(set(table["split"].dropna().unique()))
    if found != ["train"]:
        raise AssertionError(
            f"the pretraining set contains the splits {found}, expected ['train']"
        )
