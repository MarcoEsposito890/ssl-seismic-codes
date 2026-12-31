"""Full traces of a STEAD subset, read with the interface of a SeisBench dataset.

    metadata.csv   original metadata rows
    traces.npy     waveforms, (N, C, L) float32
    export.json    source and selection parameters
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["TraceCache", "is_trace_cache"]

_REQUIRED = ("metadata.csv", "traces.npy")


def is_trace_cache(folder: str | Path | None) -> bool:
    if folder is None:
        return False
    folder = Path(folder).expanduser()
    return all((folder / name).exists() for name in _REQUIRED)


class TraceCache:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder).expanduser()
        if not is_trace_cache(self.folder):
            raise FileNotFoundError(f"{self.folder} does not contain {_REQUIRED}")
        self.metadata = pd.read_csv(self.folder / "metadata.csv", low_memory=False)
        self.traces = np.load(self.folder / "traces.npy", mmap_mode="r")
        if len(self.traces) != len(self.metadata):
            raise ValueError(f"{len(self.traces)} traces but {len(self.metadata)} metadata rows")
        info_path = self.folder / "export.json"
        self.info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    def __len__(self) -> int:
        return len(self.metadata)

    def get_waveforms(self, idx: int) -> np.ndarray:
        return np.asarray(self.traces[int(idx)])
