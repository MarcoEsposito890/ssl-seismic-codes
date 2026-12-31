"""Synthetic dataset with the interface of a SeisBench dataset, for tests and the smoke run.

Not a physical model: P and S are damped wavelets, S-P is proportional to distance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["SyntheticSeismicDataset"]


class SyntheticSeismicDataset:
    def __init__(
        self,
        n_events: int = 80,
        stations_per_event: int = 3,
        n_noise: int = 120,
        n_samples: int = 6000,
        sampling_rate: int = 100,
        seed: int = 0,
    ) -> None:
        self.n_samples = n_samples
        self.sampling_rate = sampling_rate
        self.seed = seed
        rng = np.random.default_rng(seed)
        rows = []
        for event in range(n_events):
            for station in range(stations_per_event):
                distance = float(rng.uniform(10.0, 150.0))
                p = float(rng.uniform(5.0, 15.0) * sampling_rate)
                s = p + distance / 8.0 * sampling_rate  # S-P ~ d / 8 km/s
                rows.append(
                    {
                        "trace_name": f"ev{event:04d}_st{station}",
                        "trace_category": "earthquake_local",
                        "source_id": f"ev{event:04d}",
                        "receiver_code": f"ST{rng.integers(0, 20):02d}",
                        "trace_p_arrival_sample": round(p),
                        "trace_s_arrival_sample": round(s),
                        "source_distance_km": distance,
                        "source_magnitude": float(rng.uniform(0.5, 4.0)),
                        "trace_snr_db": float(rng.uniform(5.0, 40.0)),
                        "path_back_azimuth_deg": float(rng.uniform(0.0, 360.0)),
                    }
                )
        for k in range(n_noise):
            rows.append(
                {
                    "trace_name": f"noise{k:04d}",
                    "trace_category": "noise",
                    "source_id": None,
                    "receiver_code": f"ST{rng.integers(0, 20):02d}",
                    "trace_p_arrival_sample": np.nan,
                    "trace_s_arrival_sample": np.nan,
                    "source_distance_km": np.nan,
                    "source_magnitude": np.nan,
                    "trace_snr_db": np.nan,
                    "path_back_azimuth_deg": np.nan,
                }
            )
        self.metadata = pd.DataFrame(rows)

    def __len__(self) -> int:
        return len(self.metadata)

    @staticmethod
    def _wavelet(n: int, period: float, decay: float) -> np.ndarray:
        t = np.arange(n, dtype=np.float32)
        return np.exp(-t / decay) * np.sin(2 * np.pi * t / period)

    def get_waveforms(self, idx: int) -> np.ndarray:
        row = self.metadata.iloc[int(idx)]
        rng = np.random.default_rng((self.seed, int(idx)))
        x = rng.normal(0.0, 1.0, size=(3, self.n_samples)).astype(np.float32)
        if row["trace_category"] != "noise":
            amp = 30.0 / np.sqrt(row["source_distance_km"])
            p, s = int(row["trace_p_arrival_sample"]), int(row["trace_s_arrival_sample"])
            wp = self._wavelet(300, 8.0, 60.0)
            ws = self._wavelet(600, 20.0, 150.0)
            # P along the back-azimuth, S transverse to it
            baz = np.deg2rad(float(row.get("path_back_azimuth_deg", 0.0) or 0.0))
            cos_b, sin_b = float(np.cos(baz)), float(np.sin(baz))
            gains_p = (1.0, 0.4 * np.sqrt(2) * cos_b, 0.4 * np.sqrt(2) * sin_b)
            gains_s = (0.5, -1.5 * np.sqrt(2) * sin_b, 1.5 * np.sqrt(2) * cos_b)
            for c in range(3):
                end_p = min(p + len(wp), self.n_samples)
                x[c, p:end_p] += amp * gains_p[c] * wp[: end_p - p]
                if s < self.n_samples:
                    end_s = min(s + len(ws), self.n_samples)
                    x[c, s:end_s] += amp * gains_s[c] * ws[: end_s - s]
        return x
