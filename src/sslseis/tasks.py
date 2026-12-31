"""Classification tasks on windows cut at the trigger.

| task             | classes                                 | anchor |
|------------------|-----------------------------------------|--------|
| event_noise_trig | noise, event                            | first arrival |
| trigger_class    | noise, P, S                             | P or S |
| distance_trig    | epicentral distance, training quintiles | P |
| magnitude_trig   | magnitude, training terciles            | P |

Noise windows have no anchor: they come from noise traces or from before the first arrival.
Other phases may fall inside the window.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["TaskItems", "TASKS", "build_items", "SEED_INDEX", "task_metric", "trigger_offset"]

ITEM_COLUMNS = (
    "item_id", "trace_id", "group", "split", "row_index", "label",
    "anchor", "offset_lo", "offset_hi", "min_start", "max_end",
    "station_code", "category", "snr", "magnitude", "distance_km",
)


@dataclass
class TaskItems:
    items: pd.DataFrame
    class_names: list[str]
    info: dict = field(default_factory=dict)


def task_metric(cfg, task: str) -> str:
    """Metric of the task, used for checkpoint selection and as `score`."""
    return cfg.tasks[task].get("metric") or cfg.project.primary_metric


def trigger_offset(task_cfg) -> tuple[float, float]:
    """Range [s] of the offset between window start and anchor."""
    at, jitter = float(task_cfg.trigger_s), float(task_cfg.jitter_s)
    if at - jitter < 0:
        raise ValueError(f"trigger_s - jitter_s < 0: {at} - {jitter}")
    return (at - jitter, at + jitter)


def _items(table, label, anchor, offset, suffix, min_start=0.0, max_end=np.inf) -> pd.DataFrame:
    out = table.copy()
    out["item_id"] = out["trace_id"] + suffix
    out["label"] = label
    out["anchor"] = anchor if anchor is not None else np.nan
    out["offset_lo"] = offset[0] if offset is not None else np.nan
    out["offset_hi"] = offset[1] if offset is not None else np.nan
    out["min_start"] = min_start
    out["max_end"] = max_end
    return out


def _cap(items: pd.DataFrame, max_per_class: int | None, rng: np.random.Generator) -> pd.DataFrame:
    if not max_per_class:
        return items.reset_index(drop=True)
    parts = []
    for _, chunk in items.groupby("label", sort=True):
        if len(chunk) > max_per_class:
            chunk = chunk.iloc[rng.choice(len(chunk), size=max_per_class, replace=False)]
        parts.append(chunk)
    return pd.concat(parts).sort_values("item_id").reset_index(drop=True)


def _finish(items: pd.DataFrame) -> pd.DataFrame:
    for column in ITEM_COLUMNS:
        if column not in items.columns:
            items[column] = np.nan
    return items[list(ITEM_COLUMNS)]


def _first_arrival(table: pd.DataFrame) -> np.ndarray:
    return np.fmin(table["p_arrival_sample"].to_numpy(float), table["s_arrival_sample"].to_numpy(float))


def event_noise(table, task_cfg, window_s, sampling_rate, rng) -> TaskItems:
    trig = trigger_offset(task_cfg)
    events = table[(table["is_event"] == 1)].copy()
    events["first"] = _first_arrival(events)
    events = events[np.isfinite(events["first"])]
    parts = [
        _items(table[table["is_event"] == 0], 0, None, None, "#noise"),
        _items(events, 1, events["first"], trig, "#onset"),
    ]
    if task_cfg.noise_before_events:
        early = events[events["first"] > window_s * sampling_rate]
        parts.append(_items(early, 0, None, None, "#pre", max_end=early["first"]))
    items = pd.concat(parts)
    return TaskItems(_finish(_cap(items, task_cfg.max_per_class, rng)), ["noise", "event"])


def distance(table, task_cfg, window_s, sampling_rate, rng) -> TaskItems:
    ok = (table["is_event"] == 1) & np.isfinite(table["p_arrival_sample"]) & np.isfinite(table["distance_km"])
    events = table[ok]
    train_d = events.loc[events["split"] == "train", "distance_km"].to_numpy()
    if len(train_d) < task_cfg.n_bins:
        raise ValueError(f"too few training events with a distance: {len(train_d)}")
    # class edges from the training split only
    edges = np.quantile(train_d, np.linspace(0, 1, task_cfg.n_bins + 1)[1:-1])
    labels = np.searchsorted(edges, events["distance_km"].to_numpy(), side="right")
    offset = trigger_offset(task_cfg)
    items = _items(events, labels, events["p_arrival_sample"], offset, "#P")
    bounds = [0.0, *edges.tolist()]
    names = [f"{lo:.0f}-{hi:.0f}km" for lo, hi in zip(bounds[:-1], bounds[1:])] + [f">{bounds[-1]:.0f}km"]
    return TaskItems(_finish(_cap(items, task_cfg.max_per_class, rng)), names,
                     {"bin_edges_km": edges.tolist(), "ordered": True, "trigger_offset_s": list(offset)})


def trigger(table, task_cfg, window_s, sampling_rate, rng) -> TaskItems:
    """What fired the trigger: noise, P or S. Events with |S-P| < `min_sp_s` are excluded."""
    offset = trigger_offset(task_cfg)
    events = table[table["is_event"] == 1].copy()
    p = events["p_arrival_sample"].to_numpy(float)
    s = events["s_arrival_sample"].to_numpy(float)
    min_sp = float(task_cfg.get("min_sp_s") or 0.0)
    close = np.zeros(len(events), dtype=bool)
    both = np.isfinite(p) & np.isfinite(s)
    close[both] = np.abs(s[both] - p[both]) < min_sp * sampling_rate
    ok_p, ok_s = np.isfinite(p) & ~close, np.isfinite(s) & ~close
    parts = [_items(table[table["is_event"] == 0], 0, None, None, "#noise"),
             _items(events[ok_p], 1, events.loc[ok_p, "p_arrival_sample"], offset, "#P"),
             _items(events[ok_s], 2, events.loc[ok_s, "s_arrival_sample"], offset, "#S")]
    if task_cfg.get("noise_before_events", True):
        events["first"] = _first_arrival(events)
        early = events[np.isfinite(events["first"]) & (events["first"] > window_s * sampling_rate)]
        parts.append(_items(early, 0, None, None, "#pre", max_end=early["first"]))
    items = pd.concat(parts)
    return TaskItems(_finish(_cap(items, task_cfg.max_per_class, rng)), ["noise", "P", "S"],
                     {"trigger_offset_s": list(offset), "min_sp_s": min_sp})


def magnitude(table, task_cfg, window_s, sampling_rate, rng) -> TaskItems:
    """Quantile classes of the magnitude, for one magnitude scale if `magnitude_type` is set."""
    mag = pd.to_numeric(table["magnitude"], errors="coerce").to_numpy(float)
    ok = (table["is_event"] == 1).to_numpy() & np.isfinite(table["p_arrival_sample"].to_numpy(float)) & np.isfinite(mag)
    kind = task_cfg.get("magnitude_type")
    if kind:
        if "magnitude_type" not in table.columns:
            raise KeyError("magnitude_type is not in the trace table")
        ok &= table["magnitude_type"].astype(str).str.lower().to_numpy() == str(kind).lower()
    events = table[ok]
    m = mag[ok]
    train_m = m[(events["split"] == "train").to_numpy()]
    if len(train_m) < task_cfg.n_bins:
        raise ValueError(f"too few training events with a magnitude: {len(train_m)}")
    edges = np.quantile(train_m, np.linspace(0, 1, task_cfg.n_bins + 1)[1:-1])
    labels = np.searchsorted(edges, m, side="right")
    offset = trigger_offset(task_cfg)
    items = _items(events, labels, events["p_arrival_sample"], offset, "#P")
    bounds = [*edges.tolist()]
    names = [f"M<{bounds[0]:.2f}", *(f"{lo:.2f}-{hi:.2f}" for lo, hi in zip(bounds[:-1], bounds[1:])),
             f"M>={bounds[-1]:.2f}"]
    return TaskItems(_finish(_cap(items, task_cfg.max_per_class, rng)), names,
                     {"bin_edges": edges.tolist(), "ordered": True, "magnitude_type": kind,
                      "trigger_offset_s": list(offset)})


TASKS = {"event_noise": event_noise, "distance": distance, "trigger": trigger, "magnitude": magnitude}

# Window sampling seeds derive from these values. Changing them changes the windows of the paper.
SEED_INDEX = {"event_noise_trig": 3, "distance_trig": 5, "trigger_class": 6, "magnitude_trig": 7}


def build_items(name: str, table: pd.DataFrame, cfg, rng: np.random.Generator) -> TaskItems:
    if name not in cfg.tasks:
        raise KeyError(f"unknown task: {name!r}. Available: {sorted(cfg.tasks.keys())}")
    if "split" not in table.columns:
        raise KeyError("split the trace table before building the tasks")
    return TASKS[cfg.tasks[name].base](table, cfg.tasks[name], cfg.data.window_seconds, cfg.data.sampling_rate, rng)
