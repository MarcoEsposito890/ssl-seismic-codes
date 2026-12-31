"""Stages of the experiment.

    prepare   subset, split by event, windows of each task
    pretrain  SimCLR or MAE on the training windows, labels ignored
    probe     head on a task (linear probe or fine-tuning), selected on validation
    evaluate  test set, once per run
    codes     frozen embeddings -> bits -> kNN in Hamming space
    report    probe.csv and codes.csv

`pretrain`, `probe` and `codes` reuse a completed run with the same parameters, the same
`config.stage_hash` and the same data.

    <data_dir>/<dataset>/<task>.npy | <task>.csv | <task>.json | traces.csv
    <runs_dir>/pretrain | probe/<task> | codes/<task>
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from . import tasks as task_registry
from .config import REPO_ROOT, config_hash, dump_config, load_config, stage_hash
from .data.cache import TraceCache, is_trace_cache
from .data.datasets import SupervisedDataset
from .data.features import HANDCRAFTED, RAW, HandcraftedEncoder, RawWaveformEncoder
from .data.seisbench import assert_pretrain_split, build_trace_table, load_dataset, resolve_columns
from .data.splits import build_group_aware_splits, overlap_report, sample_label_subset, write_table
from .data.windows import QualityReport, check_quality, extract_window, preprocess_window
from .eval.codes import Binarizer, code_bytes, cosine_knn_proba, hamming_knn_proba
from .eval.metrics import SCORE_KEYS, MetricAccumulator, best_threshold, classification_metrics
from .models import build_encoder, build_head
from .runs import RunDirectory, read_json, set_seed, worker_init_fn
from .ssl import base_method, build_pretraining, variant_config
from .tasks import task_metric
from .train import cpu_state, embed, fit_head, predict
from .train import pretrain as pretrain_loop

__all__ = [
    "TaskData", "open_dataset", "prepare", "materialize", "load_task", "pretrain", "probe", "evaluate", "codes",
    "find_runs", "report", "accumulate_codes", "run_grid", "smoke_config",
]

SCRATCH = "scratch"


def _device() -> torch.device:
    """cuda, then mps, then cpu, unless `SSLSEIS_DEVICE` is set."""
    forced = os.environ.get("SSLSEIS_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def task_names(cfg) -> list[str]:
    names = list(cfg.experiment.tasks)
    unknown = [t for t in names if t not in cfg.tasks]
    if unknown:
        raise KeyError(f"experiment.tasks has tasks that are not in tasks: {unknown}")
    return names


def _dataset_dir(cfg) -> Path:
    return Path(cfg.paths.data_dir).expanduser() / cfg.data.dataset


def _progress(run, every: int, total_epochs: int, keys: tuple[str, ...]):
    """Epoch callback: logs to metrics.jsonl and prints every `every` epochs."""
    started = time.time()

    def callback(record: dict) -> None:
        run.log(record)
        epoch = record["epoch"]
        if not every or (epoch % every and epoch != total_epochs - 1):
            return
        elapsed = time.time() - started
        eta = elapsed / (epoch + 1) * (total_epochs - epoch - 1)
        shown = "  ".join(f"{k}={record[k]:.4f}" for k in keys if k in record and record[k] == record[k])
        print(f"  epoch {epoch + 1:>3}/{total_epochs}  {shown}  "
              f"[{elapsed / 60:.1f} min, ~{eta / 60:.0f} min left]", flush=True)

    return callback


def _loader(dataset, batch_size: int, shuffle: bool, workers: int, drop_last: bool = False) -> DataLoader:
    # on macOS, workers re-created at every epoch exhaust the open files (OSError 24)
    if sys.platform == "darwin":
        workers = 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=workers,
        worker_init_fn=worker_init_fn,
    )


def _stage_of(kind: str) -> tuple[str, str | None]:
    stage, _, task = kind.partition("/")
    return stage, (task or None)


def _task_items_hash(cfg, task: str) -> str | None:
    path = _dataset_dir(cfg) / f"{task}.json"
    return read_json(path).get("items_hash") if path.exists() else None


def _equivalent(cfg, kind: str, run_dir: Path, meta: dict) -> bool:
    stage, task = _stage_of(kind)
    saved_path = run_dir / "config_resolved.yaml"
    if not saved_path.exists():
        return False
    saved = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
    if stage == "pretrain":
        task = cfg.pretrain.task
    handcrafted = meta.get("encoder_ref") == HANDCRAFTED
    if stage_hash(saved, stage, task, handcrafted) != stage_hash(cfg, stage, task, handcrafted):
        return False
    current = _task_items_hash(cfg, task)
    if current is not None and (meta.get("data") or {}).get("items_hash") != current:
        return False
    source = meta.get("pretrain_run")
    if stage in ("probe", "codes") and isinstance(source, str) and not _pretrain_still_valid(cfg, Path(source)):
        return False
    if stage == "pretrain":
        summary_path = run_dir / "summary.json"
        summary = read_json(summary_path) if summary_path.exists() else {}
        saved_es = saved["pretrain"].get("early_stopping", True)
        if cfg.pretrain.early_stopping:
            same_patience = saved["pretrain"]["early_stopping_patience"] == cfg.pretrain.early_stopping_patience
            return bool(saved_es) and same_patience
        if cfg.pretrain.max_optimizer_steps is None:
            return summary.get("epochs_run") == cfg.pretrain.epochs
    return True


def _resolve_pretrain_run(cfg, run_dir: Path) -> Path:
    """Saved paths are absolute: for a run copied from another machine, look it up by name in runs_dir."""
    run_dir = Path(run_dir)
    if (run_dir / "run.json").exists():
        return run_dir
    local = Path(cfg.paths.runs_dir).expanduser() / "pretrain" / run_dir.name
    return local if (local / "run.json").exists() else run_dir


def _pretrain_still_valid(cfg, run_dir: Path) -> bool:
    run_dir = _resolve_pretrain_run(cfg, run_dir)
    meta_path = run_dir / "run.json"
    if not meta_path.exists():
        return False
    meta = read_json(meta_path)
    try:
        variant = variant_config(cfg, meta["method"])
    except ValueError:
        return False
    return _equivalent(variant, "pretrain", run_dir, meta)


def find_runs(cfg, kind: str, marker: str | None = None, same_config: bool = True, **match) -> list[Path]:
    """Runs of a kind (`pretrain`, `probe/<task>`, `codes/<task>`) with the given parameters.

    `marker`: only runs that contain this file. `same_config`: only runs equivalent to `cfg`.
    """
    root = Path(cfg.paths.runs_dir).expanduser() / kind
    found = []
    for meta_path in sorted(root.glob("*/run.json")):
        meta = read_json(meta_path)
        if any(meta.get(k) != v for k, v in match.items()):
            continue
        if marker and not (meta_path.parent / marker).exists():
            continue
        if same_config and not _equivalent(cfg, kind, meta_path.parent, meta):
            continue
        found.append(meta_path.parent)
    return found


def _resume(cfg, kind: str, marker: str, resume: bool, **match) -> Path | None:
    if not resume:
        return None
    done = find_runs(cfg, kind, marker, **match)
    if done:
        print(f"[resume] {kind} {match} -> {done[-1].name}")
        return done[-1]
    return None


# -- data ------------------------------------------------------------------
def open_dataset(cfg):
    """Synthetic dataset, trace cache or SeisBench dataset."""
    if cfg.data.dataset == "synthetic":
        from .data.synthetic import SyntheticSeismicDataset

        return SyntheticSeismicDataset(sampling_rate=cfg.data.sampling_rate)
    if is_trace_cache(cfg.paths.dataset_path):
        cache = TraceCache(cfg.paths.dataset_path)
        exported = cache.info.get("selection", {})
        if exported and exported.get("selection_seed") != cfg.data.selection_seed:
            print("[cache] selection_seed differs from the one of the cache")
        for key in ("max_event_traces", "max_noise_traces"):
            if key in exported and cfg.data[key] and cfg.data[key] > exported[key]:
                print(f"[cache] {key}={cfg.data[key]} but the cache has {exported[key]}")
            elif key in exported and cfg.data[key] and cfg.data[key] < exported[key]:
                print(f"[cache] {key}={cfg.data[key]}: subsample of the cache ({exported[key]})")
        return cache
    return load_dataset(
        cfg.data.dataset,
        cfg.paths.seisbench_cache,
        path=cfg.paths.dataset_path,
        allow_download=cfg.paths.allow_download,
        sampling_rate=cfg.data.sampling_rate,
        component_order=cfg.data.component_order,
    )


def _select_traces(table: pd.DataFrame, cfg) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.data.selection_seed)
    parts = []
    for is_event, cap in ((1, cfg.data.max_event_traces), (0, cfg.data.max_noise_traces)):
        chunk = table[table["is_event"] == is_event]
        if cap and len(chunk) > cap:
            chunk = chunk.iloc[np.sort(rng.choice(len(chunk), size=cap, replace=False))]
        parts.append(chunk)
    return pd.concat(parts).reset_index(drop=True)


def materialize(dataset, items: pd.DataFrame, cfg, seed: int):
    """Windows of an item table: (x, kept items, quality report)."""
    rng = np.random.default_rng(seed)
    d = cfg.data
    window = int(round(d.window_seconds * d.sampling_rate))
    report = QualityReport()
    arrays, kept, positions = [], [], []
    cache_key, cache_trace = None, None

    for pos, row in enumerate(items.itertuples(index=False)):
        report.n_requested += 1
        if row.row_index != cache_key:
            cache_key, cache_trace = row.row_index, np.asarray(dataset.get_waveforms(int(row.row_index)))
        if cache_trace.ndim != 2:
            report.n_bad_shape += 1
            continue
        anchor = None if not np.isfinite(row.anchor) else float(row.anchor)
        offset = None if anchor is None else (float(row.offset_lo), float(row.offset_hi))
        x, where = extract_window(cache_trace, window, anchor, offset, d.sampling_rate, rng,
                                  min_start=row.min_start, max_end=row.max_end)
        if x is None:
            report.n_unplaceable += 1
            continue
        if not check_quality(x, report):
            continue
        arrays.append(preprocess_window(x, d.normalization, d.detrend, d.taper_fraction, d.eps))
        kept.append(pos)
        positions.append(where)

    if not arrays:
        raise RuntimeError(f"no valid window: {report.as_dict()}")
    report.n_kept = len(arrays)
    out = items.iloc[kept].reset_index(drop=True)
    out["anchor_in_window"] = pd.array(positions, dtype="Int64")
    return np.stack(arrays).astype(np.float32), out, report


def _position_summary(items: pd.DataFrame, sampling_rate: int) -> dict:
    """Quantiles of the anchor position in the window, by class."""
    out = {}
    for label, chunk in items.groupby("label"):
        pos = chunk["anchor_in_window"].dropna().astype(float) / sampling_rate
        if len(pos):
            out[str(label)] = {q: round(float(pos.quantile(q)), 2) for q in (0.05, 0.5, 0.95)}
    return out


def prepare(cfg, dataset=None, tasks: list[str] | None = None) -> dict:
    """Subset -> split by event -> one window file per task. `tasks`: only these."""
    dataset = dataset if dataset is not None else open_dataset(cfg)
    resolved = resolve_columns(dataset.metadata)
    table = build_trace_table(dataset.metadata, resolved, tuple(cfg.data.earthquake_categories))
    table = _select_traces(table, cfg)
    table = build_group_aware_splits(
        table,
        group_key=cfg.splits.group_key,
        fractions=cfg.splits.fractions.to_dict(),
        seed=cfg.splits.seed,
    )
    overlaps = overlap_report(table, list(cfg.splits.report_overlap_on))
    if overlaps[cfg.splits.group_key]["status"] != "ok":
        raise AssertionError(f"groups that cross the splits: {overlaps[cfg.splits.group_key]}")

    out_dir = _dataset_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, traces_hash = write_table(table, out_dir / "traces.csv")
    summary = {
        "dataset": cfg.data.dataset,
        "resolved_columns": resolved,
        "n_traces": int(len(table)),
        "split_counts": table["split"].value_counts().to_dict(),
        "trace_overlap": overlaps,
        "traces_hash": traces_hash,
        "config_hash": config_hash(cfg),
        "tasks": {},
    }
    previous_path = out_dir / "prepare_report.json"
    if tasks is not None and previous_path.exists():
        summary["tasks"] = read_json(previous_path).get("tasks", {})
    unknown = set(tasks or []) - set(cfg.tasks.keys())
    if unknown:
        raise KeyError(f"unknown tasks: {sorted(unknown)}")
    for name in cfg.tasks.keys():
        if tasks is not None and name not in tasks:
            continue
        k = task_registry.SEED_INDEX[name]
        rng = np.random.default_rng(cfg.data.selection_seed + 1000 * (k + 1))
        spec = task_registry.build_items(name, table, cfg, rng)
        x, items, quality = materialize(dataset, spec.items, cfg, seed=cfg.data.selection_seed + k)
        _, digest = write_table(items, out_dir / f"{name}.csv")
        np.save(out_dir / f"{name}.npy", x)
        info = {
            "task": name,
            "class_names": spec.class_names,
            "n_classes": len(spec.class_names),
            "shape": list(x.shape),
            "items_hash": digest,
            "traces_hash": traces_hash,
            "counts": items.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
            "quality": quality.as_dict(),
            "anchor_position_s": _position_summary(items, cfg.data.sampling_rate),
            "overlap": overlap_report(items, [cfg.splits.group_key]),
            **spec.info,
        }
        (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        summary["tasks"][name] = info
    (out_dir / "prepare_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    dump_config(cfg, out_dir / "config_resolved.yaml")
    return summary


def _ordered(data) -> bool:
    return bool(data.info.get("ordered", False))


@dataclass
class TaskData:
    name: str
    x: np.ndarray
    items: pd.DataFrame
    info: dict

    @property
    def n_classes(self) -> int:
        return int(self.info["n_classes"])

    def indices(self, split: str) -> np.ndarray:
        return self.items.index[self.items["split"] == split].to_numpy()

    def dataset(self, idx) -> SupervisedDataset:
        idx = np.sort(np.asarray(idx))
        sub = self.items.loc[idx]
        return SupervisedDataset(np.asarray(self.x[idx]), sub["label"].to_numpy(), sub["group"].to_numpy())


def load_task(cfg, name: str) -> TaskData:
    base = _dataset_dir(cfg)
    if not (base / f"{name}.npy").exists():
        raise FileNotFoundError(f"task {name!r} not found in {base}: run pipeline.prepare(cfg) first")
    return TaskData(
        name=name,
        x=np.load(base / f"{name}.npy", mmap_mode="r"),
        items=pd.read_csv(base / f"{name}.csv", dtype={"group": str, "trace_id": str}),
        info=read_json(base / f"{name}.json"),
    )


# -- pretraining -----------------------------------------------------------
def pretrain(cfg, method: str, seed: int, resume: bool = True) -> Path:
    """`method`: a key of `ssl.VARIANTS`."""
    cfg = variant_config(cfg, method)
    done = _resume(cfg, "pretrain", "encoder.pt", resume, method=method, seed=seed)
    if done:
        return done
    set_seed(seed)
    data = load_task(cfg, cfg.pretrain.task)
    train = data.items[data.items["split"] == "train"]
    assert_pretrain_split(train)
    idx = train.index.to_numpy()
    x = np.asarray(data.x[idx])

    encoder = build_encoder(cfg, n_channels=x.shape[1], n_samples=x.shape[2])
    module, dataset = build_pretraining(method, cfg, encoder, x, train["group"].to_numpy(), seed)
    run = RunDirectory.create(cfg.paths.runs_dir, "pretrain", method=method, seed=seed)
    run.write_meta(cfg, {
        "method": method,
        "seed": seed,
        "data": {"task": data.name, "items_hash": data.info["items_hash"], "n_windows": int(len(x))},
    })
    loader = _loader(dataset, cfg.pretrain.batch_size, True, cfg.pretrain.workers)
    device = _device()
    print(f"[pretrain] {method} seed={seed} · {len(x)} windows · {len(loader)} batches/epoch · "
          f"{cfg.pretrain.epochs} epochs · encoder {encoder.n_parameters() / 1e6:.2f} M · {device}", flush=True)
    result = pretrain_loop(module, loader, cfg, device,
                           on_epoch=_progress(run, cfg.pretrain.log_every, cfg.pretrain.epochs,
                                              ("loss", "lr", "mean_positive_similarity")))
    print(f"[pretrain] done: {result['epochs_run']} epochs, loss {result['best_loss']:.4f}", flush=True)
    run.save(
        {
            "encoder": cpu_state(encoder),
            "method": method,
            "seed": seed,
            "input_shape": list(x.shape[1:]),
            "pretrain_run": str(run.path),
        },
        "encoder.pt",
    )
    if base_method(method) == "mae":   # not used downstream, only to look at reconstructions
        state = {k: v for k, v in cpu_state(module).items() if not k.startswith("encoder.")}
        run.save({"decoder": state, "method": method, "seed": seed}, "decoder.pt")
    run.write_json("summary.json", result)
    return run.path


def _handcrafted_encoder(cfg, input_shape) -> HandcraftedEncoder:
    hc = cfg.codes.handcrafted
    return HandcraftedEncoder(
        input_shape[0], input_shape[1], cfg.data.sampling_rate,
        tuple(hc.bands_hz), hc.n_segments, standardize=hc.standardize,
    )


def _load_encoder(cfg, encoder_ref: str, input_shape, data: "TaskData | None" = None):
    """(encoder, method, pretraining run) from `scratch`, `handcrafted`, `raw` or the path of a run or encoder.pt.

    `handcrafted` is standardised on the training windows of `data`, without labels.
    """
    if encoder_ref == HANDCRAFTED:
        if data is None:
            raise ValueError("handcrafted needs the task data for the standardisation")
        enc = _handcrafted_encoder(cfg, input_shape)
        enc.fit(data.x[np.sort(data.indices("train"))])
        return enc, HANDCRAFTED, None
    if encoder_ref == RAW:
        return RawWaveformEncoder(input_shape[0], input_shape[1]), RAW, None
    encoder = build_encoder(cfg, n_channels=input_shape[0], n_samples=input_shape[1])
    if encoder_ref == SCRATCH:
        return encoder, SCRATCH, None
    path = Path(encoder_ref)
    path = path / "encoder.pt" if path.is_dir() else path
    state = torch.load(path, map_location="cpu", weights_only=True)
    if list(state["input_shape"]) != list(input_shape):
        raise ValueError(f"encoder trained on {state['input_shape']}, data {list(input_shape)}")
    encoder.load_state_dict(state["encoder"])
    return encoder, state["method"], state.get("pretrain_run")


def _embed_idx(cfg, enc, data: "TaskData", idx) -> tuple[np.ndarray, np.ndarray]:
    """Frozen representations of `idx`."""
    idx = np.sort(np.asarray(idx))
    device = _device()
    enc.to(device)
    h, y, _ = embed(enc, _loader(data.dataset(idx), cfg.downstream.batch_size, False, 0), device)
    return h, y


# -- downstream ------------------------------------------------------------
def probe(
    cfg, task: str, encoder: str, label_fraction: float, protocol: str, seed: int, resume: bool = True
) -> Path:
    """`encoder`: "scratch", "handcrafted", "raw" or a pretraining run. `protocol`: linear_probe | finetune."""
    encoder = str(encoder)
    done = _resume(
        cfg, f"probe/{task}", "summary.json", resume,
        encoder_ref=encoder, protocol=protocol, label_fraction=label_fraction, seed=seed,
    )
    if done:
        return done
    if encoder in (HANDCRAFTED, RAW) and protocol != "linear_probe":
        raise ValueError(f"{encoder} has no trainable parameters: linear_probe only")
    set_seed(seed)
    data = load_task(cfg, task)
    enc, method, source = _load_encoder(cfg, encoder, data.x.shape[1:], data)
    labelled = sample_label_subset(
        data.items, label_fraction, seed=cfg.downstream.subset_seed, group_key=cfg.splits.group_key
    )
    run = RunDirectory.create(
        cfg.paths.runs_dir, f"probe/{task}",
        method=method, protocol=protocol, lf=label_fraction, seed=seed,
    )
    run.write_meta(cfg, {
        "task": task, "method": method, "protocol": protocol,
        "label_fraction": label_fraction, "seed": seed,
        "encoder_ref": encoder, "pretrain_run": source,
        "class_names": data.info["class_names"],
        "data": {"items_hash": data.info["items_hash"], "n_train_labelled": int(len(labelled))},
    })
    head = build_head(cfg, enc.output_dim, data.n_classes, protocol)
    d = cfg.downstream
    print(f"[probe] {task} · {method} · {protocol} · lf={label_fraction} · seed={seed} · "
          f"{len(labelled)} labelled windows · metric {task_metric(cfg, task)}", flush=True)
    result = fit_head(
        enc,
        head,
        # a last batch of one window breaks the BatchNorm of the fine-tuning head
        _loader(data.dataset(labelled), d.batch_size, True, d.workers,
                drop_last=(len(labelled) % d.batch_size == 1)),
        _loader(data.dataset(data.indices("val")), d.batch_size, False, d.workers),
        cfg,
        _device(),
        freeze_encoder=(protocol == "linear_probe"),
        n_classes=data.n_classes,
        on_improve=lambda state: run.save(state, "best.pt", overwrite=True),
        on_epoch=_progress(run, d.log_every, d.epochs, ("train_loss", f"val_{task_metric(cfg, task)}")),
        metric=task_metric(cfg, task),
    )
    run.write_json("summary.json", result)
    return run.path


def _save_predictions(path: Path, data: "TaskData", idx, y, probs: dict) -> None:
    """Test predictions per window: `item_id`, `group`, `y` and one probability matrix per predictor."""
    items = data.items.loc[idx]
    np.savez_compressed(
        path,
        item_id=items["item_id"].to_numpy().astype(str),
        group=items["group"].to_numpy().astype(str),
        y=np.asarray(y, dtype=np.int16),
        **{f"prob__{k}": np.asarray(v, dtype=np.float16) for k, v in probs.items()},
    )


def evaluate(run_path: str | Path, force: bool = False) -> dict:
    """Test set, with the config saved in the run. Once, unless `force`."""
    run = RunDirectory(Path(run_path))
    target = run.path / "test_metrics.json"
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists: the test set was already read for this run")
    cfg, meta = run.config(), run.meta
    data = load_task(cfg, meta["task"])
    if data.info["items_hash"] != meta["data"]["items_hash"]:
        raise AssertionError("the task data changed after this run")

    state = torch.load(run.path / "best.pt", map_location="cpu", weights_only=False)
    if meta["method"] == HANDCRAFTED:
        enc = _handcrafted_encoder(cfg, data.x.shape[1:])
    elif meta["method"] == RAW:
        enc = RawWaveformEncoder(data.x.shape[1], data.x.shape[2])
    else:
        enc = build_encoder(cfg, n_channels=data.x.shape[1], n_samples=data.x.shape[2])
    enc.load_state_dict(state["encoder"])
    head = build_head(cfg, enc.output_dim, data.n_classes, meta["protocol"])
    head.load_state_dict(state["head"])
    device = _device()
    enc.to(device)
    head.to(device)

    task = meta["task"]
    bs = cfg.downstream.batch_size
    threshold = None
    if data.n_classes == 2:
        # threshold chosen on validation
        val_idx = np.sort(data.indices("val"))
        y_val, p_val, _ = predict(enc, head, _loader(data.dataset(val_idx), bs, False, 0), device)
        threshold = best_threshold(y_val, p_val[:, 1], "mcc")
    test_idx = np.sort(data.indices("test"))
    y, prob, _ = predict(enc, head, _loader(data.dataset(test_idx), bs, False, 0), device)
    _save_predictions(run.path / "predictions.npz", data, test_idx, y, {"model": prob})
    acc = MetricAccumulator(data.n_classes, threshold=threshold, ordinal=_ordered(data))
    acc.update(y, prob)
    metrics = acc.compute()
    metric = task_metric(cfg, task)
    score_key = SCORE_KEYS[metric]
    metrics["metric"] = metric
    metrics["score"] = metrics[score_key]
    metrics.update(selected_on=state["selection_metric"], selection_epoch=state["epoch"])
    run.write_json("test_metrics.json", metrics, overwrite=force)
    return metrics


def pool_task(cfg) -> str:
    return str(cfg.codes.get("pool_task") or cfg.pretrain.task)


def _code_pool(cfg) -> tuple["TaskData", np.ndarray]:
    """Training windows used to fit the binarizer, the same for every task and label fraction."""
    pool = load_task(cfg, pool_task(cfg))
    idx = np.sort(pool.indices("train"))
    n = int(cfg.codes.pool_max)
    if len(idx) > n:
        idx = np.sort(np.random.default_rng(int(cfg.codes.seed)).choice(idx, n, replace=False))
    return pool, idx


@dataclass
class _CodeInputs:
    data: "TaskData"
    method: str
    source: str | None
    pool: tuple | None
    test_idx: np.ndarray
    h_tr: np.ndarray
    y_tr: np.ndarray
    h_te: np.ndarray
    y_te: np.ndarray
    h_fit: np.ndarray


def _code_inputs(cfg, task: str, encoder: str, seed: int) -> _CodeInputs:
    """Representations of the labelled subset, the test set and the pool, from the same encoder."""
    set_seed(seed)
    data = load_task(cfg, task)
    c = cfg.codes
    labelled = sample_label_subset(data.items, c.label_fraction, seed=cfg.downstream.subset_seed,
                                   group_key=cfg.splits.group_key)
    test_idx = np.sort(data.indices("test"))
    pool = _code_pool(cfg) if c.fit_on == "pool" else None
    enc, method, source = _load_encoder(cfg, encoder, data.x.shape[1:], pool[0] if pool else data)
    h_tr, y_tr = _embed_idx(cfg, enc, data, labelled)
    h_te, y_te = _embed_idx(cfg, enc, data, test_idx)
    h_fit = _embed_idx(cfg, enc, pool[0], pool[1])[0] if pool else h_tr
    return _CodeInputs(data, method, source, pool, test_idx, h_tr, y_tr, h_te, y_te, h_fit)


def _code_meta(cfg, task: str, encoder: str, seed: int, x: _CodeInputs) -> dict:
    c, pool = cfg.codes, x.pool
    return {
        "task": task, "method": x.method, "seed": seed, "encoder_ref": encoder,
        "label_fraction": float(c.label_fraction),
        "fit_on": str(c.fit_on), "nested_random": bool(c.nested_random),
        "fit_pool": ({"task": pool_task(cfg), "n": int(len(pool[1])), "items_hash": pool[0].info["items_hash"]}
                     if pool else None),
        "pretrain_run": x.source, "representation_dim": int(x.h_tr.shape[1]),
        "data": {"items_hash": x.data.info["items_hash"]},
    }


def codes(cfg, task: str, encoder: str, seed: int, resume: bool = True) -> Path:
    """kNN on frozen representations: float32 reference and binary codes, evaluated on the test set."""
    encoder = str(encoder)
    done = _resume(cfg, f"codes/{task}", "codes.csv", resume, encoder_ref=encoder, seed=seed)
    if done:
        return done
    x = _code_inputs(cfg, task, encoder, seed)
    data, h_tr, y_tr, h_te, y_te, h_fit, test_idx = x.data, x.h_tr, x.y_tr, x.h_te, x.y_te, x.h_fit, x.test_idx
    c = cfg.codes
    run = RunDirectory.create(cfg.paths.runs_dir, f"codes/{task}", method=x.method, seed=seed)
    run.write_meta(cfg, _code_meta(cfg, task, encoder, seed, x))
    n = data.n_classes
    float_proba = cosine_knn_proba(h_tr, y_tr, h_te, c.k, n)
    probs = {"float32": float_proba}
    metric = task_metric(cfg, task)
    knn_key = {"mcc_opt": "mcc", "f1_opt": "macro_f1"}.get(SCORE_KEYS[metric], SCORE_KEYS[metric])

    def scored(values, proba):
        # mean fraction of the k neighbours with the label of the query
        precision = float(proba[np.arange(len(y_te)), y_te].mean())
        return {**values, "score": values[knn_key], "metric": knn_key, "precision_at_k": precision}

    rows = [{
        "binarizer": "float32", "n_bits": 32 * h_tr.shape[1], "bytes": 4 * h_tr.shape[1],
        **scored(classification_metrics(y_te, float_proba, n, ordinal=_ordered(data)), float_proba),
    }]
    for name in c.methods:
        for bits in c.bits:
            if name in ("pca_sign", "itq") and bits > min(h_fit.shape):
                continue
            nested = max(c.bits) if (name == "random_sign" and c.nested_random) else None
            binarizer = Binarizer(bits, name, seed=c.seed + seed, itq_iterations=c.itq_iterations,
                                  nested_max=nested).fit(h_fit)
            proba = hamming_knn_proba(binarizer.transform(h_tr), y_tr, binarizer.transform(h_te), c.k, n)
            probs[f"{name}_{bits}"] = proba
            rows.append({
                "binarizer": name, "n_bits": bits, "bytes": code_bytes(bits),
                **scored(classification_metrics(y_te, proba, n, ordinal=_ordered(data)), proba),
            })
    table = pd.DataFrame(rows)
    table.insert(0, "k", c.k)
    _save_predictions(run.path / "predictions.npz", data, test_idx, y_te, probs)
    table.to_csv(run.path / "codes.csv", index=False)  # written last: marks the run as complete
    return run.path


# -- report ----------------------------------------------------------------
def _collect(cfg, runs_dir: Path, kind: str, filename: str) -> pd.DataFrame:
    """Results of the runs equivalent to `cfg`; the most recent wins."""
    rows = []
    for meta_path in sorted((runs_dir / kind).rglob("run.json")):
        result_path = meta_path.parent / filename
        if not result_path.exists():
            continue
        run_kind = str(meta_path.parent.parent.relative_to(runs_dir))
        meta = read_json(meta_path)
        if not _equivalent(cfg, run_kind, meta_path.parent, meta):
            continue
        base = {
            "run": str(meta_path.parent),
            "created": meta.get("created_utc"),
            "task": meta.get("task"),
            "method": meta.get("method"),
            "protocol": meta.get("protocol"),
            "label_fraction": meta.get("label_fraction"),
            **({"fit_on": meta.get("fit_on")} if kind == "codes" else {}),
            "seed": meta.get("seed"),
            "pretrain_run": meta.get("pretrain_run"),
            "config_hash": meta.get("config_hash"),
            "commit": (meta.get("git") or {}).get("commit"),
        }
        if filename.endswith(".json"):
            result = read_json(result_path)
            rows.append({**base, **{k: v for k, v in result.items() if not isinstance(v, list)}})
        else:
            for record in pd.read_csv(result_path).to_dict("records"):
                rows.append({**base, **record})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keys = ["task", "method", "protocol", "label_fraction", "seed"]
    if "binarizer" in df.columns:
        keys = CODES_KEYS
    return df.sort_values("created").drop_duplicates(keys, keep="last").reset_index(drop=True)


CODES_KEYS = ["task", "method", "label_fraction", "fit_on", "seed", "binarizer", "n_bits"]


def accumulate_codes(cfg, all_name: str = "codes_all.csv") -> Path:
    """Adds `codes.csv` to `codes_all.csv`.

    `report` only collects the current `codes.label_fraction`: call both after each fraction.
    """
    out_dir = Path(cfg.paths.results_dir).expanduser()
    current_path, all_path = out_dir / "codes.csv", out_dir / all_name
    if not current_path.exists():
        raise FileNotFoundError(f"{current_path} not found: run pipeline.report(cfg) first")
    current = pd.read_csv(current_path)
    frames = [pd.read_csv(all_path), current] if all_path.exists() else [current]
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("created", kind="stable")
    merged = merged.drop_duplicates(CODES_KEYS, keep="last").reset_index(drop=True)
    merged.to_csv(all_path, index=False)
    return all_path


def report(cfg) -> dict:
    runs_dir = Path(cfg.paths.runs_dir).expanduser()
    out_dir = Path(cfg.paths.results_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    probe_df = _collect(cfg, runs_dir, "probe", "test_metrics.json")
    codes_df = _collect(cfg, runs_dir, "codes", "codes.csv")
    summary: dict = {"n_probe_runs": int(len(probe_df)), "n_codes_rows": int(len(codes_df))}
    if not codes_df.empty:
        codes_df.to_csv(out_dir / "codes.csv", index=False)
    if probe_df.empty:
        (out_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    probe_df.to_csv(out_dir / "probe.csv", index=False)

    summary["table"] = (
        probe_df.groupby(["task", "protocol", "label_fraction", "method"])["score"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .to_dict("records")
    )
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


# -- grid and smoke config -------------------------------------------------
def run_grid(
    cfg,
    encoders: dict,
    tasks=None,
    protocols=("linear_probe", "finetune"),
    label_fractions=None,
    verbose: bool = True,
) -> dict:
    """Probes with test, and report. `encoders`: {(method, seed): run or weights file}.

    Scratch and handcrafted (linear probe only) are always included.
    """
    tasks = list(tasks or task_names(cfg))
    fractions = list(label_fractions or cfg.downstream.label_fractions)
    for seed in sorted({s for _, s in encoders}):
        refs = [(SCRATCH, SCRATCH), (HANDCRAFTED, HANDCRAFTED)]
        refs += [(m, str(ref)) for (m, s), ref in encoders.items() if s == seed]
        for task in tasks:
            for name, ref in refs:
                for protocol in protocols:
                    if name == HANDCRAFTED and protocol != "linear_probe":
                        continue
                    for fraction in fractions:
                        run = probe(cfg, task, ref, fraction, protocol, seed)
                        target = run / "test_metrics.json"
                        metrics = read_json(target) if target.exists() else evaluate(run)
                        if verbose:
                            print(f"{task:12s} {name:8s} {protocol:12s} lf={fraction:<5g} seed={seed} "
                                  f"{metrics['metric']}={metrics['score']:.4f}")
    return report(cfg)


def smoke_config(workdir: str | Path = "runs/smoke"):
    """Small config on synthetic data."""
    workdir = Path(workdir)
    cfg = load_config(REPO_ROOT / "config.yaml")
    cfg.paths.data_dir = str(workdir / "data")
    cfg.paths.runs_dir = str(workdir / "runs")
    cfg.paths.results_dir = str(workdir / "results")
    cfg.data.dataset = "synthetic"
    cfg.data.window_seconds = 10.0
    cfg.data.max_event_traces = 240
    cfg.data.max_noise_traces = 120
    for task in cfg.tasks.keys():
        cfg.tasks[task].max_per_class = 120
    cfg.tasks.magnitude_trig.magnitude_type = None   # no magnitude scale in the synthetic data
    cfg.encoder.embed_dim = 32
    cfg.encoder.depth = 1
    cfg.encoder.num_heads = 4
    cfg.pretrain.epochs = 2
    cfg.pretrain.batch_size = 32
    cfg.pretrain.warmup_epochs = 1
    cfg.pretrain.workers = 0
    cfg.pretrain.mae.decoder_dim = 32
    cfg.pretrain.mae.decoder_depth = 1
    cfg.downstream.label_fractions = [1.0]
    cfg.downstream.epochs = 2
    cfg.downstream.batch_size = 32
    cfg.downstream.workers = 0
    cfg.codes.bits = [8, 16]
    cfg.codes.k = 5
    return cfg
