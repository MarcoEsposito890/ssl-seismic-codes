"""Pretraining, probes and binary codes of the paper.

Install with `pip install -e .`, or `pip install -e ".[stead]"` to read STEAD in the SeisBench format
(Python 3.10 to 3.14). The notebooks need `".[explore]"`.

    python scripts/reproduce.py --smoke                      # synthetic data
    python scripts/reproduce.py --dataset-path DIR           # STEAD, SeisBench format or trace cache
    python scripts/reproduce.py --only codes --workdir DIR   # one stage
    python scripts/reproduce.py --pretrained --dataset-path DIR   # encoders of weights/, no pretraining

Completed runs are reused. Data, runs and results go to <workdir>/{data,runs,results}.
ITQ, the binarizer reported in the paper, was chosen on the validation set; the selection is not repeated here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sslseis import config, pipeline  # noqa: E402

METHODS = ["mae-stft", "simclr-freqmask", "mae", "simclr"]
SEEDS = [0, 1, 2]
WEIGHTS = REPO / "weights"
STAGES = ["prepare", "pretrain", "probe", "codes"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_cfg(smoke: bool, workdir: Path, dataset_path: str | None):
    if smoke:
        cfg = pipeline.smoke_config(workdir)
        cfg.pretrain.epochs = 1
        cfg.downstream.epochs = 1
        return cfg
    cfg = config.load_config()
    cfg.paths.data_dir = str(workdir / "data")
    cfg.paths.runs_dir = str(workdir / "runs")
    cfg.paths.results_dir = str(workdir / "results")
    if dataset_path:
        cfg.paths.dataset_path = dataset_path
    return cfg


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="synthetic data, one epoch, one seed")
    ap.add_argument("--only", nargs="*", choices=STAGES, help="run only these stages")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, help="default: 0 1 2, or 0 with --smoke")
    ap.add_argument("--pretrained", action="store_true", help="use the encoders of weights/ (seed 0)")
    ap.add_argument("--workdir", help="default: the repository, or runs/smoke with --smoke")
    ap.add_argument("--dataset-path", help="overrides paths.dataset_path")
    args = ap.parse_args(argv)
    stages = args.only or STAGES
    if args.pretrained and (args.smoke or args.seeds not in (None, [0])):
        ap.error("weights/ has the full-size encoders of seed 0 only")
    workdir = Path(args.workdir).expanduser() if args.workdir else REPO / ("runs/smoke" if args.smoke else "")
    cfg = build_cfg(args.smoke, workdir, args.dataset_path)
    methods = args.methods
    seeds = args.seeds or ([0] if args.smoke or args.pretrained else SEEDS)
    fractions = list(cfg.downstream.label_fractions)
    tasks = pipeline.task_names(cfg)
    results = Path(cfg.paths.results_dir).expanduser()
    results.mkdir(parents=True, exist_ok=True)
    log(f"device {pipeline._device()} · stages {stages} · {workdir}")

    if "prepare" in stages:
        data_dir = Path(cfg.paths.data_dir).expanduser() / cfg.data.dataset
        todo = [t for t in tasks if not (data_dir / f"{t}.npy").exists()]
        if todo:
            log(f"prepare {todo}")
            pipeline.prepare(cfg, tasks=todo)

    enc = {}
    if any(s in stages for s in ("pretrain", "probe", "codes")):
        for s in seeds:
            for m in methods:
                enc[(m, s)] = str(WEIGHTS / f"{m}_seed{s}.pt" if args.pretrained else pipeline.pretrain(cfg, m, s))
        (results / "encoders.json").write_text(json.dumps({f"{m}|{s}": p for (m, s), p in enc.items()}, indent=1))

    if "probe" in stages:
        pipeline.run_grid(cfg, enc, tasks=tasks, label_fractions=fractions)

    if "codes" in stages:
        for lf in fractions:
            cfg.codes.label_fraction = lf
            for s in seeds:
                for task in tasks:
                    for ref in ["scratch", "handcrafted", "raw", *[enc[(m, s)] for m in methods]]:
                        pipeline.codes(cfg, task, ref, s)
                log(f"codes: label fraction {lf}, seed {s}")
            pipeline.report(cfg)
            pipeline.accumulate_codes(cfg)

    log(f"done: {results}")
    return results


if __name__ == "__main__":
    main()
