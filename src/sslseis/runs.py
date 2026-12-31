"""Run directories, provenance and seeding.

Layout: <runs_dir>/<kind>/<key>-<value>__...__<timestamp>/. Existing files are not overwritten by default.
"""

from __future__ import annotations

import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = [
    "set_seed",
    "worker_init_fn",
    "git_commit",
    "package_versions",
    "RunDirectory",
    "read_json",
]

_TRACKED_PACKAGES = ("torch", "numpy", "pandas", "scikit-learn", "seisbench", "pyyaml")


# -- seeding ---------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Per-worker seed; otherwise workers repeat the same augmentations."""
    base = torch.initial_seed() % (2**31 - 1)
    np.random.seed(base + worker_id)
    random.seed(base + worker_id)


# -- provenance ------------------------------------------------------------
def git_commit(repo: str | Path | None = None) -> dict[str, Any]:
    from .config import REPO_ROOT

    repo = repo or REPO_ROOT

    def _run(args: list[str]) -> str | None:
        try:
            out = subprocess.run(args, cwd=str(repo), capture_output=True, text=True, timeout=10, check=False)
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    dirty = _run(["git", "status", "--porcelain"])
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(dirty) if dirty is not None else None,
    }


def package_versions() -> dict[str, str | None]:
    from importlib import metadata

    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}".replace(".", "p")
    return str(value)


class RunDirectory:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @classmethod
    def create(cls, root: str | Path, kind: str, **parts: Any) -> "RunDirectory":
        stem = "__".join(f"{k}-{_fmt(v)}" for k, v in parts.items())
        base = Path(root) / kind / f"{stem}__{time.strftime('%Y%m%d-%H%M%S')}"
        path, n = base, 0
        while True:
            try:
                path.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                n += 1
                path = base.with_name(f"{base.name}-{n}")
        run = cls(path)
        run.parts = {"kind": kind, **parts}
        return run

    # -- write -------------------------------------------------------------
    def write_meta(self, cfg, extra: dict | None = None) -> Path:
        from .config import config_hash, dump_config

        meta = {
            **getattr(self, "parts", {}),
            "config_hash": config_hash(cfg),
            "config_meta": cfg.meta.to_dict() if "meta" in cfg else {},
            "git": git_commit(),
            "packages": package_versions(),
            "host": {"hostname": socket.gethostname(), "platform": platform.platform()},
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(extra or {}),
        }
        dump_config(cfg, self.path / "config_resolved.yaml")
        return self.write_json("run.json", meta)

    def write_json(self, name: str, obj: Any, overwrite: bool = False) -> Path:
        target = self._target(name, overwrite)
        target.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
        return target

    def log(self, record: dict, name: str = "metrics.jsonl") -> None:
        with (self.path / name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def save(self, state: dict, name: str, overwrite: bool = False) -> Path:
        target = self._target(name, overwrite)
        torch.save(state, target)
        return target

    def _target(self, name: str, overwrite: bool) -> Path:
        target = self.path / name
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} already exists")
        return target

    # -- read --------------------------------------------------------------
    @property
    def meta(self) -> dict:
        return read_json(self.path / "run.json")

    def config(self):
        from .config import load_config

        return load_config(self.path / "config_resolved.yaml")
