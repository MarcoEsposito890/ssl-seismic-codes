"""YAML config with dotted access. Only existing keys can be assigned."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import yaml

__all__ = ["Node", "load_config", "apply_overrides", "config_hash", "dump_config", "stage_hash"]

REPO_ROOT = Path(__file__).resolve().parents[2]


class Node:
    def __init__(self, data: dict[str, Any] | None = None) -> None:
        object.__setattr__(self, "_data", {})
        for key, value in (data or {}).items():
            self[key] = value

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name not in data:
            raise AttributeError(f"missing config key: {name!r}. Available: {sorted(data)}")
        return data[name]

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self:
            raise AttributeError(f"missing config key: {name!r}. Available: {sorted(self.keys())}")
        self[name] = value

    def __getitem__(self, key: str) -> Any:
        return object.__getattribute__(self, "_data")[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, dict):
            value = Node(value)
        elif isinstance(value, list):
            value = [Node(v) if isinstance(v, dict) else v for v in value]
        object.__getattribute__(self, "_data")[key] = value

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_data")

    def __iter__(self) -> Iterator[str]:
        return iter(object.__getattribute__(self, "_data"))

    def keys(self):
        return object.__getattribute__(self, "_data").keys()

    def items(self):
        return object.__getattribute__(self, "_data").items()

    def get(self, key: str, default: Any = None) -> Any:
        return object.__getattribute__(self, "_data").get(key, default)

    def copy(self) -> "Node":
        return Node(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in self.items():
            if isinstance(value, Node):
                out[key] = value.to_dict()
            elif isinstance(value, list):
                out[key] = [v.to_dict() if isinstance(v, Node) else v for v in value]
            else:
                out[key] = value
        return out

    def __repr__(self) -> str:  # pragma: no cover
        return f"Node({self.to_dict()!r})"


def default_config_path() -> Path:
    return REPO_ROOT / "config.yaml"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: str | Path | None = None) -> Node:
    """`config.yaml` of the repo, or the config saved in a run."""
    path = Path(path) if path is not None else default_config_path()
    data = _read_yaml(path)
    data.pop("meta", None)
    cfg = Node(data)
    cfg["meta"] = {"config_files": [str(path.resolve())], "overrides": {}}
    return cfg


def apply_overrides(cfg: Node, overrides: dict[str, Any]) -> Node:
    """Dotted overrides, e.g. {"data.window_seconds": 30.0}, recorded in `cfg.meta.overrides`."""
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        node = cfg
        for part in parts[:-1]:
            node = getattr(node, part)
        getattr(node, parts[-1])  # raises if the key does not exist
        node[parts[-1]] = value
        cfg.meta.overrides[dotted] = value
    return cfg


def config_hash(cfg: Node) -> str:
    data = {k: v for k, v in cfg.to_dict().items() if k != "meta"}
    payload = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def dump_config(cfg: Node, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False, allow_unicode=True)
    return path


# -- stage hash --------------------------------------------------------------
# Keys that do not change the results.
_IGNORED = {
    "pretrain": ("workers", "early_stopping", "early_stopping_patience", "log_every"),
    "downstream": ("workers", "log_every"),
}

# Settings of a loss that is not in this repository. They stay in the hash so that the runs
# of the paper are still recognised.
_PATCH_SPECTRAL = {"n_fft": 32, "hop": 8, "eps": 0.1, "w_lmm": 1.0, "w_mse": 1.0, "w_lmv": 1.0}


def _drop(section: dict, keys) -> dict:
    return {k: v for k, v in section.items() if k not in keys}


def stage_hash(cfg: "Node | dict", stage: str, task: str | None = None, handcrafted: bool = False) -> str:
    """Hash of the config sections that determine the result of a stage."""
    data = cfg.to_dict() if isinstance(cfg, Node) else cfg
    common = {"data": data["data"], "splits": data["splits"], "encoder": data["encoder"]}
    if stage == "pretrain":
        task = data["pretrain"]["task"]
        pre = _drop(data["pretrain"], _IGNORED["pretrain"])
        pre["mae"] = {**pre["mae"], "patch_spectral": _PATCH_SPECTRAL}
        payload = {**common, "task": data["tasks"][task], "pretrain": pre}
    elif stage == "probe":
        payload = {
            **common,
            "task": data["tasks"][task],
            "downstream": _drop(data["downstream"], _IGNORED["downstream"]),
            "primary_metric": data["project"]["primary_metric"],
        }
    elif stage == "codes":
        codes_cfg = dict(data["codes"])
        hc = codes_cfg.pop("handcrafted")
        payload = {
            **common,
            "task": data["tasks"][task],
            "codes": codes_cfg,
            "handcrafted": hc if handcrafted else None,
            "downstream": {k: data["downstream"][k] for k in ("batch_size", "subset_seed")},
        }
    else:
        raise ValueError(f"unknown stage: {stage!r}")
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
