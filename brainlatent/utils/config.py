"""Plain-YAML configuration with `_base_` includes and dotted CLI overrides.

We deliberately avoid Hydra: a config is a nested dict loaded from YAML, a file may
list parent files under `_base_` (paths relative to itself, merged in order, the
child wins), and command-line arguments of the form `a.b.c=value` override keys.

    cfg = load_config("configs/stage2.yaml", ["train.lr=3e-4", "debug=true"])
    cfg.train.lr        # attribute access
    cfg["train"]["lr"]  # dict access
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


class Config(dict):
    """A dict with attribute access, recursively."""

    def __init__(self, data: dict | None = None):
        super().__init__()
        for k, v in (data or {}).items():
            self[k] = _wrap(v)

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(f"config has no key '{key}'") from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = _wrap(value)

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self))

    def __deepcopy__(self, memo):
        return Config(copy.deepcopy(self.to_dict(), memo))


def _wrap(v: Any) -> Any:
    if isinstance(v, dict) and not isinstance(v, Config):
        return Config(v)
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    return v


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_bases(path: Path) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    bases = data.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for b in bases:
        merged = deep_merge(merged, _load_yaml_with_bases((path.parent / b).resolve()))
    return deep_merge(merged, data)


def parse_override(text: str) -> tuple[list[str], Any]:
    if "=" not in text:
        raise ValueError(f"override must look like key.sub=value, got '{text}'")
    key, raw = text.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw)


def apply_overrides(data: dict, overrides: Iterable[str]) -> dict:
    data = copy.deepcopy(data)
    for ov in overrides:
        keys, value = parse_override(ov)
        node = data
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return data


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    data = _load_yaml_with_bases(Path(path).resolve())
    data = apply_overrides(data, overrides)
    return Config(data)


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg)), f, sort_keys=False)


# --------------------------------------------------------------------------------------
# CLI helpers shared by every entry point
# --------------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
DEBUG_OVERLAY = REPO_ROOT / "configs" / "debug.yaml"


def make_parser(description: str, default_config: str):
    import argparse

    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=default_config)
    ap.add_argument("--extra", action="append", default=[], help="extra YAML merged on top (repeatable)")
    ap.add_argument("--debug", action="store_true",
                    help="tiny synthetic data, mock diffusion, a few steps on CPU (smoke test)")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    return ap


def resolve_config(config: str | Path, extra=(), debug: bool = False, overrides=()) -> Config:
    """stage config (+ _base_) -> --extra files -> [--debug overlay -> debug_overrides] -> key=value."""
    data = _load_yaml_with_bases(Path(config).resolve())
    for e in extra:
        data = deep_merge(data, _load_yaml_with_bases(Path(e).resolve()))
    if debug:
        data = deep_merge(data, _load_yaml_with_bases(DEBUG_OVERLAY))
        data = deep_merge(data, data.get("debug_overrides") or {})
        data["debug"] = True
    data = apply_overrides(data, overrides)
    return Config(data)


def config_from_args(args) -> Config:
    return resolve_config(args.config, args.extra, args.debug, args.overrides)
