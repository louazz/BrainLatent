"""Checkpoints: weights + metadata + the full config, written atomically.

    best.pt   model weights, meta, config (selected by the validation metric)
    last.pt   the above + optimizer, scheduler and trainer state (for resuming)
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict, config: dict, optimizer=None, scheduler=None,
                    trainer_state: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {"model": model.state_dict(), "meta": meta, "config": config}
    if optimizer is not None:
        obj["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        obj["scheduler"] = scheduler.state_dict()
    if trainer_state is not None:
        obj["trainer_state"] = trainer_state
        obj["rng"] = rng_state()
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def load_weights(model: nn.Module, state_dict: dict, prefixes: Iterable[str] | None = None,
                 strict: bool = True) -> tuple[list[str], list[str]]:
    """Load (a prefix-filtered subset of) a state dict. With prefixes, only those keys are
    loaded and `strict` applies to them only."""
    if prefixes is not None:
        prefixes = tuple(prefixes)
        state_dict = {k: v for k, v in state_dict.items() if k.startswith(prefixes)}
        own = {k for k in model.state_dict() if k.startswith(prefixes)}
        missing = sorted(own - set(state_dict))
        unexpected = sorted(set(state_dict) - set(model.state_dict()))
        if strict and (missing or unexpected):
            raise KeyError(f"missing {missing[:5]}..., unexpected {unexpected[:5]}...")
        model.load_state_dict(state_dict, strict=False)
        return missing, unexpected
    res = model.load_state_dict(state_dict, strict=strict)
    return list(res.missing_keys), list(res.unexpected_keys)
