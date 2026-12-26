"""Hooks for extra fMRI-only pretraining data (Stage 1 only).

A source is a function `(cfg) -> PretrainSource` registered under a name and enabled
with `stage1.extra_sources: [name, ...]`. Its subjects get IDs outside NSD's 1..8 so
their adapters never collide with NSD ones (convention: BOLD5000 101-104,
THINGS-fMRI 201-203). Stage 1 needs betas only; no images, no targets.

To add a dataset later: write it in the processed NSD layout (betas.h5 + trials.csv per
subject, see nsd.py; set `image_id` to -1 if unknown), then register a loader that
returns `PretrainSource(subjects=load_subjects(...), rows={s: all rows})`.
Make sure none of its stimuli overlap the NSD shared1000 images (BOLD5000 contains COCO
images): filter those trials out in the loader.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from brainlatent.data.nsd import SubjectData


@dataclass
class PretrainSource:
    subjects: dict[int, SubjectData]
    rows: dict[int, np.ndarray]  # training rows per subject
    val_rows: dict[int, np.ndarray] | None = None


PRETRAIN_SOURCES: dict[str, Callable] = {}


def register_pretrain_source(name: str):
    def deco(fn):
        PRETRAIN_SOURCES[name] = fn
        return fn

    return deco


def load_pretrain_sources(names, cfg) -> list[PretrainSource]:
    out = []
    for n in names or []:
        if n not in PRETRAIN_SOURCES:
            raise KeyError(f"unknown pretraining source '{n}'; registered: {sorted(PRETRAIN_SOURCES)}")
        out.append(PRETRAIN_SOURCES[n](cfg))
    return out


@register_pretrain_source("bold5000")
def _bold5000(cfg) -> PretrainSource:  # pragma: no cover - placeholder
    raise NotImplementedError("BOLD5000 loader not implemented yet (subject IDs 101-104 reserved)")


@register_pretrain_source("things_fmri")
def _things(cfg) -> PretrainSource:  # pragma: no cover - placeholder
    raise NotImplementedError("THINGS-fMRI loader not implemented yet (subject IDs 201-203 reserved)")
