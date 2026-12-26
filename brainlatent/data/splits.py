"""Deterministic train / val / test / calibration splits, saved to disk.

Rules (checked by `check_no_leakage`, which runs every time splits are built or loaded):

* test     = every trial whose image is in the shared1000 set. These trials never
             appear in any training or validation split of any stage, for any subject.
             (Stage 1 is fMRI-only, but it is still excluded there.)
* val      = all trials of `val_images_per_subject` randomly chosen non-shared images,
             so repeats of one image never straddle train and val.
* train    = every remaining trial.
* holdout  = optional "new" subject for Stage 3. It is absent from Stage 1/2 subject
             lists. Its calibration budget is the first N chronological training
             trials, N = minutes x trials_per_minute (or whole sessions). A
             `val_fraction` of the images inside that budget becomes the Stage 3
             validation set, so model selection never uses data beyond the budget.

Splits are stored as row indices into each subject's `trials.csv`, together with a
fingerprint of the trial tables so that a stale split file is detected.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from brainlatent.data.nsd import TrialTable

STAGES = ("stage1", "stage2", "stage3", "test")


class LeakageError(AssertionError):
    pass


@dataclass
class SplitConfig:
    seed: int = 0
    val_images_per_subject: int = 300
    holdout_subject: int | None = None
    calibration_minutes: Sequence[float] = (15, 30, 60, 120)
    calibration_unit: str = "trials"  # "trials" or "sessions"
    trials_per_minute: float = 12.5  # 750 trials per ~60 min NSD session (MindEye2 "1 session = 1 h")
    minutes_per_session: float = 60.0
    calibration_val_fraction: float = 0.1

    @classmethod
    def from_cfg(cls, c) -> "SplitConfig":
        cal = c.get("calibration", {}) or {}
        return cls(
            seed=int(c.get("seed", 0)),
            val_images_per_subject=int(c.get("val_images_per_subject", 300)),
            holdout_subject=c.get("holdout_subject"),
            calibration_minutes=tuple(cal.get("minutes", (15, 30, 60, 120))),
            calibration_unit=cal.get("unit", "trials"),
            trials_per_minute=float(cal.get("trials_per_minute", 12.5)),
            minutes_per_session=float(cal.get("minutes_per_session", 60.0)),
            calibration_val_fraction=float(cal.get("val_fraction", 0.1)),
        )

    def name(self) -> str:
        h = "none" if self.holdout_subject is None else f"{int(self.holdout_subject):02d}"
        return f"seed{self.seed}_holdout{h}"


@dataclass
class Splits:
    meta: dict
    subjects: dict[int, dict[str, np.ndarray]]  # subject -> {"train","val","test"} rows
    calibration: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)  # minutes -> {"train","val"}

    # ---- stage views ---------------------------------------------------------------

    @property
    def holdout_subject(self) -> int | None:
        return self.meta.get("holdout_subject")

    @property
    def all_subjects(self) -> list[int]:
        return sorted(self.subjects)

    def stage_subjects(self, stage: str) -> list[int]:
        if stage in ("stage1", "stage2"):
            return [s for s in self.all_subjects if s != self.holdout_subject]
        if stage == "stage3":
            return [] if self.holdout_subject is None else [self.holdout_subject]
        if stage == "test":
            return self.all_subjects
        raise ValueError(stage)

    def rows(self, stage: str, part: str, minutes: float | None = None) -> dict[int, np.ndarray]:
        """Rows per subject for a stage ("stage1"|"stage2"|"stage3"|"test") and part."""
        if stage in ("stage1", "stage2"):
            if part not in ("train", "val"):
                raise ValueError(f"{stage} has parts train/val, not {part}")
            return {s: self.subjects[s][part] for s in self.stage_subjects(stage)}
        if stage == "stage3":
            if self.holdout_subject is None:
                raise ValueError("splits were built without a holdout subject")
            if part == "test":
                return {self.holdout_subject: self.subjects[self.holdout_subject]["test"]}
            if minutes is None:
                raise ValueError("stage3 needs `minutes`")
            return {self.holdout_subject: self.calibration[_mkey(minutes)][part]}
        if stage == "test":
            return {s: self.subjects[s]["test"] for s in self.all_subjects}
        raise ValueError(stage)

    def iter_training_parts(self):
        """Every (stage, subject, part, rows) that is used for training or model selection."""
        for st in ("stage1", "stage2"):
            for part in ("train", "val"):
                for s, r in self.rows(st, part).items():
                    yield st, s, part, r
        for m, d in self.calibration.items():
            for part in ("train", "val"):
                yield f"stage3[{m}min]", self.holdout_subject, part, d[part]

    # ---- io ----------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "meta": self.meta,
            "subjects": {str(s): {k: v.tolist() for k, v in d.items()} for s, d in self.subjects.items()},
            "calibration": {m: {k: v.tolist() for k, v in d.items()} for m, d in self.calibration.items()},
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Splits":
        obj = json.loads(Path(path).read_text())
        arr = lambda v: np.asarray(v, dtype=np.int64)  # noqa: E731
        return cls(
            meta=obj["meta"],
            subjects={int(s): {k: arr(v) for k, v in d.items()} for s, d in obj["subjects"].items()},
            calibration={m: {k: arr(v) for k, v in d.items()} for m, d in obj["calibration"].items()},
        )


def _mkey(minutes: float) -> str:
    return f"{float(minutes):g}"


# --------------------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------------------


def _split_by_image(table: TrialTable, rows: np.ndarray, n_val_images: int, rng: np.random.Generator):
    ids = np.unique(table.image_id[rows])
    n_val = min(n_val_images, max(len(ids) - 1, 0))
    val_ids = rng.choice(ids, size=n_val, replace=False) if n_val else np.zeros(0, np.int64)
    is_val = np.isin(table.image_id[rows], val_ids)
    return np.sort(rows[~is_val]), np.sort(rows[is_val])


def calibration_budget(table: TrialTable, train_rows: np.ndarray, minutes: float, cfg: SplitConfig) -> np.ndarray:
    """First chronological training trials that fit in `minutes` of scanning."""
    chrono = table.chronological_order(train_rows)
    if cfg.calibration_unit == "trials":
        n = int(round(minutes * cfg.trials_per_minute))
        return np.sort(chrono[:n])
    if cfg.calibration_unit == "sessions":
        n_sess = max(1, int(round(minutes / cfg.minutes_per_session)))
        sessions = np.unique(table.session[chrono])[:n_sess]
        return np.sort(chrono[np.isin(table.session[chrono], sessions)])
    raise ValueError(f"unknown calibration unit {cfg.calibration_unit}")


def build_splits(tables: dict[int, TrialTable], shared_ids: np.ndarray, cfg: SplitConfig) -> Splits:
    shared_ids = np.asarray(shared_ids, dtype=np.int64)
    if cfg.holdout_subject is not None and cfg.holdout_subject not in tables:
        raise ValueError(f"holdout subject {cfg.holdout_subject} not among loaded subjects {sorted(tables)}")
    subjects: dict[int, dict[str, np.ndarray]] = {}
    for s in sorted(tables):
        t = tables[s]
        rng = np.random.default_rng([cfg.seed, s])
        is_test = np.isin(t.image_id, shared_ids)
        train, val = _split_by_image(t, t.rows[~is_test], cfg.val_images_per_subject, rng)
        subjects[s] = {"train": train, "val": val, "test": np.sort(t.rows[is_test])}

    calibration = {}
    if cfg.holdout_subject is not None:
        h = cfg.holdout_subject
        t = tables[h]
        # Full non-test pool of the holdout subject, in time order (its own val split
        # is not used: the budget is the only data a "new" subject would have).
        pool = np.sort(np.concatenate([subjects[h]["train"], subjects[h]["val"]]))
        for m in cfg.calibration_minutes:
            budget = calibration_budget(t, pool, m, cfg)
            n_img = len(np.unique(t.image_id[budget]))
            rng = np.random.default_rng([cfg.seed, h, int(float(m) * 1000)])
            tr, va = _split_by_image(t, budget, int(round(cfg.calibration_val_fraction * n_img)), rng)
            calibration[_mkey(m)] = {"train": tr, "val": va}

    meta = {
        "name": cfg.name(),
        "seed": cfg.seed,
        "holdout_subject": cfg.holdout_subject,
        "val_images_per_subject": cfg.val_images_per_subject,
        "calibration": {
            "minutes": [float(m) for m in cfg.calibration_minutes],
            "unit": cfg.calibration_unit,
            "trials_per_minute": cfg.trials_per_minute,
            "minutes_per_session": cfg.minutes_per_session,
            "val_fraction": cfg.calibration_val_fraction,
        },
        "fingerprints": {str(s): tables[s].fingerprint() for s in sorted(tables)},
        "n_shared": int(len(shared_ids)),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    splits = Splits(meta=meta, subjects=subjects, calibration=calibration)
    check_no_leakage(splits, tables, shared_ids)
    return splits


# --------------------------------------------------------------------------------------
# Leakage checks
# --------------------------------------------------------------------------------------


def check_no_leakage(splits: Splits, tables: dict[int, TrialTable], shared_ids: np.ndarray) -> None:
    """Raise LeakageError if any shared test image reaches a training/val split, etc."""
    shared = np.asarray(shared_ids, dtype=np.int64)
    errors = []
    for stage, s, part, rows in splits.iter_training_parts():
        leaked = np.intersect1d(tables[s].image_id[rows], shared)
        if len(leaked):
            errors.append(f"{stage} subj{s:02d} {part}: {len(leaked)} shared test images (e.g. {leaked[:5]})")
    for s, d in splits.subjects.items():
        t = tables[s]
        if not np.isin(t.image_id[d["test"]], shared).all():
            errors.append(f"subj{s:02d} test contains non-shared images")
        if len(np.intersect1d(t.image_id[d["train"]], t.image_id[d["val"]])):
            errors.append(f"subj{s:02d}: an image is in both train and val")
        if len(np.intersect1d(d["train"], d["test"])) or len(np.intersect1d(d["val"], d["test"])):
            errors.append(f"subj{s:02d}: a trial row is in both a training split and test")
    for m, d in splits.calibration.items():
        t = tables[splits.holdout_subject]
        if len(np.intersect1d(t.image_id[d["train"]], t.image_id[d["val"]])):
            errors.append(f"stage3[{m}min]: an image is in both calibration train and val")
    h = splits.holdout_subject
    if h is not None:
        for st in ("stage1", "stage2"):
            if h in splits.stage_subjects(st):
                errors.append(f"holdout subject {h} is in {st}")
    if errors:
        raise LeakageError("data leakage detected:\n  " + "\n  ".join(errors))


def verify_fingerprints(splits: Splits, tables: dict[int, TrialTable]) -> None:
    fp = splits.meta.get("fingerprints", {})
    for s, t in tables.items():
        if str(s) in fp and fp[str(s)] != t.fingerprint():
            raise ValueError(f"split file was built for different data of subj{s:02d}; rebuild the splits")


def load_or_build_splits(path: Path, tables: dict[int, TrialTable], shared_ids: np.ndarray,
                         cfg: SplitConfig, rebuild: bool = False) -> Splits:
    """Load the split file if it exists (verifying it), else build and save it."""
    path = Path(path)
    if path.exists() and not rebuild:
        splits = Splits.load(path)
        if set(tables) != set(splits.subjects):
            raise ValueError(f"{path} covers subjects {sorted(splits.subjects)}, data has {sorted(tables)}; "
                             "rebuild the splits")
        if splits.meta.get("holdout_subject") != cfg.holdout_subject:
            raise ValueError(f"{path} has holdout {splits.meta.get('holdout_subject')}, config wants {cfg.holdout_subject}")
        verify_fingerprints(splits, tables)
        check_no_leakage(splits, tables, shared_ids)
        return splits
    splits = build_splits(tables, shared_ids, cfg)
    splits.save(path)
    return splits
