"""No shared test image may reach any training or validation split, for any stage."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from brainlatent.data.nsd import TrialTable, load_shared1000, subject_dir
from brainlatent.data.splits import (LeakageError, SplitConfig, Splits, build_splits, check_no_leakage,
                                     load_or_build_splits)

REPO = Path(__file__).resolve().parents[1]


def _tables(processed, subjects=(1, 2, 5, 7)):
    return {s: TrialTable.load(subject_dir(processed, s) / "trials.csv") for s in subjects}


@pytest.mark.parametrize("holdout", [None, 7, 1])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_shared_image_in_any_training_split(debug_data, holdout, seed):
    tables = _tables(debug_data["processed"])
    shared = load_shared1000(debug_data["processed"])
    sp = build_splits(tables, shared, SplitConfig(seed=seed, val_images_per_subject=5, holdout_subject=holdout,
                                                  calibration_minutes=(2, 4, 8)))
    n_checked = 0
    for stage in ("stage1", "stage2"):
        for part in ("train", "val"):
            for s, rows in sp.rows(stage, part).items():
                assert not np.isin(tables[s].image_id[rows], shared).any(), (stage, part, s)
                n_checked += 1
    if holdout is not None:
        for m in (2, 4, 8):
            for part in ("train", "val"):
                rows = sp.rows("stage3", part, minutes=m)[holdout]
                assert len(rows) > 0
                assert not np.isin(tables[holdout].image_id[rows], shared).any()
    assert n_checked > 0
    # and every shared-image trial is in test
    for s, t in tables.items():
        assert np.array_equal(np.sort(sp.subjects[s]["test"]), np.flatnonzero(np.isin(t.image_id, shared)))


def test_leakage_check_detects_injected_test_trial(debug_data):
    tables = _tables(debug_data["processed"])
    shared = load_shared1000(debug_data["processed"])
    sp = build_splits(tables, shared, SplitConfig(val_images_per_subject=5))
    bad = dataclasses.replace(sp, subjects={s: dict(d) for s, d in sp.subjects.items()})
    bad.subjects[2]["train"] = np.append(bad.subjects[2]["train"], bad.subjects[2]["test"][0])
    with pytest.raises(LeakageError, match="shared test images"):
        check_no_leakage(bad, tables, shared)


def test_leakage_check_detects_holdout_in_stage1(debug_data):
    tables = _tables(debug_data["processed"])
    shared = load_shared1000(debug_data["processed"])
    sp = build_splits(tables, shared, SplitConfig(val_images_per_subject=5, holdout_subject=7,
                                                  calibration_minutes=(4,)))
    assert 7 not in sp.stage_subjects("stage1") and 7 not in sp.stage_subjects("stage2")
    assert sp.stage_subjects("stage3") == [7]
    sp.stage_subjects = lambda stage: [1, 2, 5, 7]  # simulate a bug in the stage views
    with pytest.raises(LeakageError, match="holdout"):
        check_no_leakage(sp, tables, shared)


def test_train_val_disjoint_by_image(debug_data):
    sp, tables = debug_data["splits"], _tables(debug_data["processed"])
    for s, d in sp.subjects.items():
        assert len(d["val"]) > 0
        assert not np.intersect1d(tables[s].image_id[d["train"]], tables[s].image_id[d["val"]]).size
        allrows = np.concatenate([d["train"], d["val"], d["test"]])
        assert np.array_equal(np.sort(allrows), np.arange(len(tables[s])))  # a partition


def test_splits_deterministic_and_roundtrip(debug_data, tmp_path):
    tables = _tables(debug_data["processed"])
    shared = load_shared1000(debug_data["processed"])
    cfg = SplitConfig(seed=3, val_images_per_subject=5, holdout_subject=7, calibration_minutes=(2, 8))
    a, b = build_splits(tables, shared, cfg), build_splits(tables, shared, cfg)
    p = tmp_path / "s.json"
    a.save(p)
    c = Splits.load(p)
    for x in (b, c):
        for s in a.subjects:
            for k in a.subjects[s]:
                assert np.array_equal(a.subjects[s][k], x.subjects[s][k])
        for m in a.calibration:
            for k in ("train", "val"):
                assert np.array_equal(a.calibration[m][k], x.calibration[m][k])
    other = build_splits(tables, shared, dataclasses.replace(cfg, seed=4))
    assert any(not np.array_equal(a.subjects[s]["val"], other.subjects[s]["val"]) for s in a.subjects)


def test_load_rejects_stale_split_file(debug_data, tmp_path):
    tables = _tables(debug_data["processed"])
    shared = load_shared1000(debug_data["processed"])
    cfg = SplitConfig(val_images_per_subject=5)
    p = tmp_path / "s.json"
    load_or_build_splits(p, tables, shared, cfg)
    t1 = tables[1]
    tables[1] = TrialTable(t1.image_id[::-1].copy(), t1.session, t1.run, t1.trial, t1.shared1000[::-1].copy())
    with pytest.raises(ValueError, match="different data"):
        load_or_build_splits(p, tables, shared, cfg)


def test_calibration_budgets_are_chronological_and_nested(debug_data):
    sp, tables = debug_data["splits"], _tables(debug_data["processed"])
    h = sp.holdout_subject
    t = tables[h]
    prev = np.zeros(0, np.int64)
    for m in sorted(sp.calibration, key=float):
        rows = np.concatenate([sp.calibration[m]["train"], sp.calibration[m]["val"]])
        assert len(rows) == round(float(m) * sp.meta["calibration"]["trials_per_minute"])
        assert np.isin(prev, rows).all()  # bigger budgets contain smaller ones
        # budget = earliest non-test trials
        pool = t.chronological_order(np.concatenate([sp.subjects[h]["train"], sp.subjects[h]["val"]]))
        assert set(rows.tolist()) == set(pool[:len(rows)].tolist())
        prev = rows


def test_session_unit_budget(debug_data):
    tables = _tables(debug_data["processed"])
    shared = load_shared1000(debug_data["processed"])
    sp = build_splits(tables, shared, SplitConfig(val_images_per_subject=5, holdout_subject=7,
                                                  calibration_minutes=(60, 120), calibration_unit="sessions"))
    t = tables[7]
    for m, n_sess in (("60", 1), ("120", 2)):
        rows = np.concatenate([sp.calibration[m]["train"], sp.calibration[m]["val"]])
        assert set(np.unique(t.session[rows]).tolist()) == set(range(1, n_sess + 1))


def test_real_split_files_have_no_leakage():
    """Checks any split files built from the real data (skipped when absent)."""
    from brainlatent.data.prepare import splits_path
    from brainlatent.utils.config import load_config

    cfg = load_config(REPO / "configs/data.yaml", [f"data.root={REPO / 'data'}"])
    processed = REPO / "data" / cfg.data.processed_dir
    files = sorted(splits_path(cfg).parent.glob("*.json"))
    if not files or not (processed / "shared1000.npy").exists():
        pytest.skip("real NSD data not prepared")
    shared = load_shared1000(processed)
    for f in files:
        sp = Splits.load(f)
        check_no_leakage(sp, _tables(processed, sp.all_subjects), shared)
