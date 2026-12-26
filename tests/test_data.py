from __future__ import annotations

import io
import tarfile

import h5py
import numpy as np
import pytest
import torch

from brainlatent.data.nsd import (NSDTestDataset, NSDTrialDataset, StimulusReader, SubjectBatchSampler, TrialTable,
                                  load_shared1000, load_subjects, prepare_from_mindeye2, zscore_per_session)
from brainlatent.data.transforms import GaussianNoise, VoxelDropout, build_beta_augment
from brainlatent.utils.config import load_config


def test_zscore_per_session():
    rng = np.random.default_rng(0)
    sessions = np.repeat([1, 2, 3], 50)
    x = rng.normal(5, 3, size=(150, 20)) + sessions[:, None] * 10
    z = zscore_per_session(x, sessions)
    for s in (1, 2, 3):
        assert np.allclose(z[sessions == s].mean(0), 0, atol=1e-5)
        assert np.allclose(z[sessions == s].std(0), 1, atol=1e-3)
    assert np.allclose(zscore_per_session(z, sessions), z, atol=1e-3)  # idempotent


def test_subjects_have_different_voxel_counts(debug_data):
    subs = load_subjects(debug_data["processed"], [1, 2, 5, 7])
    counts = {s: sd.n_voxels for s, sd in subs.items()}
    assert len(set(counts.values())) == 4
    with pytest.raises(ValueError, match="expects"):
        load_subjects(debug_data["processed"], [1], expected_voxels={1: 12345})


def test_lazy_and_in_memory_betas_agree(debug_data):
    a = load_subjects(debug_data["processed"], [2], in_memory=True)[2]
    b = load_subjects(debug_data["processed"], [2], in_memory=False)[2]
    rows = np.array([5, 1, 5, 30])
    assert np.allclose(a.betas(rows), b.betas(rows))
    assert np.allclose(a.betas(7), b.betas(7))


def test_subject_batch_sampler():
    item_subject = np.array([1] * 23 + [2] * 10 + [5] * 7)
    smp = SubjectBatchSampler(item_subject, batch_size=4, shuffle=True, seed=0)
    batches = list(smp)
    assert len(batches) == len(smp)
    assert all(len(set(item_subject[b])) == 1 for b in batches)
    assert sorted(i for b in batches for i in b) == list(range(len(item_subject)))
    assert [list(b) for b in smp] == batches  # same epoch -> same order
    smp.set_epoch(1)
    assert list(smp) != batches
    smp_dl = SubjectBatchSampler(item_subject, batch_size=4, drop_last=True)
    assert all(len(b) == 4 for b in smp_dl) and len(list(smp_dl)) == len(smp_dl)


def test_trial_dataset_items(debug_data):
    from brainlatent.data.cache_targets import TargetCache, targets_path

    subs = load_subjects(debug_data["processed"], [1, 2, 5, 7])
    sp = debug_data["splits"]
    ds = NSDTrialDataset(subs, sp.rows("stage2", "train"), TargetCache(targets_path(debug_data["cfg"])))
    item = ds[0]
    assert item["betas"].shape == (subs[item["subject"]].n_voxels,)
    assert item["c"].shape == (32,) and item["z0"].shape == (4, 8, 8)
    assert set(np.unique(ds.item_subject)) == {1, 2, 5}


def test_test_dataset_averages_repeats(debug_data):
    subs = load_subjects(debug_data["processed"], [1, 2])
    rows = debug_data["splits"].rows("test", "test")
    rows = {s: rows[s] for s in (1, 2)}
    avg = NSDTestDataset(subs, rows, mode="average")
    single = NSDTestDataset(subs, rows, mode="single")
    shared = load_shared1000(debug_data["processed"])
    assert len(avg) == 2 * len(shared) and len(single) == sum(len(r) for r in rows.values())
    it = avg[0]
    t = subs[it["subject"]].table
    reps = np.flatnonzero(t.image_id == it["image_id"])
    assert it["n_repeats"] == len(reps) == 3
    assert torch.allclose(it["betas"], torch.from_numpy(subs[it["subject"]].betas(reps).mean(0)), atol=1e-6)


def test_stimulus_reader_formats(tmp_path):
    rng = np.random.default_rng(0)
    hwc = rng.integers(0, 256, size=(10, 8, 8, 3), dtype=np.uint8)
    chw = (hwc.transpose(0, 3, 1, 2) / 255).astype(np.float16)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["imgBrick"] = hwc
        f["images"] = chw
    a = StimulusReader(tmp_path / "a.h5", "imgBrick").get([7, 2, 7])
    b = StimulusReader(tmp_path / "a.h5", "images").get([7, 2, 7])
    assert a.shape == (3, 3, 8, 8)
    assert torch.allclose(a, b, atol=2e-3)
    assert torch.allclose(a[0], torch.from_numpy(hwc[7]).permute(2, 0, 1).float() / 255)


def _npy_bytes(a):
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def build_mini_mindeye2(tmp_path):
    """A miniature copy of the pscotti/mindeyev2 layout (subject 1, 8 trials, 11 voxels)."""
    me2 = tmp_path / "mindeyev2"
    subj, n_vox = 1, 11
    shared_ids = np.array([3, 9])
    mask = np.zeros(73000, bool)
    mask[shared_ids] = True
    me2.mkdir()
    np.save(me2 / "shared1000.npy", mask)
    # 8 trials, global rows 0..7 into the betas file; trial 4 is duplicated across tars
    behav = []
    for g, (img, sess) in enumerate([(3, 1), (5, 1), (6, 1), (9, 2), (5, 2), (3, 2), (6, 3), (7, 3)]):
        b = -np.ones(17, np.float64)
        b[[0, 1, 2, 3, 4, 5, 16]] = [img, subj, sess, 1, g, g, img in shared_ids]
        behav.append(b)
    for split, idx in (("train", [1, 2, 4, 6, 7]), ("new_test", [0, 3, 4, 5])):
        d = me2 / "wds" / "subj01" / split
        d.mkdir(parents=True)
        with tarfile.open(d / "0.tar", "w") as tf:
            for i in idx:
                data = _npy_bytes(behav[i][None])
                ti = tarfile.TarInfo(f"sample{i:09d}.behav.npy")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(8, n_vox)).astype(np.float32)
    with h5py.File(me2 / "betas_all_subj01_fp32_renorm.hdf5", "w") as f:
        f["betas"] = raw
    return me2, raw, shared_ids


def test_prepare_from_mindeye2_format(tmp_path):
    """Run the importer on a miniature copy of the pscotti/mindeyev2 layout."""
    me2, raw, shared_ids = build_mini_mindeye2(tmp_path)
    out = tmp_path / "processed"
    prepare_from_mindeye2(me2, out, [1], zscore=False)
    t = TrialTable.load(out / "subj01" / "trials.csv")
    assert t.image_id.tolist() == [3, 5, 6, 9, 5, 3, 6, 7]
    assert t.shared1000.tolist() == [True, False, False, True, False, True, False, False]
    assert np.array_equal(load_shared1000(out), shared_ids)
    with h5py.File(out / "subj01" / "betas.h5") as f:
        assert np.allclose(f["betas"][:], raw)


def test_augmentations():
    torch.manual_seed(0)
    x = torch.ones(10_000)
    assert 0.15 < (VoxelDropout(0.2)(x) == 0).float().mean() < 0.25
    assert 0.08 < (GaussianNoise(0.1)(x) - x).std() < 0.12
    assert build_beta_augment({"voxel_dropout": 0, "gaussian_noise": 0}) is None


def test_config_overrides_and_bases(tmp_path):
    from tests.conftest import REPO

    cfg = load_config(REPO / "configs/debug_data.yaml", ["splits.seed=5", "data.subjects=[1,2]", "new.key=x"])
    assert cfg.splits.seed == 5 and cfg.data.subjects == [1, 2] and cfg.new.key == "x"
    assert cfg.backend.name == "mock" and cfg.image.resolution == 768  # inherited from data.yaml
