"""CPU smoke run of the whole pipeline with --debug (synthetic data, mock diffusion, K=2),
plus exact resume. This is what CI runs."""

from __future__ import annotations

import csv

import pytest
import torch


@pytest.fixture(scope="module")
def run_dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("smoke")
    return {"out": base / "out", "data": base / "data"}


def _common(d):
    return ["--debug", f"output_root={d['out']}", f"data.root={d['data']}"]


def test_full_debug_pipeline(run_dirs):
    from brainlatent.eval import evaluate, scaling
    from brainlatent.inference import reconstruct
    from brainlatent.train import stage1, stage2, stage3

    c = _common(run_dirs)
    out = run_dirs["out"]
    stage1.main(c)
    assert (out / "stage1" / "best.pt").exists() and (out / "stage1" / "config.yaml").exists()
    stage2.main(c)
    ck = torch.load(out / "stage2" / "best.pt", weights_only=False)
    assert ck["meta"]["trained_subjects"] == [1, 2, 5]  # holdout 7 excluded
    assert ck["config"]["run_name"] == "stage2"  # config saved with checkpoint
    reconstruct.main(c)
    for mode in ("real", "shuffled", "noise"):
        md = out / "recon" / mode
        rows = list(csv.DictReader(open(md / "trials.csv")))
        assert len(rows) == 3 * 12  # 3 subjects x 12 shared images (repeats averaged)
        trial = out / "recon" / rows[0]["dir"]
        for f in ("sample_0.png", "sample_1.png", "mean.png", "medoid.png", "uncertainty.png", "arrays.npz"):
            assert (trial / f).exists(), f
    evaluate.main(c)
    res = list(csv.DictReader(open(out / "eval" / "results.csv")))
    metrics = {(r["mode"], r["subject"], r["metric"]) for r in res}
    for m in ("pixcorr", "ssim", "retrieval_image", "retrieval_brain"):
        assert ("real", "mean", m) in metrics
    assert any(r["mode"] == "gap_real_minus_shuffled" for r in res)
    assert (out / "eval" / "report.md").exists() and (out / "eval" / "calibration.json").exists()
    stage3.main(c)
    rows = list(csv.DictReader(open(out / "stage3" / "scaling_quick.csv")))
    assert [float(r["minutes"]) for r in rows] == [2.0, 4.0, 8.0]
    assert [int(r["n_train_trials"]) for r in rows] == sorted(int(r["n_train_trials"]) for r in rows)
    ck3 = torch.load(out / "stage3" / "subj07_8min" / "best.pt", weights_only=False)
    ck2 = torch.load(out / "stage2" / "best.pt", weights_only=False)
    for k, v in ck2["model"].items():  # Stage 3 changed nothing but the new adapter
        assert torch.equal(v, ck3["model"][k]), k
    assert any(k.startswith("adapters.adapters.subj07.") for k in ck3["model"])
    scaling.main(c)
    assert (out / "stage3" / "scaling.md").exists()


def test_resume_is_exact(tmp_path):
    from brainlatent.train import stage2

    data = tmp_path / "data"
    args = ["--debug", f"data.root={data}", "stage2.require_init=false", "stage2.init_from=null",
            "train.max_steps=6", "train.epochs=5"]
    stage2.main(args + [f"output_root={tmp_path / 'a'}"])
    stage2.main(args + [f"output_root={tmp_path / 'b'}", "train.stop_after_steps=3"])
    mid = torch.load(tmp_path / "b" / "stage2" / "last.pt", weights_only=False)
    assert mid["trainer_state"]["step"] == 3
    stage2.main(args + [f"output_root={tmp_path / 'b'}"])  # resumes from last.pt
    a = torch.load(tmp_path / "a" / "stage2" / "last.pt", weights_only=False)
    b = torch.load(tmp_path / "b" / "stage2" / "last.pt", weights_only=False)
    assert b["trainer_state"]["step"] == a["trainer_state"]["step"] == 6
    # Two identical uninterrupted CPU runs already differ by ~1e-5 (multithreaded float
    # reductions), so "exact" means: same losses at every step, weights within that noise.
    for k in a["model"]:
        assert torch.allclose(a["model"][k], b["model"][k], atol=1e-4), k

    def losses(run):
        import json
        recs = [json.loads(line) for line in open(tmp_path / run / "stage2" / "metrics.jsonl")]
        return {r["step"]: round(r["train/loss"], 4) for r in recs if "train/loss" in r}

    assert losses("a") == losses("b")


def test_reconstruct_resumes_and_seeds_are_paired(run_dirs):
    """Re-running skips finished trials; real and control runs share per-trial seeds."""
    import numpy as np

    out = run_dirs["out"]
    real = sorted((out / "recon" / "real").glob("subj*/*/arrays.npz"))[0]
    ctrl = out / "recon" / "shuffled" / real.relative_to(out / "recon" / "real")
    assert np.array_equal(np.load(real)["seeds"], np.load(ctrl)["seeds"])
    mtime = real.stat().st_mtime
    from brainlatent.inference import reconstruct

    reconstruct.main(_common(run_dirs) + ["reconstruct.modes=[real]"])
    assert real.stat().st_mtime == mtime
