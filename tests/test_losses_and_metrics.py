from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from brainlatent.eval import calibration as cal
from brainlatent.eval import metrics as M
from brainlatent.inference.uncertainty import clip_stats, pixel_stats
from brainlatent.losses import Mix, bidirectional_infonce, retrieval_top1, sample_mix


def test_infonce_low_when_aligned_and_soft_labels_reduce_to_hard():
    torch.manual_seed(0)
    c = torch.randn(16, 32)
    scale = torch.tensor(math.log(1 / 0.07))
    aligned = bidirectional_infonce(c, c, scale)
    random = bidirectional_infonce(torch.randn(16, 32), c, scale)
    assert aligned < 0.1 < random
    hard = bidirectional_infonce(random := torch.randn(16, 32), c, scale)
    soft = bidirectional_infonce(random, c, scale, Mix(torch.arange(16), torch.ones(16)).soft_labels())
    assert torch.allclose(hard, soft, atol=1e-5)


def test_mix_soft_labels_rows_sum_to_one():
    m = sample_mix(8, alpha=0.5, prob=1.0)
    p = m.soft_labels()
    assert torch.allclose(p.sum(1), torch.ones(8))
    x = torch.randn(8, 5)
    assert m.mix(x).shape == x.shape
    m1 = Mix(torch.arange(8), torch.ones(8))
    assert torch.allclose(m1.mix(x), x)


def test_retrieval_top1():
    c = torch.randn(10, 8)
    assert retrieval_top1(c, c) == (1.0, 1.0)


def test_pixel_and_clip_stats():
    s = torch.zeros(4, 3, 5, 5)
    s[1] = 1.0
    mean, var = pixel_stats(s)
    assert torch.allclose(mean, torch.full((3, 5, 5), 0.25)) and torch.allclose(var, torch.full((5, 5), 0.1875))
    e = torch.tensor([[1.0, 0.0], [1.0, 0.1], [0.9, 0.0], [0.0, 1.0]])
    st = clip_stats(e)
    assert st["medoid_idx"] in (0, 1, 2) and st["semantic_unc"] > 0
    same = clip_stats(torch.ones(3, 4))
    assert same["semantic_unc"] == pytest.approx(0.0, abs=1e-6)


def test_two_way_identification_conventions():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(50, 20))
    score, per = M.two_way_identification(real, real + 0.01 * rng.normal(size=real.shape))
    assert score > 0.99 and per.shape == (50,)
    score_rand, _ = M.two_way_identification(real, rng.normal(size=real.shape))
    assert 0.35 < score_rand < 0.65


def test_retrieval_accuracy_and_clip_id():
    rng = np.random.default_rng(0)
    c = rng.normal(size=(40, 16))
    assert M.retrieval_accuracy(c, c, 300, 3) == (1.0, 1.0)  # fewer than 300 items -> all
    acc = M.clip_identification_per_trial(c, c)
    assert np.allclose(acc, 1.0)


def test_pixcorr_and_ssim():
    torch.manual_seed(0)
    gt = torch.rand(3, 3, 64, 64)
    assert np.allclose(M.pixcorr_per_image(gt, gt, size=64), 1.0, atol=1e-5)
    assert np.allclose(M.ssim_per_image(gt, gt, size=64), 1.0, atol=1e-5)
    noisy = (gt + 0.3 * torch.randn_like(gt)).clamp(0, 1)
    assert (M.ssim_per_image(gt, noisy, 64) < 0.9).all()
    assert M.pixcorr_per_image(gt, noisy, 64, gray=True).shape == (3,)


def test_isotonic_fit_monotone_and_exact_on_monotone_data():
    x = np.arange(10.0)
    f = cal.isotonic_fit(x, x * 2, increasing=True)
    assert np.allclose(f(x), x * 2)
    rng = np.random.default_rng(0)
    y = -x + rng.normal(size=10)
    pred = cal.isotonic_fit(x, y, increasing=False)(x)
    assert (np.diff(pred) <= 1e-12).all()


def test_calibration_informative_vs_uninformative_uncertainty():
    rng = np.random.default_rng(0)
    n = 400
    u = rng.uniform(size=n)
    err = u + 0.1 * rng.normal(size=n)
    acc = np.clip(1 - u + 0.05 * rng.normal(size=n), 0, 1)
    good = cal.calibration_report(u, {"err": err}, acc)
    bad = cal.calibration_report(rng.uniform(size=n), {"err": err}, acc)
    assert good["spearman"]["err"][0] > 0.9 and abs(bad["spearman"]["err"][0]) < 0.2
    assert good["coverage"]["err"]["aurc"] < good["coverage"]["err"]["aurc_random"]
    assert good["reliability"]["ece"] < 0.1
    rel = good["reliability"]
    assert rel["count"].sum() == n
