"""Uncertainty calibration analyses.

Uncertainty u (pixel variance or semantic spread) and error e have different units, so:

* Rank agreement: Spearman rho(u, e) for e in {1 - SSIM, CLIP cosine distance to gt}.
  Positive = more uncertain trials are worse (good).
* Reliability / ECE: a per-trial "accuracy" a in [0,1] is the CLIP 2-way identification
  score of the reconstruction. Uncertainty is mapped to a confidence p = f(u) by
  isotonic regression (decreasing in u), cross-fitted over 2 folds so no trial is scored
  by a map fit on itself. Then the reliability diagram plots mean p vs mean a in
  equal-mass bins and ECE = sum_b (n_b / N) |mean a_b - mean p_b|. This measures
  how well u *can* be turned into a calibrated confidence. It is not the calibration of
  raw u, which has no probability scale.
* Error vs coverage: abstain on the most uncertain trials; mean error of the retained
  fraction, with the oracle (sorted by true error) and random baselines and the area
  under the curve (AURC; lower is better).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x compatibility


def isotonic_fit(x: np.ndarray, y: np.ndarray, increasing: bool = True):
    """Pool-adjacent-violators. Returns a predict(x_new) function (step interpolation)."""
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order].astype(float)
    if not increasing:
        ys = -ys
    vals, wts, ends = [], [], []
    for i, v in enumerate(ys):
        vals.append(v)
        wts.append(1.0)
        ends.append(i)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            ends[-2] = ends[-1]
            vals.pop(), wts.pop(), ends.pop()
    fitted = np.empty(len(xs))
    start = 0
    for v, e in zip(vals, ends):
        fitted[start:e + 1] = v
        start = e + 1
    if not increasing:
        fitted = -fitted

    def predict(xn):
        idx = np.clip(np.searchsorted(xs, xn, side="right") - 1, 0, len(xs) - 1)
        return fitted[idx]

    return predict


def crossfit_confidence(u: np.ndarray, acc: np.ndarray, n_folds: int = 2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(u)) % n_folds
    conf = np.empty(len(u))
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        conf[te] = isotonic_fit(u[tr], acc[tr], increasing=False)(u[te])
    return np.clip(conf, 0, 1)


def reliability(conf: np.ndarray, acc: np.ndarray, n_bins: int = 10) -> dict:
    order = np.argsort(conf, kind="mergesort")
    bins = np.array_split(order, n_bins)
    mc = np.array([conf[b].mean() for b in bins if len(b)])
    ma = np.array([acc[b].mean() for b in bins if len(b)])
    n = np.array([len(b) for b in bins if len(b)])
    ece = float((n / n.sum() * np.abs(ma - mc)).sum())
    return {"mean_conf": mc, "mean_acc": ma, "count": n, "ece": ece}


def error_coverage(u: np.ndarray, err: np.ndarray, n_points: int = 20) -> dict:
    cov = np.linspace(1 / n_points, 1, n_points)
    n = len(u)

    def curve(order):
        cs = np.cumsum(err[order]) / np.arange(1, n + 1)
        return np.array([cs[max(int(round(c * n)) - 1, 0)] for c in cov])

    by_u = curve(np.argsort(u, kind="mergesort"))
    oracle = curve(np.argsort(err, kind="mergesort"))
    rand = np.full_like(cov, err.mean())
    return {"coverage": cov, "error": by_u, "oracle": oracle, "random": rand,
            "aurc": float(_trapz(by_u, cov)), "aurc_oracle": float(_trapz(oracle, cov)),
            "aurc_random": float(_trapz(rand, cov))}


def spearman(u: np.ndarray, err: np.ndarray) -> tuple[float, float]:
    if len(u) < 3 or np.std(u) == 0 or np.std(err) == 0:
        return float("nan"), float("nan")
    r = spearmanr(u, err)
    return float(r.statistic), float(r.pvalue)


def calibration_report(u: np.ndarray, errors: dict[str, np.ndarray], acc: np.ndarray, n_bins: int = 10,
                       seed: int = 0) -> dict:
    out = {"spearman": {}, "coverage": {}}
    for name, e in errors.items():
        out["spearman"][name] = spearman(u, e)
        out["coverage"][name] = error_coverage(u, e)
    conf = crossfit_confidence(u, acc, seed=seed)
    out["reliability"] = reliability(conf, acc, n_bins)
    return out
