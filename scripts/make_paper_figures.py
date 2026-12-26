"""Plotted paper figures from a run's logs and evaluation (matplotlib -> PDF + PNG preview).

    python scripts/make_paper_figures.py OUTPUT_ROOT EVAL_DIR paper/figures

  training_curves.pdf   Stage 2 validation CLIP cosine, retrieval, latent MSE, temperature and
                        loss against step, with the val/loss- and val/cosine-selected checkpoints.
  calibration.pdf       reliability (cross-fitted isotonic) and error-coverage for u_pix / u_sem,
                        recomputed from EVAL_DIR/per_trial.csv with brainlatent.eval.calibration.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from brainlatent.eval import calibration as cal  # noqa: E402

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.3, "legend.frameon": False})
BLUE, ORANGE, GREY, GREEN = "#2a5c9a", "#d9822b", "#8c8c8c", "#3d8c40"


def save(fig, stem: Path) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def training_curves(stage_dir: Path, out: Path) -> None:
    val = [r for r in map(json.loads, open(stage_dir / "metrics.jsonl")) if "val/c_cosine" in r]
    step = np.array([r["step"] for r in val]) / 1000
    g = lambda k: np.array([r[k] for r in val])  # noqa: E731
    i_loss, i_cos = int(np.argmin(g("val/loss"))), int(np.argmax(g("val/c_cosine")))
    panels = [("val/c_cosine", "CLIP cosine $\\uparrow$", BLUE),
              ("val/retrieval_fwd", "retrieval top-1 $\\uparrow$", BLUE),
              ("val/z_mse", "latent MSE $\\downarrow$", BLUE),
              ("val/loss", "val loss", ORANGE),
              ("val/temperature", "temperature $\\tau$", ORANGE)]
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.55), gridspec_kw=dict(wspace=0.55))
    for ax, (k, title, col) in zip(axes, panels):
        ax.plot(step, g(k), color=col)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlabel("step (k)", fontsize=7)
        ax.tick_params(labelsize=6.5, length=2)
        for i, c, ls in ((i_loss, GREY, "--"), (i_cos, GREEN, ":")):
            ax.axvline(step[i], color=c, ls=ls, lw=0.9)
    axes[0].plot([], [], color=GREY, ls="--", lw=0.9, label="selected by val loss")
    axes[0].plot([], [], color=GREEN, ls=":", lw=0.9, label="selected by val cosine")
    fig.legend(loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.13))
    save(fig, out / "training_curves")


def calibration_fig(per_trial: Path, out: Path, n_bins: int = 10) -> None:
    rows = [r for r in csv.DictReader(open(per_trial)) if r["mode"] == "real"]
    f = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    acc = f("clip_acc")
    unc = [("pixel_unc", r"$u_{\mathrm{pix}}$", "one_minus_ssim", r"$1-$SSIM"),
           ("semantic_unc", r"$u_{\mathrm{sem}}$", "clip_err", "CLIP distance")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75), gridspec_kw=dict(wspace=0.6))
    for j, (uk, ul, ek, el) in enumerate(unc):
        u = f(uk)
        conf = cal.crossfit_confidence(u, acc, seed=0)
        rel = cal.reliability(conf, acc, n_bins)
        ax = axes[2 * j]
        lo = min(rel["mean_conf"].min(), rel["mean_acc"].min()) - 0.01
        ax.plot([lo, 1], [lo, 1], color=GREY, lw=0.8, ls="--")
        ax.plot(rel["mean_conf"], rel["mean_acc"], "o", color=BLUE, ms=3)
        ax.set_xlim(lo, 1), ax.set_ylim(lo, 1)
        ax.set_title(f"reliability, {ul}\nECE {rel['ece']:.3f}", fontsize=7.5, pad=3)
        ax.set_xlabel("confidence", fontsize=7), ax.set_ylabel("CLIP 2-way acc.", fontsize=7)
        ec = cal.error_coverage(u, f(ek))
        ax = axes[2 * j + 1]
        ax.plot(ec["coverage"], ec["error"], color=BLUE, label=f"by {ul}")
        ax.plot(ec["coverage"], ec["oracle"], color=GREEN, ls=":", label="oracle")
        ax.plot(ec["coverage"], ec["random"], color=GREY, ls="--", label="random")
        ax.set_title(f"error vs coverage\n{el} by {ul}", fontsize=7.5, pad=3)
        ax.set_xlabel("coverage", fontsize=7), ax.set_ylabel(el, fontsize=7)
        ax.legend(fontsize=6, loc="lower right", handlelength=1.6)
    for ax in axes:
        ax.tick_params(labelsize=6.5, length=2)
    save(fig, out / "calibration")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output_root")
    ap.add_argument("eval_dir", help="relative to output_root, e.g. eval or eval_partial")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    root, out = Path(a.output_root), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    training_curves(root / "stage2", out)
    calibration_fig(root / a.eval_dir / "per_trial.csv", out)
    print(f"wrote {out}/training_curves.pdf and {out}/calibration.pdf")


if __name__ == "__main__":
    main()
