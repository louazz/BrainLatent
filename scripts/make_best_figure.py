"""Paper figure: the N best reconstructions with ground truth, CLIP medoid, pixel mean and
uncertainty map, as a TikZ grid.

"Best" = highest CLIP (ViT-H/14, the generator's embedding space) cosine similarity between the
medoid reconstruction and the ground-truth image. This is a selection of the best cases and must be
labelled as such in the caption.

    python scripts/make_best_figure.py outputs/lean_subj01/recon/real paper/figures [--n 4]

Writes {out}/best/*.png, {out}/best/selection.csv and the plotted figure
{out}/best_recons.pdf (+ .png preview).
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def plot_grid(best: list[dict], img_dir: Path, out_stem: Path, vmax: float) -> None:
    """Matplotlib grid: rows = trials, columns = ground truth / medoid / mean / uncertainty.
    Saved as vector-wrapped PDF (for LaTeX) and PNG (preview)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from PIL import Image

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    cols = [("gt", "Ground truth"), ("medoid", "Medoid"), ("mean", "Mean"), ("uncertainty", "Uncertainty")]
    n = len(best)
    fig, axes = plt.subplots(n, 4, figsize=(5.6, 1.4 * n + 0.45), squeeze=False,
                             gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for i, t in enumerate(best):
        for j, (kind, title) in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(Image.open(img_dir / f"{i + 1}_{kind}.png"))
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4)
        axes[i, 0].set_ylabel(f"#{t['image_id']}\ncos = {t['clip_cos']:.2f}\n"
                              f"$u_{{\\mathrm{{sem}}}}={t['semantic_unc']:.3f}$\n"
                              f"$u_{{\\mathrm{{pix}}}}={t['pixel_unc']:.3f}$",
                              rotation=0, ha="right", va="center", fontsize=7, labelpad=4)
    pos = axes[-1, 3].get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.035, pos.width, 0.012])
    cb = fig.colorbar(ScalarMappable(Normalize(0, vmax), "inferno"), cax=cax, orientation="horizontal")
    cb.set_ticks([0, vmax]), cb.set_ticklabels(["0", f"$\\geq${vmax:g}"])
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
    cb.set_label("pixel variance", fontsize=6.5, labelpad=1)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode_dir", help="reconstruction mode folder, e.g. outputs/lean_subj01/recon/real")
    ap.add_argument("out_dir", help="paper figures folder")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--vmax", type=float, default=0.05, help="uncertainty colour scale used in uncertainty.png")
    a = ap.parse_args()
    mode_dir, out = Path(a.mode_dir), Path(a.out_dir)

    pred = np.load(mode_dir / "predictions.npz")
    c_gt = {(int(s), int(i)): c for s, i, c in zip(pred["subject"], pred["image_id"], pred["c"])}
    rows = list(csv.DictReader(open(mode_dir / "trials.csv")))
    scored = []
    for r in rows:
        d = mode_dir.parent / r["dir"]
        arr = np.load(d / "arrays.npz")
        key = (int(r["subject"]), int(r["image_id"]))
        scored.append(dict(subject=key[0], image_id=key[1], dir=d,
                           clip_cos=cos(arr["medoid_embed"], c_gt[key]),
                           clip_cos_mean=cos(arr["mean_embed"], c_gt[key]),
                           pixel_unc=float(arr["pixel_unc"]), semantic_unc=float(arr["semantic_unc"])))
    scored.sort(key=lambda t: -t["clip_cos"])
    best = scored[:a.n]
    all_cos = np.array([t["clip_cos"] for t in scored])

    bdir = out / "best"
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True)
    for rank, t in enumerate(best, 1):
        for kind in ("gt", "medoid", "mean", "uncertainty"):
            shutil.copy(t["dir"] / f"{kind}.png", bdir / f"{rank}_{kind}.png")
    with open(bdir / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "subject", "image_id", "clip_cos_medoid", "clip_cos_mean", "pixel_unc", "semantic_unc"])
        for rank, t in enumerate(best, 1):
            w.writerow([rank, t["subject"], t["image_id"], f"{t['clip_cos']:.4f}", f"{t['clip_cos_mean']:.4f}",
                        f"{t['pixel_unc']:.5f}", f"{t['semantic_unc']:.4f}"])

    plot_grid(best, bdir, out / "best_recons", a.vmax)

    print(f"{len(scored)} trials; CLIP cos medoid vs gt: median {np.median(all_cos):.3f}, "
          f"best {all_cos.max():.3f}, worst {all_cos.min():.3f}")
    for rank, t in enumerate(best, 1):
        print(f"  #{rank}: image {t['image_id']}  cos {t['clip_cos']:.3f}  u_sem {t['semantic_unc']:.3f}  "
              f"u_pix {t['pixel_unc']:.4f}")


if __name__ == "__main__":
    main()
