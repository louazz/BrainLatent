"""Figures and the Markdown report."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_reliability(rel: dict, path: Path, title: str) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1, label="perfect")
    ax.plot(rel["mean_conf"], rel["mean_acc"], "o-", c="C0", label=f"ECE = {rel['ece']:.3f}")
    ax.set(xlabel="confidence (isotonic map of uncertainty)", ylabel="CLIP 2-way accuracy", title=title,
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_coverage(cov: dict[str, dict], path: Path, title: str) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(cov), figsize=(4 * len(cov), 3.5), squeeze=False)
    for ax, (name, c) in zip(axes[0], cov.items()):
        ax.plot(c["coverage"], c["error"], "-", c="C0", label=f"by uncertainty (AURC {c['aurc']:.3f})")
        ax.plot(c["coverage"], c["oracle"], ":", c="C2", label="oracle")
        ax.plot(c["coverage"], c["random"], "--", c="gray", label="random")
        ax.set(xlabel="coverage (fraction kept)", ylabel=name, title=title)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_examples(rows: list[dict], path: Path, n: int = 6) -> None:
    """Grid: gt | medoid | mean | uncertainty, for the least and most uncertain trials."""
    from PIL import Image

    plt = _plt()
    rows = sorted(rows, key=lambda r: r["semantic_unc"])
    pick = rows[: n // 2] + rows[-(n - n // 2):] if len(rows) > n else rows
    cols = ["gt.png", "medoid.png", "mean.png", "uncertainty.png"]
    fig, axes = plt.subplots(len(pick), 4, figsize=(8, 2 * len(pick)), squeeze=False)
    for i, r in enumerate(pick):
        for j, c in enumerate(cols):
            p = Path(r["abs_dir"]) / c
            ax = axes[i, j]
            if p.exists():
                ax.imshow(Image.open(p))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(c[:-4])
        axes[i, 0].set_ylabel(f"s{r['subject']} #{r['image_id']}\nsem {r['semantic_unc']:.3f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_scaling(minutes: list[float], values: dict[str, list[float]], path: Path, title: str) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(values), figsize=(3.5 * len(values), 3.2), squeeze=False)
    for ax, (name, v) in zip(axes[0], values.items()):
        ax.plot(minutes, v, "o-")
        ax.set(xscale="log", xlabel="calibration data (minutes)", title=name)
        ax.set_xticks(minutes)
        ax.set_xticklabels([f"{m:g}" for m in minutes])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def markdown_table(rows: list[dict], cols: list[str], fmt: str = "{:.4g}") -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body
