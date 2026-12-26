"""Summaries of K reconstructions of one trial.

    pixel mean      mean over samples, [3,H,W]
    pixel variance  per-pixel variance across samples, averaged over channels, [H,W]
    medoid          the sample whose CLIP embedding is closest (cosine) to the mean
                    of the K sample embeddings
    semantic unc.   mean pairwise cosine distance (1 - cos) between sample embeddings
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def pixel_stats(samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """samples [K,3,H,W] in [0,1] -> (mean [3,H,W], variance map [H,W]) (population variance)."""
    samples = samples.float()
    return samples.mean(0), samples.var(0, unbiased=False).mean(0)


def clip_stats(embeds: torch.Tensor) -> dict:
    """embeds [K,D] -> medoid index, semantic uncertainty, mean embedding."""
    e = F.normalize(embeds.float(), dim=-1)
    mean = F.normalize(e.mean(0), dim=-1)
    medoid = int((e @ mean).argmax())
    K = len(e)
    if K < 2:
        sem = 0.0
    else:
        sim = e @ e.T
        iu = torch.triu_indices(K, K, offset=1)
        sem = float((1 - sim[iu[0], iu[1]]).mean())
    return {"medoid_idx": medoid, "semantic_unc": sem, "mean_embed": mean}


def heatmap(values: np.ndarray, vmax: float | None = None, cmap: str = "inferno") -> np.ndarray:
    """[H,W] float -> [H,W,3] uint8 using a matplotlib colormap (vmin 0)."""
    import matplotlib

    vmax = float(values.max()) if vmax is None else float(vmax)
    x = np.clip(values / max(vmax, 1e-12), 0, 1)
    return (matplotlib.colormaps[cmap](x)[..., :3] * 255).astype(np.uint8)


def to_uint8(img: torch.Tensor) -> np.ndarray:
    """[3,H,W] in [0,1] -> [H,W,3] uint8."""
    return (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def save_png(arr: np.ndarray, path, size: int | None = None) -> None:
    """Save a uint8 HxWx3 array; `size` resizes (bicubic) to size x size first."""
    from PIL import Image

    im = Image.fromarray(arr)
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)
    im.save(path)
