"""Transforms on fMRI betas (per item, [N_s]) and images.

Augmentations are applied per item in the Dataset; batch-level mixup (BiMixCo)
lives with the Stage 2 losses because it also mixes the targets.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class VoxelDropout:
    """Zero a random fraction `p` of voxels (no rescaling: betas are z-scores)."""

    def __init__(self, p: float = 0.1):
        self.p = p

    def __call__(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        if self.p <= 0:
            return x
        return x * (torch.rand(x.shape, generator=generator) >= self.p)


class GaussianNoise:
    def __init__(self, std: float = 0.1):
        self.std = std

    def __call__(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return x + self.std * torch.randn(x.shape, generator=generator) if self.std > 0 else x


class Compose:
    def __init__(self, ts):
        self.ts = [t for t in ts if t is not None]

    def __call__(self, x, generator: torch.Generator | None = None):
        for t in self.ts:
            x = t(x, generator)
        return x


def build_beta_augment(cfg) -> Compose | None:
    """cfg: {voxel_dropout: float, gaussian_noise: float} or None."""
    if not cfg:
        return None
    ts = []
    if cfg.get("voxel_dropout", 0) > 0:
        ts.append(VoxelDropout(float(cfg["voxel_dropout"])))
    if cfg.get("gaussian_noise", 0) > 0:
        ts.append(GaussianNoise(float(cfg["gaussian_noise"])))
    return Compose(ts) if ts else None


def resize_images(x: torch.Tensor, size: int) -> torch.Tensor:
    """[B,3,H,W] in [0,1] -> [B,3,size,size], bicubic with antialiasing, clamped."""
    if x.shape[-2:] == (size, size):
        return x
    return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
