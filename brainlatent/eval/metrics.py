"""Standard NSD reconstruction metrics, following the MindEye2 evaluation code.

Conventions (MindEye2 `final_evaluations`; differences from the prompt are noted):
  PixCorr   images resized to 425x425 (bilinear), Pearson r over the flattened RGB
            pixels of each (gt, recon) pair, averaged. MindEye2 uses RGB, not
            grayscale; `pixcorr_gray: true` switches to grayscale.
  SSIM      rgb2gray at 425x425, skimage SSIM with gaussian_weights=True, sigma=1.5,
            use_sample_covariance=False, data_range=1.0, averaged.
  2-way ID  AlexNet features.4 ("Alex(2)") and features.11 ("Alex(5)"), InceptionV3
            avgpool, CLIP ViT-L/14 image features. Feature correlation matrix between
            gt and recon; score = fraction of distractors whose correlation is lower
            than the matching pair (MindEye2 `two_way_identification`). Chance = 50%.
  EffNet-B1, SwAV   MindEye2 reports these as mean *correlation distance* between gt and
            recon features (lower is better), not 2-way identification. We do the same.
  Retrieval c_hat vs c, cosine similarity, top-1 among 300 random test items, averaged
            over 30 draws; image retrieval (brain -> image) and brain retrieval
            (image -> brain). Subjects with < 300 test items use all of them.
CLIP ViT-L/14 is loaded through `transformers` (openai/clip-vit-large-patch14: the same
weights as OpenAI's `clip` package used by MindEye2).
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


# --------------------------------------------------------------------------------------
# Low-level
# --------------------------------------------------------------------------------------


def resize(x: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    if x.shape[-2:] == (size, size):
        return x
    return F.interpolate(x, size=(size, size), mode=mode, align_corners=False, antialias=True).clamp(0, 1)


def to_gray(x: torch.Tensor) -> torch.Tensor:
    """[N,3,H,W] -> [N,H,W] with skimage's rgb2gray weights."""
    w = torch.tensor([0.2125, 0.7154, 0.0721], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x * w).sum(1)


def pixcorr_per_image(gt: torch.Tensor, rec: torch.Tensor, size: int = 425, gray: bool = False) -> np.ndarray:
    g, r = resize(gt.float(), size), resize(rec.float(), size)
    if gray:
        g, r = to_gray(g), to_gray(r)
    g, r = g.flatten(1), r.flatten(1)
    g = g - g.mean(1, keepdim=True)
    r = r - r.mean(1, keepdim=True)
    return ((g * r).sum(1) / (g.norm(dim=1) * r.norm(dim=1)).clamp_min(1e-12)).cpu().numpy()


def ssim_per_image(gt: torch.Tensor, rec: torch.Tensor, size: int = 425) -> np.ndarray:
    from skimage.metrics import structural_similarity

    g = to_gray(resize(gt.float(), size)).cpu().numpy()
    r = to_gray(resize(rec.float(), size)).cpu().numpy()
    return np.array([structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                                           data_range=1.0) for a, b in zip(g, r)])


# --------------------------------------------------------------------------------------
# Feature models
# --------------------------------------------------------------------------------------


def _norm(x, mean, std):
    return (x - torch.tensor(mean, device=x.device).view(1, 3, 1, 1)) / torch.tensor(std, device=x.device).view(1, 3, 1, 1)


def _resize_crop(x, resize_to: int, crop: int, mode="bilinear"):
    import torchvision.transforms.functional as TF

    x = F.interpolate(x, size=(resize_to, resize_to), mode=mode, align_corners=False, antialias=True)
    return TF.center_crop(x, [crop, crop])


class FeatureModel:
    """name, metric ('2way' | 'distance'), and a batch feature function on [N,3,H,W] in [0,1]."""

    def __init__(self, name: str, metric: str, fn: Callable[[torch.Tensor], torch.Tensor]):
        self.name, self.metric, self.fn = name, metric, fn

    @torch.no_grad()
    def features(self, images: torch.Tensor, batch_size: int, device) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            out.append(self.fn(images[i:i + batch_size].to(device).float()).flatten(1).float().cpu())
        return torch.cat(out).numpy()


def build_feature_model(name: str, device) -> FeatureModel:
    import torchvision.models as tvm
    from torchvision.models.feature_extraction import create_feature_extractor

    if name in ("alexnet2", "alexnet5"):
        node = {"alexnet2": "features.4", "alexnet5": "features.11"}[name]
        m = create_feature_extractor(tvm.alexnet(weights=tvm.AlexNet_Weights.IMAGENET1K_V1), [node]).to(device).eval()
        return FeatureModel(name, "2way",
                            lambda x: m(_norm(_resize_crop(x, 256, 224), IMAGENET_MEAN, IMAGENET_STD))[node])
    if name == "inception":
        m = create_feature_extractor(tvm.inception_v3(weights=tvm.Inception_V3_Weights.DEFAULT),
                                     ["avgpool"]).to(device).eval()
        return FeatureModel(name, "2way",
                            lambda x: m(_norm(_resize_crop(x, 342, 299), IMAGENET_MEAN, IMAGENET_STD))["avgpool"])
    if name == "clip_vitl14":
        from transformers import CLIPModel

        m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
        return FeatureModel(name, "2way", lambda x: m.get_image_features(
            pixel_values=_norm(_resize_crop(x, 224, 224, "bicubic"), CLIP_MEAN, CLIP_STD)))
    if name == "effnet_b1":
        m = create_feature_extractor(tvm.efficientnet_b1(weights=tvm.EfficientNet_B1_Weights.DEFAULT),
                                     ["avgpool"]).to(device).eval()
        return FeatureModel(name, "distance",
                            lambda x: m(_norm(_resize_crop(x, 255, 240), IMAGENET_MEAN, IMAGENET_STD))["avgpool"])
    if name == "swav":
        r50 = torch.hub.load("facebookresearch/swav:main", "resnet50")
        m = create_feature_extractor(r50, ["avgpool"]).to(device).eval()
        return FeatureModel(name, "distance",
                            lambda x: m(_norm(_resize_crop(x, 224, 224), IMAGENET_MEAN, IMAGENET_STD))["avgpool"])
    if name == "mock":  # fixed random projection, for tests / --debug
        g = torch.Generator().manual_seed(0)
        W = torch.randn(3 * 16 * 16, 64, generator=g).to(device)
        return FeatureModel(name, "2way", lambda x: F.interpolate(x, size=(16, 16), mode="area").flatten(1) @ W)
    raise ValueError(f"unknown feature model '{name}'")


# --------------------------------------------------------------------------------------
# Identification / distance / retrieval
# --------------------------------------------------------------------------------------


def two_way_identification(real: np.ndarray, pred: np.ndarray) -> tuple[float, np.ndarray]:
    """MindEye2 convention. Returns (mean score, per-recon score)."""
    n = len(real)
    r = np.corrcoef(real, pred)[:n, n:]  # r[i, j] = corr(real_i, pred_j)
    congruent = np.diag(r)
    success = r < congruent  # r[i, j] < r[j, j]: distractor i loses against pred j's true pair
    per = success.sum(0) / (n - 1)
    return float(per.mean()), per


def correlation_distance(real: np.ndarray, pred: np.ndarray) -> np.ndarray:
    a = real - real.mean(1, keepdims=True)
    b = pred - pred.mean(1, keepdims=True)
    return 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def retrieval_accuracy(c_hat: np.ndarray, c: np.ndarray, n_candidates: int = 300, n_draws: int = 30,
                       seed: int = 0) -> tuple[float, float]:
    """(image retrieval brain->image, brain retrieval image->brain) top-1, averaged over draws."""
    p = c_hat / np.linalg.norm(c_hat, axis=1, keepdims=True)
    t = c / np.linalg.norm(c, axis=1, keepdims=True)
    n = len(p)
    k = min(n_candidates, n)
    rng = np.random.default_rng(seed)
    fwd, bwd = [], []
    for _ in range(n_draws):
        idx = rng.choice(n, size=k, replace=False)
        sim = p[idx] @ t[idx].T
        fwd.append((sim.argmax(1) == np.arange(k)).mean())
        bwd.append((sim.argmax(0) == np.arange(k)).mean())
    return float(np.mean(fwd)), float(np.mean(bwd))


def clip_identification_per_trial(recon_embed: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Per-trial 2-way score in the generator's CLIP space: fraction of other test images j
    with cos(recon_i, c_j) < cos(recon_i, c_i). Used as the per-trial 'accuracy' for
    calibration."""
    p = recon_embed / np.linalg.norm(recon_embed, axis=1, keepdims=True)
    t = c / np.linalg.norm(c, axis=1, keepdims=True)
    sim = p @ t.T
    n = len(p)
    return ((sim < np.diag(sim)[:, None]).sum(1)) / max(n - 1, 1)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1 - (a * b).sum(1)
