"""Losses for Stage 2/3 alignment.

Semantic: bidirectional InfoNCE between c_hat and c (learnable temperature, the
model's `logit_scale`) + MSE. Low-level: MSE (+ optional L1) between z_hat and z0.

Optional BiMixCo (MindEye): mix fMRI inputs within a batch,
    v'_i = lam_i v_i + (1 - lam_i) v_perm(i),
and use soft contrastive labels (lam_i on i, 1 - lam_i on perm(i)) in both directions.
For the regression terms the targets are mixed with the same coefficients
(our choice; MindEye only used the contrastive term while mixing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def contrastive_logits(pred: torch.Tensor, target: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    scale = logit_scale.clamp(max=math.log(100.0)).exp()
    return scale * F.normalize(pred.float(), dim=-1) @ F.normalize(target.float(), dim=-1).T


def soft_cross_entropy(logits: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    return -(probs * F.log_softmax(logits, -1)).sum(-1).mean()


def bidirectional_infonce(pred, target, logit_scale, soft_labels: torch.Tensor | None = None) -> torch.Tensor:
    """0.5 * (brain->image + image->brain) cross-entropy. soft_labels rows sum to 1."""
    logits = contrastive_logits(pred, target, logit_scale)
    if soft_labels is None:
        labels = torch.arange(len(pred), device=pred.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    p_t = soft_labels.T / soft_labels.T.sum(-1, keepdim=True).clamp_min(1e-8)
    return 0.5 * (soft_cross_entropy(logits, soft_labels) + soft_cross_entropy(logits.T, p_t))


@dataclass
class Mix:
    perm: torch.Tensor  # [B]
    lam: torch.Tensor  # [B], 1 for unmixed rows

    def soft_labels(self) -> torch.Tensor:
        B = len(self.perm)
        p = torch.diag(self.lam)
        p[torch.arange(B), self.perm] += 1 - self.lam
        return p

    def mix(self, x: torch.Tensor) -> torch.Tensor:
        lam = self.lam.view(-1, *([1] * (x.ndim - 1))).to(x.dtype)
        return lam * x + (1 - lam) * x[self.perm]


def sample_mix(batch: int, alpha: float = 0.15, prob: float = 0.5, device="cpu") -> Mix:
    """MindEye-style: each row is mixed with probability `prob`, lam ~ Beta(alpha, alpha)."""
    perm = torch.randperm(batch, device=device)
    lam = torch.distributions.Beta(alpha, alpha).sample((batch,)).to(device)
    lam = torch.where(torch.rand(batch, device=device) < prob, lam, torch.ones_like(lam))
    lam = torch.where(perm == torch.arange(batch, device=device), torch.ones_like(lam), lam)
    return Mix(perm, lam)


class AlignmentLoss:
    """Stage 2/3 objective. Weights come from cfg.loss."""

    def __init__(self, cfg):
        self.w_nce = float(cfg.get("semantic_nce", 1.0))
        self.w_cmse = float(cfg.get("semantic_mse", 1.0))
        self.w_zmse = float(cfg.get("lowlevel_mse", 1.0))
        self.w_zl1 = float(cfg.get("lowlevel_l1", 0.0))
        self.w_prior = float(cfg.get("prior", 1.0))

    def __call__(self, model, out: dict, c: torch.Tensor, z0: torch.Tensor, mix: Mix | None = None):
        if mix is not None:
            c_t, z_t = mix.mix(c), mix.mix(z0)
            soft = mix.soft_labels()
        else:
            c_t, z_t, soft = c, z0, None
        c_hat, z_hat = out["c_hat"].float(), out["z_hat"].float()
        logs = {
            "nce": bidirectional_infonce(c_hat, c, model.logit_scale, soft),
            "c_mse": F.mse_loss(c_hat, c_t.float()),
            "z_mse": F.mse_loss(z_hat, z_t.float()),
        }
        total = self.w_nce * logs["nce"] + self.w_cmse * logs["c_mse"] + self.w_zmse * logs["z_mse"]
        if self.w_zl1 > 0:
            logs["z_l1"] = F.l1_loss(z_hat, z_t.float())
            total = total + self.w_zl1 * logs["z_l1"]
        prior = model.semantic_head.prior
        if prior is not None:
            logs["prior"] = prior.loss(c_t.float(), c_hat.detach())
            total = total + self.w_prior * logs["prior"]
        logs["temperature"] = 1.0 / model.logit_scale.detach().clamp(max=math.log(100.0)).exp()
        logs["loss"] = total
        return total, logs


@torch.no_grad()
def retrieval_top1(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """(brain->image, image->brain) top-1 accuracy by cosine similarity."""
    sim = F.normalize(pred.float(), dim=-1) @ F.normalize(target.float(), dim=-1).T
    labels = torch.arange(len(pred), device=pred.device)
    return (sim.argmax(1) == labels).float().mean().item(), (sim.argmax(0) == labels).float().mean().item()
