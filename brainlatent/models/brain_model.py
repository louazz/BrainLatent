"""Assembled models and builders.

    fMRI v_s --A_s--> tokens --E_phi--> (feats, h) --SemanticHead--> c_hat
                                              \\------LowLevelHead--> z0_hat

State-dict prefixes are stable across stages: `adapters.*`, `encoder.*` (Stage 1 and 2),
`decoder.*` (Stage 1 only), `semantic_head.*`, `lowlevel_head.*`, `logit_scale` (Stage 2+).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from brainlatent.models.adapter import AdapterBank
from brainlatent.models.encoder import FMRIEncoder
from brainlatent.models.heads import LowLevelHead, SemanticHead
from brainlatent.models.mae_decoder import MAEDecoder, MAEModel


class BrainLatentModel(nn.Module):
    def __init__(self, adapters: AdapterBank, encoder: FMRIEncoder, semantic_head: SemanticHead,
                 lowlevel_head: LowLevelHead, init_temperature: float = 0.07):
        super().__init__()
        self.adapters, self.encoder = adapters, encoder
        self.semantic_head, self.lowlevel_head = semantic_head, lowlevel_head
        # learnable InfoNCE temperature (CLIP-style log inverse temperature)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temperature)))
        # Stage 3: keep fully frozen sub-networks in eval mode (no dropout / drop-path)
        self.frozen_in_eval = False

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.frozen_in_eval:
            for child in (self.encoder, self.semantic_head, self.lowlevel_head):
                if not any(p.requires_grad for p in child.parameters()):
                    child.eval()
        return self

    def forward(self, betas: torch.Tensor, subject: int) -> dict:
        feats, h = self.encoder(self.adapters(betas, subject))
        return {"c_hat": self.semantic_head(feats, h), "z_hat": self.lowlevel_head(feats), "h": h}

    @torch.no_grad()
    def predict(self, betas: torch.Tensor, subject: int, prior_steps: int = 20,
                generator: torch.Generator | None = None) -> dict:
        """Inference outputs; uses the diffusion prior for c_hat if the head has one."""
        out = self.forward(betas, subject)
        if self.semantic_head.prior is not None:
            out["c_backbone"] = out["c_hat"]
            out["c_hat"] = self.semantic_head.prior.sample(out["c_hat"].float(), prior_steps, generator)
        return out


def _adapters(m, n_voxels):
    a = m.adapter
    return AdapterBank(n_voxels, m.n_tokens, m.dim, rank=a.get("rank"), dropout=a.get("dropout", 0.0),
                       shared_up=a.get("shared_up", False))


def _encoder(m):
    e = m.encoder
    return FMRIEncoder(m.n_tokens, m.dim, e.depth, e.heads, e.get("mlp_ratio", 4.0), e.get("dropout", 0.0),
                       e.get("drop_path", 0.0), e.get("grad_checkpointing", False))


def build_mae_model(m, n_voxels: dict[int, int]) -> MAEModel:
    d = m.mae_decoder
    dec = MAEDecoder(n_voxels, m.n_tokens, m.dim, d.dim, d.depth, d.heads, d.get("mlp_ratio", 4.0))
    return MAEModel(_adapters(m, n_voxels), _encoder(m), dec, mask_ratio=d.get("mask_ratio", 0.75))


def build_brain_model(m, n_voxels: dict[int, int], clip_dim: int, latent_shape) -> BrainLatentModel:
    s, l = m.semantic_head, m.lowlevel_head
    sem = SemanticHead(m.dim, clip_dim, s.hidden, s.n_blocks, s.get("dropout", 0.1), s.get("input", "tokens"),
                       s.get("heads", 8), s.get("diffusion_prior"))
    low = LowLevelHead(m.n_tokens, m.dim, tuple(latent_shape), l.base_grid, l.base_channels,
                       l.get("min_channels", 64), l.get("n_res", 1), l.get("dropout", 0.0))
    return BrainLatentModel(_adapters(m, n_voxels), _encoder(m), sem, low, m.get("init_temperature", 0.07))


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
