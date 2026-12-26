"""MAE pretraining (Stage 1): masking, lightweight decoder D_psi, voxel-space output.

How "mask 75% of tokens, MSE on masked tokens in voxel space" is made well defined:

The adapter is a dense map, so every token depends on every voxel. Dropping tokens
alone would not hide anything: the visible tokens still carry the masked tokens'
information. We therefore tie tokens to voxels. Voxels are split into T contiguous
groups (voxel order follows the nsdgeneral raster, so groups are spatially coherent
slabs). Masking token t means:
  1. zeroing voxel group t in the adapter's input (hides the information), and
  2. dropping token t from the encoder's input (the MAE efficiency trick).
The decoder sees encoded visible tokens plus mask tokens, and a per-subject grouped
output layer maps decoded token t to voxel group t. The loss is MSE over the voxels
of masked groups only.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from brainlatent.models.adapter import AdapterBank, subject_key
from brainlatent.models.encoder import FMRIEncoder, TransformerStack, _init_weights


def voxel_groups(n_voxels: int, n_tokens: int) -> torch.Tensor:
    """Group index (0..T-1) of each voxel: contiguous, near-equal chunks."""
    return torch.div(torch.arange(n_voxels) * n_tokens, n_voxels, rounding_mode="floor")


class GroupedVoxelHead(nn.Module):
    """Decoded tokens [B,T,dec] -> voxels [B,N]: token t predicts voxel group t."""

    def __init__(self, n_voxels: int, n_tokens: int, dec_dim: int):
        super().__init__()
        self.n_voxels, self.n_tokens = n_voxels, n_tokens
        self.group_size = math.ceil(n_voxels / n_tokens)
        groups = voxel_groups(n_voxels, n_tokens)
        # position of each voxel inside the padded [T, G] layout
        offset = torch.arange(n_voxels) - torch.searchsorted(groups, groups, right=False)
        self.register_buffer("flat_index", groups * self.group_size + offset, persistent=False)
        self.weight = nn.Parameter(torch.randn(n_tokens, dec_dim, self.group_size) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_tokens, self.group_size))

    def forward(self, x):
        out = torch.einsum("btd,tdg->btg", x, self.weight) + self.bias
        return out.flatten(1)[:, self.flat_index]


class MAEDecoder(nn.Module):
    def __init__(self, n_voxels: dict[int, int], n_tokens: int, enc_dim: int, dim: int = 512,
                 depth: int = 4, heads: int = 16, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_tokens = n_tokens
        self.embed = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.stack = TransformerStack(dim, depth, heads, mlp_ratio)
        self.apply(_init_weights)
        self.heads = nn.ModuleDict({subject_key(s): GroupedVoxelHead(n, n_tokens, dim) for s, n in n_voxels.items()})

    def forward(self, feats: torch.Tensor, keep_idx: torch.Tensor, subject: int) -> torch.Tensor:
        B, _, _ = feats.shape
        x = self.embed(feats)
        full = self.mask_token.to(x.dtype).expand(B, self.n_tokens, -1).clone()
        full = full.scatter(1, keep_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]), x)
        y = self.stack(full + self.pos_embed)
        return self.heads[subject_key(subject)](y)


def random_token_mask(batch: int, n_tokens: int, ratio: float, device, generator=None):
    """Returns keep_idx [B, n_keep] (sorted) and a boolean mask [B,T] (True = masked)."""
    n_keep = max(1, int(round(n_tokens * (1 - ratio))))
    noise = torch.rand(batch, n_tokens, device=device, generator=generator)
    keep_idx = noise.argsort(1)[:, :n_keep].sort(1).values
    masked = torch.ones(batch, n_tokens, dtype=torch.bool, device=device)
    masked.scatter_(1, keep_idx, False)
    return keep_idx, masked


class MAEModel(nn.Module):
    """Stage 1 model: adapters + encoder + decoder. State-dict keys `adapters.*` and
    `encoder.*` are shared with `BrainLatentModel`, so Stage 2 loads them directly."""

    def __init__(self, adapters: AdapterBank, encoder: FMRIEncoder, decoder: MAEDecoder, mask_ratio: float = 0.75):
        super().__init__()
        self.adapters, self.encoder, self.decoder = adapters, encoder, decoder
        self.mask_ratio = mask_ratio
        self._groups: dict[int, torch.Tensor] = {}

    def groups(self, subject: int, n_voxels: int, device) -> torch.Tensor:
        g = self._groups.get(subject)
        if g is None or g.device != device:
            g = voxel_groups(n_voxels, self.encoder.n_tokens).to(device)
            self._groups[subject] = g
        return g

    def forward(self, betas: torch.Tensor, subject: int, generator=None) -> dict:
        B, N = betas.shape
        keep_idx, masked_tok = random_token_mask(B, self.encoder.n_tokens, self.mask_ratio, betas.device, generator)
        masked_vox = torch.gather(masked_tok, 1, self.groups(subject, N, betas.device).expand(B, -1))
        tokens = self.adapters(betas * (~masked_vox), subject)
        feats, _ = self.encoder(tokens, keep_idx)
        pred = self.decoder(feats, keep_idx, subject)
        err = (pred.float() - betas.float()) ** 2
        loss = (err * masked_vox).sum() / masked_vox.sum().clamp_min(1)
        return {"loss": loss, "pred": pred, "masked_voxels": masked_vox}
