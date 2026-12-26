"""Prediction heads: SemanticHead (-> CLIP image embedding c) and LowLevelHead (-> VAE latent z0).

Conditioning format: Stable unCLIP 2.1 takes ONE pooled 1024-d CLIP ViT-H/14
`image_embeds` vector per image (see generator_backend.py), so SemanticHead outputs a
single [B, clip_dim] vector, not a token sequence.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim))

    def forward(self, x):
        return x + self.net(x)


class AttentionPool(nn.Module):
    """Learned-query cross-attention pooling of tokens [B,T,d] -> [B,d]."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens):
        q = self.query.expand(tokens.shape[0], -1, -1)
        out, _ = self.attn(q, tokens, tokens, need_weights=False)
        return self.norm(out[:, 0])


# --------------------------------------------------------------------------------------
# Optional diffusion prior (MindEye-style), default off
# --------------------------------------------------------------------------------------


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], -1)


class DiffusionPrior(nn.Module):
    """Small conditional diffusion model p(c | e) in CLIP space.

    `e` is the backbone's regression output; the prior learns to sample a target
    embedding that is "on the CLIP manifold". x0-prediction, cosine schedule, DDIM
    sampling. Targets are standardised by a scalar `c_std` buffer set from the data.
    """

    def __init__(self, clip_dim: int, hidden: int = 2048, n_blocks: int = 4, timesteps: int = 100):
        super().__init__()
        self.T = timesteps
        s = 0.008
        steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
        abar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = (abar / abar[0]).clamp(1e-5, 1.0)
        self.register_buffer("alpha_bar", abar[1:].float())  # alpha_bar[t] for t = 0..T-1
        self.register_buffer("c_std", torch.ones(()))
        self.inp = nn.Linear(2 * clip_dim, hidden)
        self.t_emb = nn.Sequential(nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden, hidden * 2) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, clip_dim))
        self.clip_dim = clip_dim

    def predict_x0(self, x_t, t, e):
        h = self.inp(torch.cat([x_t, e / self.c_std], -1))
        h = h + self.t_emb(timestep_embedding(t, 256))
        return self.out(self.blocks(h))

    def loss(self, c: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        x0 = c / self.c_std
        t = torch.randint(0, self.T, (c.shape[0],), device=c.device)
        ab = self.alpha_bar[t][:, None]
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn_like(x0)
        return F.mse_loss(self.predict_x0(x_t, t, e), x0)

    @torch.no_grad()
    def sample(self, e: torch.Tensor, steps: int = 20, generator: torch.Generator | None = None) -> torch.Tensor:
        x = torch.randn(e.shape, generator=generator, device=e.device, dtype=e.dtype) if generator is not None \
            else torch.randn_like(e)
        ts = torch.linspace(self.T - 1, 0, steps, device=e.device).round().long()
        for i, t in enumerate(ts):
            tt = t.expand(e.shape[0])
            x0 = self.predict_x0(x, tt, e)
            ab = self.alpha_bar[t]
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            ab_prev = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=e.device)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps  # DDIM, eta = 0
        return x * self.c_std


# --------------------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------------------


class SemanticHead(nn.Module):
    """Encoder output -> CLIP image embedding [B, clip_dim].

    input="tokens": attention-pool the token features (default); input="pooled": use h.
    Residual MLP. With `diffusion_prior.enabled`, the MLP output e is refined by a
    conditional diffusion prior at inference (see DiffusionPrior).
    """

    def __init__(self, dim: int, clip_dim: int, hidden: int = 2048, n_blocks: int = 4, dropout: float = 0.1,
                 input: str = "tokens", heads: int = 8, diffusion_prior: dict | None = None):
        super().__init__()
        if input not in ("tokens", "pooled"):
            raise ValueError(input)
        self.input = input
        self.pool = AttentionPool(dim, heads) if input == "tokens" else nn.Identity()
        self.proj_in = nn.Linear(dim, hidden)
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden, hidden * 2, dropout) for _ in range(n_blocks)])
        self.proj_out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, clip_dim))
        dp = dict(diffusion_prior or {})
        self.prior = DiffusionPrior(clip_dim, **{k: v for k, v in dp.items() if k != "enabled"}) \
            if dp.get("enabled") else None

    def forward(self, feats: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        x = self.pool(feats) if self.input == "tokens" else pooled
        return self.proj_out(self.blocks(self.proj_in(x)))


class ResConvBlock(nn.Module):
    def __init__(self, ch: int, groups: int = 32):
        super().__init__()
        g = math.gcd(groups, ch)
        self.net = nn.Sequential(nn.GroupNorm(g, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
                                 nn.GroupNorm(g, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class LowLevelHead(nn.Module):
    """Token features [B,T,d] -> VAE latent [B,C,H,W].

    1. Separable MLP projection to a small grid: tokens are mixed along the token axis
       (T -> g*g positions) and the channel axis (d -> base_channels). This costs
       T*g^2 + d*C parameters instead of T*d*g^2*C for a dense layer.
    2. A residual MLP over channels at each grid position.
    3. A conv decoder that upsamples by 2 until the latent size (e.g. 12 -> 24 -> 48 -> 96).
    """

    def __init__(self, n_tokens: int, dim: int, latent_shape: tuple[int, int, int], base_grid: int = 12,
                 base_channels: int = 256, min_channels: int = 64, n_res: int = 1, dropout: float = 0.0):
        super().__init__()
        C, H, W = latent_shape
        if H != W or H % base_grid or (H // base_grid) & (H // base_grid - 1):
            raise ValueError(f"latent size {H} must be base_grid ({base_grid}) times a power of 2")
        self.g, self.latent_shape = base_grid, tuple(latent_shape)
        n_up = int(math.log2(H // base_grid))
        self.token_mix = nn.Linear(n_tokens, base_grid * base_grid)
        self.chan = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, base_channels))
        self.mlp = ResMLPBlock(base_channels, base_channels * 2, dropout)
        layers, ch = [], base_channels
        for _ in range(n_res):
            layers.append(ResConvBlock(ch))
        for _ in range(n_up):
            nxt = max(ch // 2, min_channels)
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, nxt, 3, padding=1)]
            layers += [ResConvBlock(nxt) for _ in range(n_res)]
            ch = nxt
        layers += [nn.GroupNorm(math.gcd(32, ch), ch), nn.SiLU(), nn.Conv2d(ch, C, 3, padding=1)]
        self.decoder = nn.Sequential(*layers)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = self.token_mix(feats.transpose(1, 2)).transpose(1, 2)  # [B, g*g, d]
        x = self.mlp(self.chan(x))  # [B, g*g, C0]
        x = x.transpose(1, 2).reshape(x.shape[0], -1, self.g, self.g)
        return self.decoder(x)
