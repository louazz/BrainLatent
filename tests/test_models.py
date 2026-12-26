"""Forward-pass shape tests for every module, with a different N_s per subject."""

from __future__ import annotations

import pytest
import torch

from brainlatent.models.adapter import AdapterBank
from brainlatent.models.brain_model import build_brain_model, build_mae_model, count_parameters
from brainlatent.models.encoder import FMRIEncoder
from brainlatent.models.generator_backend import MockBackend
from brainlatent.models.heads import DiffusionPrior, LowLevelHead, SemanticHead
from brainlatent.models.mae_decoder import GroupedVoxelHead, MAEDecoder, random_token_mask, voxel_groups
from brainlatent.utils.config import Config

NV = {1: 157, 2: 143, 5: 130, 7: 99}
T, D = 16, 64


def small_model_cfg(**kw):
    m = {
        "n_tokens": T, "dim": D,
        "adapter": {"rank": 32, "shared_up": False},
        "encoder": {"depth": 2, "heads": 4, "drop_path": 0.1, "grad_checkpointing": False},
        "mae_decoder": {"dim": 32, "depth": 1, "heads": 4, "mask_ratio": 0.75},
        "semantic_head": {"input": "tokens", "hidden": 64, "n_blocks": 2, "heads": 4,
                          "diffusion_prior": {"enabled": False, "hidden": 64, "n_blocks": 1, "timesteps": 10}},
        "lowlevel_head": {"base_grid": 2, "base_channels": 32, "min_channels": 16, "n_res": 1},
    }
    m.update(kw)
    return Config(m)


@pytest.mark.parametrize("rank,shared", [(None, False), (8, False), (8, True)])
def test_adapter_shapes(rank, shared):
    bank = AdapterBank(NV, T, D, rank=rank, shared_up=shared)
    for s, n in NV.items():
        out = bank(torch.randn(3, n), s)
        assert out.shape == (3, T, D)
    assert bank.subjects == [1, 2, 5, 7]
    new = bank.add_subject(8, 77)
    assert bank(torch.randn(2, 77), 8).shape == (2, T, D)
    own = count_parameters(new)
    if shared:  # a new subject owns only its down-projection + norm
        assert own == 77 * 8 + 8 + 2 * D
        assert sum(p.numel() for p in bank.parameters()) == sum(
            count_parameters(a) for a in bank.adapters.values()) + count_parameters(bank.shared_up)
    with pytest.raises(ValueError):
        bank.add_subject(8, 77)


def test_encoder_shapes_and_masking():
    enc = FMRIEncoder(T, D, depth=2, heads=4, grad_checkpointing=True).train()
    x = torch.randn(3, T, D, requires_grad=True)
    feats, h = enc(x)
    assert feats.shape == (3, T, D) and h.shape == (3, D)
    keep, masked = random_token_mask(3, T, 0.75, "cpu")
    assert keep.shape == (3, 4) and masked.sum(1).tolist() == [12, 12, 12]
    feats, h = enc(x, keep)
    assert feats.shape == (3, 4, D)
    h.sum().backward()  # gradient checkpointing path
    assert x.grad is not None


def test_voxel_groups_and_grouped_head():
    g = voxel_groups(157, T)
    assert g.min() == 0 and g.max() == T - 1 and (g.diff() >= 0).all()
    head = GroupedVoxelHead(157, T, 32)
    assert head(torch.randn(2, T, 32)).shape == (2, 157)
    # token t only influences voxels of group t
    x = torch.zeros(1, T, 32, requires_grad=True)
    head(x)[0, g == 3].sum().backward()
    assert (x.grad[0].abs().sum(1) > 0).nonzero().flatten().tolist() == [3]


def test_mae_model_shapes_and_loss():
    mae = build_mae_model(small_model_cfg(), NV)
    for s, n in NV.items():
        out = mae(torch.randn(4, n), s)
        assert out["pred"].shape == (4, n) and out["loss"].ndim == 0
        frac = out["masked_voxels"].float().mean().item()
        assert 0.6 < frac < 0.9
    out["loss"].backward()
    assert mae.adapters[7].down.weight.grad is not None


def test_mae_masked_voxels_hidden_from_encoder():
    """Changing masked voxels must not change the prediction (no information leak)."""
    mae = build_mae_model(small_model_cfg(), {1: 157}).eval()
    v = torch.randn(2, 157)
    g = torch.Generator().manual_seed(0)
    out = mae(v, 1, generator=g)
    v2 = v + 10 * out["masked_voxels"].float()
    out2 = mae(v2, 1, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out["pred"], out2["pred"], atol=1e-5)


def test_mae_decoder_alone():
    dec = MAEDecoder(NV, T, D, dim=32, depth=1, heads=4)
    keep, _ = random_token_mask(2, T, 0.75, "cpu")
    assert dec(torch.randn(2, keep.shape[1], D), keep, 5).shape == (2, NV[5])


@pytest.mark.parametrize("inp", ["tokens", "pooled"])
def test_semantic_head(inp):
    head = SemanticHead(D, 1024, hidden=64, n_blocks=2, input=inp, heads=4)
    assert head(torch.randn(3, T, D), torch.randn(3, D)).shape == (3, 1024)


def test_diffusion_prior():
    p = DiffusionPrior(32, hidden=64, n_blocks=1, timesteps=10)
    c, e = torch.randn(4, 32), torch.randn(4, 32)
    loss = p.loss(c, e)
    loss.backward()
    s1 = p.sample(e, steps=5, generator=torch.Generator().manual_seed(0))
    s2 = p.sample(e, steps=5, generator=torch.Generator().manual_seed(0))
    assert s1.shape == (4, 32) and torch.allclose(s1, s2)


@pytest.mark.parametrize("latent,grid", [((4, 96, 96), 12), ((4, 64, 64), 8), ((4, 8, 8), 2)])
def test_lowlevel_head(latent, grid):
    head = LowLevelHead(T, D, latent, base_grid=grid, base_channels=32, min_channels=16)
    assert head(torch.randn(2, T, D)).shape == (2, *latent)


def test_lowlevel_head_rejects_bad_grid():
    with pytest.raises(ValueError):
        LowLevelHead(T, D, (4, 96, 96), base_grid=10)


@pytest.mark.parametrize("prior", [False, True])
def test_brain_model_end_to_end(prior):
    cfg = small_model_cfg()
    cfg.semantic_head.diffusion_prior.enabled = prior
    model = build_brain_model(cfg, NV, clip_dim=32, latent_shape=(4, 8, 8))
    for s, n in NV.items():
        out = model(torch.randn(3, n), s)
        assert out["c_hat"].shape == (3, 32) and out["z_hat"].shape == (3, 4, 8, 8) and out["h"].shape == (3, D)
        pred = model.eval().predict(torch.randn(3, n), s)
        assert pred["c_hat"].shape == (3, 32)
        model.train()


def test_stage1_weights_load_into_stage2():
    cfg = small_model_cfg()
    mae = build_mae_model(cfg, NV)
    model = build_brain_model(cfg, NV, clip_dim=32, latent_shape=(4, 8, 8))
    sd = {k: v for k, v in mae.state_dict().items() if k.startswith(("adapters.", "encoder."))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected
    assert all(k.startswith(("semantic_head.", "lowlevel_head.", "logit_scale")) for k in missing)


def test_mock_backend_generate_shapes_and_determinism():
    b = MockBackend(resolution=64, clip_dim=32)
    c, z = torch.randn(2, 32), torch.randn(2, 4, 8, 8)
    a1 = b.generate(c, z, 0.75, seeds=[1, 2])
    a2 = b.generate(c, z, 0.75, seeds=[1, 2])
    a3 = b.generate(c, z, 0.75, seeds=[3, 4])
    assert a1.shape == (2, 4, 8, 8) and torch.allclose(a1, a2) and not torch.allclose(a1, a3)
    assert not torch.allclose(b.generate(-c, z, 0.75, seeds=[1, 2]), a1)  # depends on conditioning
    assert b.decode_latents(a1).shape == (2, 3, 64, 64)


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_bf16_autocast_forward_backward(stage):
    """Mixed precision (the training default) must not break any module."""
    torch.manual_seed(0)
    cfg = small_model_cfg()
    m = build_mae_model(cfg, NV) if stage == "stage1" else build_brain_model(cfg, NV, 32, (4, 8, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(torch.randn(4, NV[2]), 2)
        loss = out["loss"] if stage == "stage1" else out["c_hat"].float().pow(2).mean() + out["z_hat"].float().mean()
    loss.backward()
    assert torch.isfinite(loss)
