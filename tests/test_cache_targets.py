from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch

from brainlatent.data.cache_targets import TargetCache, cache_targets, targets_path
from brainlatent.models.generator_backend import MockBackend, build_backend


def test_cached_targets_match_backend(debug_data):
    cache = TargetCache(targets_path(debug_data["cfg"]))
    backend, stim = debug_data["backend"], debug_data["stimuli"]
    ids = cache.image_ids[[0, 5, -1]]
    imgs = stim.get(ids)
    c, z = backend.encode_image_embeds(imgs), backend.encode_latents(imgs)
    for k, i in enumerate(ids):
        t = cache.get(i)
        assert torch.allclose(t["c"], c[k], atol=1e-2, rtol=1e-2)  # float16 storage
        assert torch.allclose(t["z0"], z[k], atol=1e-2, rtol=1e-2)
    assert cache.latent_shape == backend.latent_shape == (4, 8, 8)


def test_cache_covers_every_trial_image(debug_data):
    from brainlatent.data.nsd import load_subjects

    cache = TargetCache(targets_path(debug_data["cfg"]), in_memory=False)
    for sd in load_subjects(debug_data["processed"], [1, 2, 5, 7]).values():
        assert all(i in cache for i in np.unique(sd.table.image_id))


def test_cache_is_resumable(debug_data, tmp_path):
    backend, stim = debug_data["backend"], debug_data["stimuli"]
    ids = TargetCache(targets_path(debug_data["cfg"])).image_ids[:10]
    out = tmp_path / "t.h5"
    cache_targets(backend, stim, ids, out, batch_size=4)
    with h5py.File(out, "r+") as f:  # pretend the run died half way
        ref = f["z0"][:]
        f["done"][5:] = False
        f["z0"][5:] = 0
    with pytest.raises(RuntimeError, match="not cached"):
        TargetCache(out)
    cache_targets(backend, stim, ids, out, batch_size=4)
    with h5py.File(out) as f:
        assert f["done"][:].all() and np.allclose(f["z0"][:], ref)
    # a different image set re-keys the cache in place (see test_lean.py)
    with pytest.raises(ValueError, match="backend/resolution"):
        cache_targets(MockBackend(resolution=32, clip_dim=32), stim, ids, out)


def test_backend_is_frozen_and_ignores_foreign_keys():
    b = build_backend({"name": "mock", "resolution": 64, "clip_dim": 16, "model_id": "ignored", "dtype": "x"})
    assert b.n_trainable_parameters() == 0
    b.train()
    assert not b.training
    x = torch.rand(2, 3, 50, 50)
    assert b.encode_image_embeds(x).shape == (2, 16)
    z = b.encode_latents(x)
    assert z.shape == (2, 4, 8, 8)
    assert b.decode_latents(z).shape == (2, 3, 64, 64)


@pytest.mark.slow
def test_stable_unclip_backend_real_weights():
    """Downloads ~3 GB (image encoder + VAE). Run with `pytest -m slow`."""
    b = build_backend({"name": "stable_unclip_2_1", "resolution": 256, "dtype": "float32"})
    assert b.n_trainable_parameters() == 0 and b.clip_dim == 1024
    x = torch.rand(1, 3, 425, 425)
    assert b.encode_image_embeds(x).shape == (1, 1024)
    assert b.encode_latents(x).shape == (1, 4, 32, 32)
