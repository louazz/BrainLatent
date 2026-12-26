"""Low-disk mode: remote byte-range image reading, test-image subset, float16 betas,
raw deletion, growing target cache, and the lean pipeline end to end (on synthetic data)."""

from __future__ import annotations

import http.server
import threading

import h5py
import numpy as np
import pytest
import torch

from brainlatent.data.cache_targets import TargetCache, cache_targets
from brainlatent.data.nsd import StimulusReader, load_subjects, prepare_from_mindeye2
from brainlatent.data.stimuli import RemoteStimulusReader, probe_layout, save_image_subset
from brainlatent.models.generator_backend import MockBackend
from tests.conftest import make_debug_cfg
from tests.test_data import build_mini_mindeye2


@pytest.fixture(scope="module")
def brick(tmp_path_factory):
    p = tmp_path_factory.mktemp("brick") / "stim.h5"
    rng = np.random.default_rng(0)
    with h5py.File(p, "w") as f:
        f["imgBrick"] = rng.integers(0, 256, size=(30, 16, 16, 3), dtype=np.uint8)
    return p


class RangeHandler(http.server.BaseHTTPRequestHandler):
    """Minimal HTTP server honouring single byte-range GET requests."""

    path_on_disk = None

    def do_GET(self):  # noqa: N802
        data = open(self.path_on_disk, "rb").read()
        rng = self.headers.get("Range")
        if rng:
            a, b = rng.split("=")[1].split("-")
            chunk = data[int(a):int(b) + 1]
            self.send_response(206)
        else:
            chunk = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, *a):
        pass


def test_remote_reader_matches_h5py_local_and_http(brick):
    layout = probe_layout(str(brick))
    ref = StimulusReader(brick, "imgBrick").get([3, 17, 3, 0])
    local = RemoteStimulusReader(str(brick), layout).get([3, 17, 3, 0])
    assert torch.equal(local, ref)
    RangeHandler.path_on_disk = brick
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/stim.h5"
        remote = RemoteStimulusReader(url, layout, workers=4).get([3, 17, 3, 0])
        assert torch.equal(remote, ref)
        with pytest.raises(IndexError):
            RemoteStimulusReader(url, layout).get([30])
    finally:
        srv.shutdown()


def test_probe_rejects_chunked(tmp_path):
    with h5py.File(tmp_path / "c.h5", "w") as f:
        f.create_dataset("imgBrick", data=np.zeros((4, 8, 8, 3), np.uint8), chunks=(1, 8, 8, 3))
    with pytest.raises(ValueError, match="contiguous"):
        probe_layout(str(tmp_path / "c.h5"))


def test_image_subset_file(brick, tmp_path):
    src = RemoteStimulusReader(str(brick), probe_layout(str(brick)))
    out = save_image_subset(src, [20, 4, 9], tmp_path / "sub.h5", batch=2)
    sub = StimulusReader(out, "images")
    assert torch.equal(sub.get([9, 20, 9]), StimulusReader(brick, "imgBrick").get([9, 20, 9]))
    with pytest.raises(KeyError):
        sub.get([5])
    sub.close()
    save_image_subset(src, [4, 9, 20], out)  # resume: same set, no error
    with pytest.raises(ValueError, match="different image set"):
        save_image_subset(src, [4, 9], out)


def test_float16_betas_and_delete_raw(tmp_path):
    me2, raw, _ = build_mini_mindeye2(tmp_path)
    out = tmp_path / "processed"
    prepare_from_mindeye2(me2, out, [1], zscore=False, dtype="float16", delete_raw=True)
    assert not (me2 / "betas_all_subj01_fp32_renorm.hdf5").exists()
    with h5py.File(out / "subj01" / "betas.h5") as f:
        assert f["betas"].dtype == np.float16
    for in_memory in (True, False):
        sd = load_subjects(out, [1], in_memory=in_memory)[1]
        b = sd.betas(np.array([0, 3]))
        assert b.dtype == np.float32 and np.allclose(b, raw[[0, 3]], atol=1e-2)
        assert sd.betas(2).dtype == np.float32


def test_target_cache_grows_without_recomputing(brick, tmp_path):
    class Counting(MockBackend):
        n = 0

        def encode_latents(self, images):
            Counting.n += len(images)
            return super().encode_latents(images)

    b = Counting(resolution=64, clip_dim=8)
    stim = StimulusReader(brick, "imgBrick")
    out = tmp_path / "t.h5"
    cache_targets(b, stim, np.arange(0, 10), out, batch_size=4)
    first = TargetCache(out).get(5)
    Counting.n = 0
    cache_targets(b, stim, np.arange(0, 20), out, batch_size=4)  # add 10 images
    assert Counting.n == 10
    tc = TargetCache(out)
    assert len(tc.image_ids) == 20 and torch.equal(tc.get(5)["z0"], first["z0"])
    cache_targets(b, stim, np.arange(5, 20), out, batch_size=4)  # shrink: also keeps done rows
    assert Counting.n == 10 and len(TargetCache(out).image_ids) == 15


def test_lean_pipeline_on_synthetic(tmp_path):
    """prepare (float16) -> splits -> test images via range reads -> streamed target cache
    -> ground truth served from the subset file."""
    from brainlatent.data import cache_targets as ct
    from brainlatent.data.prepare import get_splits, prepare_data, save_test_images, test_image_ids
    from brainlatent.data.stimuli import open_stimuli

    root = tmp_path / "data"
    base = make_debug_cfg(root)
    stim_file = root / base.data.stimuli.path
    cfg = make_debug_cfg(root, "data.betas_dtype=float16", "data.stimuli.source=remote",
                         f"data.stimuli.url={stim_file}", "data.stimuli.workers=4")
    prepare_data(cfg)  # synthetic writer creates the (contiguous) "remote" file locally
    get_splits(cfg)
    sub = save_test_images(cfg)
    with h5py.File(sub) as f:
        assert np.array_equal(f["image_ids"][:], test_image_ids(cfg)) and f["done"][:].all()
    gt = open_stimuli(cfg, "test")
    ids = test_image_ids(cfg)[:3]
    assert torch.equal(gt.get(ids), StimulusReader(stim_file, "imgBrick").get(ids))
    assert isinstance(open_stimuli(cfg, "all"), RemoteStimulusReader)
    ct.main(["--debug", f"data.root={root}", "data.stimuli.source=remote", f"data.stimuli.url={stim_file}"])
    tc = TargetCache(ct.targets_path(cfg))
    assert len(tc.image_ids) == len(ct.image_ids_for_subjects(root / cfg.data.processed_dir, cfg.data.subjects))
