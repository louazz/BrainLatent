"""Image sources: local NSD stimuli file, a compact subset file, or the remote NSD file.

Lean mode (`data.stimuli.source: remote`) never stores the 37 GB `nsd_stimuli.hdf5`:

* `RemoteStimulusReader` reads images straight from the NSD S3 bucket with HTTP byte-range
  requests. The file is uncompressed and contiguous ([73000,425,425,3] uint8), so image i
  is the single range [offset + i*541875, offset + (i+1)*541875). The offset is read once
  from the HDF5 header (h5py over fsspec) and cached next to the data.
* Target caching streams every training image through CLIP + the VAE and keeps only the
  targets (~75 KB/image instead of 540 KB).
* Only the shared test images are stored (`save_image_subset`, ~0.5 GB for 1000 images),
  because evaluation and reconstruct.py compare against them.

Use of the NSD bucket is governed by the NSD Terms and Conditions.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch

from brainlatent.data.nsd import StimulusReader, resolve

log = logging.getLogger(__name__)
NSD_STIMULI_URL = "https://natural-scenes-dataset.s3.amazonaws.com/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5"


def probe_layout(source: str, key: str = "imgBrick") -> dict:
    """Byte offset, shape and dtype of a contiguous, uncompressed HDF5 dataset (local or URL)."""
    if source.startswith(("http://", "https://")):
        import fsspec

        fh = fsspec.open(source, block_size=2**16).open()
    else:
        fh = open(source, "rb")
    with fh, h5py.File(fh, "r") as f:
        d = f[key]
        off = d.id.get_offset()
        if off is None or d.chunks is not None or d.compression is not None:
            raise ValueError(f"{source}:{key} is chunked/compressed; byte-range reading needs a contiguous dataset")
        return {"offset": int(off), "shape": list(d.shape), "dtype": str(d.dtype)}


class RemoteStimulusReader:
    """Same interface as StimulusReader (`get(ids)` -> [N,3,H,W] in [0,1]) for a contiguous
    uint8 HWC brick reached by URL (or a local path, for tests), using parallel range reads."""

    def __init__(self, source: str, layout: dict, workers: int = 16, retries: int = 5, timeout: float = 120):
        self.source, self.workers, self.retries, self.timeout = source, workers, retries, timeout
        self.offset, self.shape = int(layout["offset"]), tuple(layout["shape"])
        if layout["dtype"] != "uint8":
            raise ValueError("only uint8 bricks are supported")
        self.item_bytes = int(np.prod(self.shape[1:]))

    def __len__(self) -> int:
        return self.shape[0]

    def _fetch(self, i: int) -> np.ndarray:
        start = self.offset + int(i) * self.item_bytes
        for attempt in range(self.retries):
            try:
                if self.source.startswith(("http://", "https://")):
                    req = urllib.request.Request(self.source,
                                                 headers={"Range": f"bytes={start}-{start + self.item_bytes - 1}"})
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        buf = r.read()
                else:
                    with open(self.source, "rb") as fh:
                        fh.seek(start)
                        buf = fh.read(self.item_bytes)
                if len(buf) != self.item_bytes:
                    raise IOError(f"short read for image {i}: {len(buf)} bytes")
                return np.frombuffer(buf, np.uint8).reshape(self.shape[1:])
            except Exception as e:  # network hiccups: back off and retry
                if attempt == self.retries - 1:
                    raise
                wait = 2 ** attempt
                log.warning("image %d: %s; retrying in %ds", i, e, wait)
                time.sleep(wait)
        raise RuntimeError("unreachable")

    def get_uint8(self, ids: Sequence[int]) -> np.ndarray:
        ids = [int(i) for i in ids]
        if any(i < 0 or i >= self.shape[0] for i in ids):
            raise IndexError(f"image id out of range [0, {self.shape[0]})")
        with ThreadPoolExecutor(min(self.workers, max(len(ids), 1))) as ex:
            return np.stack(list(ex.map(self._fetch, ids)))

    def get(self, ids: Sequence[int]) -> torch.Tensor:
        return torch.from_numpy(self.get_uint8(ids)).permute(0, 3, 1, 2).float() / 255.0


def save_image_subset(reader, ids: Sequence[int], path: Path, batch: int = 32) -> Path:
    """Write images `ids` to a compact file (datasets `image_ids`, `images` uint8 HWC),
    readable by StimulusReader(path, "images"). Resumable."""
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = reader.get_uint8(ids[:1]) if not path.exists() else None
    with h5py.File(path, "a") as f:
        if "image_ids" not in f:
            f["image_ids"] = ids
            f.create_dataset("images", shape=(len(ids), *first.shape[1:]), dtype=np.uint8,
                             chunks=(1, *first.shape[1:]))
            f["done"] = np.zeros(len(ids), bool)
        elif not np.array_equal(f["image_ids"][:], ids):
            raise ValueError(f"{path} holds a different image set; delete it to rebuild")
        todo = np.flatnonzero(~f["done"][:])
        log.info("saving %d / %d images -> %s", len(todo), len(ids), path)
        for k in range(0, len(todo), batch):
            pos = todo[k:k + batch]
            f["images"][pos] = reader.get_uint8(ids[pos])
            f["done"][pos] = True
            f.flush()
            if (k // batch) % 5 == 0:
                log.info("  %d / %d", min(k + batch, len(todo)), len(todo))
    return path


def _layout_cache(cfg) -> Path:
    return resolve(cfg.data.root, cfg.data.processed_dir) / "remote_stimuli_layout.json"


def remote_reader(cfg) -> RemoteStimulusReader:
    st = cfg.data.stimuli
    url = st.get("url") or NSD_STIMULI_URL
    cache = _layout_cache(cfg)
    if cache.exists() and json.loads(cache.read_text()).get("source") == url:
        layout = json.loads(cache.read_text())
    else:
        log.info("reading HDF5 layout of %s", url)
        layout = dict(probe_layout(url, st.get("key", "imgBrick")), source=url)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(layout))
    return RemoteStimulusReader(url, layout, workers=int(st.get("workers", 16)))


def test_images_path(cfg) -> Path:
    return resolve(cfg.data.root, cfg.data.stimuli.get("test_images_path", "processed/nsd/test_images.h5"))


def open_stimuli(cfg, purpose: str, required: bool = True):
    """purpose: "all" (any NSD image, for target caching) or "test" (ground truth for eval).

    local:  the full stimuli file serves both.
    remote: "all" streams from the NSD server; "test" reads the stored test-image subset.
    """
    st = cfg.data.stimuli
    source = st.get("source", "local")
    if source == "local":
        p = resolve(cfg.data.root, st.path)
        if not p.exists():
            if required:
                raise FileNotFoundError(f"stimuli file {p} not found (or set data.stimuli.source=remote)")
            return None
        return StimulusReader(p, st.key)
    if source == "remote":
        if purpose == "all":
            return remote_reader(cfg)
        p = test_images_path(cfg)
        if not p.exists():
            if required:
                raise FileNotFoundError(f"{p} not found; run `python -m brainlatent.data.prepare --steps test_images`")
            return None
        return StimulusReader(p, "images")
    raise ValueError(f"unknown data.stimuli.source '{source}'")
