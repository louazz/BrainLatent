"""Precompute the regression targets for every NSD image used by the configured subjects.

    c   [n, clip_dim]        conditioning embedding of the generator (1024-d for unCLIP 2.1)
    z0  [n, 4, r/8, r/8]     scaled VAE posterior mean at resolution r

Both are produced by the frozen `GeneratorBackend`, so they match the diffusion model
exactly, and training never runs CLIP or the VAE.

File: `{cache.dir}/{backend}_{res}px/targets.h5` with datasets `image_ids` (sorted),
`c`, `z0` (float16) and `done` (bool). Caching is resumable: rerunning skips done rows.

CLI:
    python -m brainlatent.data.cache_targets [--extra configs/lean.yaml] [key=value ...]
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch

from brainlatent.data.nsd import TrialTable, resolve, subject_dir
from brainlatent.models.generator_backend import GeneratorBackend, backend_cache_tag, build_backend
from brainlatent.utils.config import config_from_args, make_parser, save_config

log = logging.getLogger(__name__)


def targets_path(cfg) -> Path:
    root = cfg.data.root
    return resolve(root, cfg.cache.dir) / backend_cache_tag(cfg.backend) / "targets.h5"


def image_ids_for_subjects(processed_dir: Path, subjects: Sequence[int]) -> np.ndarray:
    ids = [TrialTable.load(subject_dir(processed_dir, s) / "trials.csv").image_id for s in subjects]
    return np.unique(np.concatenate(ids))


def _grow_cache(out_path: Path, image_ids: np.ndarray, chunk: int = 512) -> None:
    """Re-key an existing cache to a new image set, keeping every finished row (e.g. after
    adding subjects). Rows are copied in chunks, so memory stays small."""
    tmp = out_path.with_suffix(".grow.h5")
    with h5py.File(out_path, "r") as old, h5py.File(tmp, "w") as new:
        old_ids = old["image_ids"][:]
        new.create_dataset("image_ids", data=image_ids)
        new.create_dataset("c", shape=(len(image_ids), old["c"].shape[1]), dtype=np.float16)
        new.create_dataset("z0", shape=(len(image_ids), *old["z0"].shape[1:]), dtype=np.float16,
                           chunks=(1, *old["z0"].shape[1:]))
        done = np.zeros(len(image_ids), dtype=bool)
        for k, v in old.attrs.items():
            new.attrs[k] = v
        old_done = old["done"][:]
        pos_new = {int(i): p for p, i in enumerate(image_ids)}
        keep = [(po, pos_new[int(i)]) for po, i in enumerate(old_ids) if old_done[po] and int(i) in pos_new]
        for k in range(0, len(keep), chunk):
            po, pn = map(np.array, zip(*keep[k:k + chunk]))
            new["c"][np.sort(pn)] = old["c"][po][np.argsort(pn)]
            new["z0"][np.sort(pn)] = old["z0"][po][np.argsort(pn)]
            done[pn] = True
        new.create_dataset("done", data=done)
    tmp.replace(out_path)
    log.info("cache re-keyed to %d images, %d already done", len(image_ids), int(done.sum()))


def cache_targets(backend: GeneratorBackend, stimuli, image_ids: np.ndarray, out_path: Path,
                  batch_size: int = 16, meta: dict | None = None) -> Path:
    """Resumable. `stimuli` is any reader with get(ids) -> [N,3,H,W] in [0,1] (local file or
    remote streaming). The next batch is fetched in a background thread while the current one
    is encoded, which hides most network latency when streaming."""
    from concurrent.futures import ThreadPoolExecutor

    image_ids = np.unique(np.asarray(image_ids, dtype=np.int64))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zshape = backend.latent_shape
    if out_path.exists():
        with h5py.File(out_path, "r") as f:
            if f.attrs["backend"] != backend.name or int(f.attrs["resolution"]) != backend.resolution:
                raise ValueError(f"{out_path} was built with another backend/resolution")
            same = np.array_equal(f["image_ids"][:], image_ids)
        if not same:
            _grow_cache(out_path, image_ids)
    mode = "r+" if out_path.exists() else "w"
    with h5py.File(out_path, mode) as f:
        if mode == "w":
            f.create_dataset("image_ids", data=image_ids)
            f.create_dataset("c", shape=(len(image_ids), backend.clip_dim), dtype=np.float16)
            f.create_dataset("z0", shape=(len(image_ids), *zshape), dtype=np.float16,
                             chunks=(1, *zshape))
            f.create_dataset("done", data=np.zeros(len(image_ids), dtype=bool))
            f.attrs["backend"] = backend.name
            f.attrs["resolution"] = backend.resolution
            for k, v in (meta or {}).items():
                f.attrs[k] = str(v)
        todo = np.flatnonzero(~f["done"][:])
        log.info("caching %d / %d images -> %s", len(todo), len(image_ids), out_path)
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]  # increasing positions
        t0 = time.time()
        with ThreadPoolExecutor(1) as pool:
            nxt = pool.submit(stimuli.get, image_ids[batches[0]]) if batches else None
            for k, idx in enumerate(batches):
                imgs = nxt.result()
                if k + 1 < len(batches):
                    nxt = pool.submit(stimuli.get, image_ids[batches[k + 1]])
                c = backend.encode_image_embeds(imgs).cpu().numpy()
                z = backend.encode_latents(imgs).cpu().numpy()
                if not (np.isfinite(c).all() and np.isfinite(z).all()):
                    raise FloatingPointError(f"non-finite targets for image ids {image_ids[idx]}")
                f["c"][idx] = c.astype(np.float16)
                f["z0"][idx] = z.astype(np.float16)
                f["done"][idx] = True
                f.flush()  # a crash mid-write must not corrupt finished rows
                if k % 20 == 0 or k == len(batches) - 1:
                    n = sum(len(b) for b in batches[:k + 1])
                    rate = n / max(time.time() - t0, 1e-6)
                    log.info("  %d / %d  (%.2f img/s, ~%.1f h left)", n, len(todo), rate,
                             (len(todo) - n) / max(rate, 1e-6) / 3600)
    return out_path


class TargetCache:
    """Read-only access to cached targets by NSD image ID."""

    def __init__(self, path: Path, in_memory: bool = True, require_complete: bool = True):
        self.path = Path(path)
        with h5py.File(self.path, "r") as f:
            self.image_ids = f["image_ids"][:]
            done = f["done"][:]
            self.backend = str(f.attrs["backend"])
            self.resolution = int(f.attrs["resolution"])
            self.clip_dim = f["c"].shape[1]
            self.latent_shape = tuple(f["z0"].shape[1:])
            self._c = f["c"][:] if in_memory else None
            self._z = f["z0"][:] if in_memory else None
        if require_complete and not done.all():
            raise RuntimeError(f"{self.path}: {int((~done).sum())} images not cached yet; rerun cache_targets")
        self._pos = {int(i): p for p, i in enumerate(self.image_ids)}
        self._f = None

    def __contains__(self, image_id: int) -> bool:
        return int(image_id) in self._pos

    def get(self, image_id: int) -> dict[str, torch.Tensor]:
        p = self._pos[int(image_id)]
        if self._c is not None:
            c, z = self._c[p], self._z[p]
        else:
            if self._f is None:
                self._f = h5py.File(self.path, "r")
            c, z = self._f["c"][p], self._f["z0"][p]
        return {"c": torch.from_numpy(np.asarray(c, dtype=np.float32)),
                "z0": torch.from_numpy(np.asarray(z, dtype=np.float32))}

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_f"] = None
        return d


def main(argv=None) -> None:
    from brainlatent.data.stimuli import open_stimuli

    args = make_parser(__doc__, "configs/cache_targets.yaml").parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = config_from_args(args)
    processed = resolve(cfg.data.root, cfg.data.processed_dir)
    subjects = cfg.cache.get("subjects") or cfg.data.subjects
    ids = image_ids_for_subjects(processed, subjects)
    stimuli = open_stimuli(cfg, "all")
    backend = build_backend(cfg.backend)
    out = targets_path(cfg)
    cache_targets(backend, stimuli, ids, out, batch_size=int(cfg.cache.batch_size),
                  meta={"subjects": list(subjects)})
    save_config(cfg, out.parent / "config.yaml")
    log.info("done: %s", out)


if __name__ == "__main__":
    main()
