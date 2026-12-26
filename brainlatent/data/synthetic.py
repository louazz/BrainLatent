"""A tiny NSD-shaped synthetic dataset for tests, CI and `--debug` runs.

It writes exactly the processed layout of `brainlatent.data.nsd` plus a stimuli
file in the official `imgBrick` format, so every downstream step runs unchanged.
Betas are a random linear function of a low-dimensional image code plus noise,
so a model can actually learn something in a smoke run.

Design mirrors NSD: a shared image set seen by every subject (the test set),
subject-specific images, 3 repeats per image spread over sessions, and a
different voxel count per subject.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

from brainlatent.data.nsd import TrialTable, write_shared1000, write_subject


def make_synthetic_nsd(
    root: Path,
    processed_dir: str = "processed/nsd",
    stimuli_path: str = "raw/nsd/nsd_stimuli.hdf5",
    subjects: Sequence[int] = (1, 2, 5, 7),
    n_voxels: dict[int, int] | None = None,
    n_shared: int = 12,
    n_unique_per_subject: int = 40,
    repeats: int = 3,
    n_sessions: int = 4,
    image_size: int = 32,
    code_dim: int = 8,
    noise: float = 0.5,
    seed: int = 0,
) -> dict:
    root = Path(root)
    rng = np.random.default_rng(seed)
    n_voxels = n_voxels or {s: 50 + 7 * s for s in subjects}
    n_images = n_shared + n_unique_per_subject * len(subjects)
    image_ids = np.sort(rng.choice(min(73_000, 10 * n_images), size=n_images, replace=False))
    shared = image_ids[:n_shared]
    own = {s: image_ids[n_shared + k * n_unique_per_subject: n_shared + (k + 1) * n_unique_per_subject]
           for k, s in enumerate(subjects)}

    # Images: smooth random colour blobs, stored at their 73k-ID position.
    max_id = int(image_ids.max()) + 1
    codes = rng.standard_normal((max_id, code_dim)).astype(np.float32)
    stim = root / stimuli_path
    stim.parent.mkdir(parents=True, exist_ok=True)
    basis = rng.standard_normal((code_dim, 3, 4, 4)).astype(np.float32)
    with h5py.File(stim, "w") as f:
        # contiguous and uncompressed, like the real nsd_stimuli.hdf5 (needed for range reads)
        ds = f.create_dataset("imgBrick", shape=(max_id, image_size, image_size, 3), dtype=np.uint8)
        for i in image_ids:
            low = np.tensordot(codes[i], basis, axes=1)  # [3,4,4]
            up = np.kron(low, np.ones((image_size // 4, image_size // 4)))
            ds[i] = (255 / (1 + np.exp(-up))).transpose(1, 2, 0).astype(np.uint8)

    processed = root / processed_dir
    write_shared1000(processed, shared)
    for s in subjects:
        imgs = np.concatenate([shared, own[s]])
        trials_img = np.repeat(imgs, repeats)
        trials_img = trials_img[rng.permutation(len(trials_img))]
        n = len(trials_img)
        session = 1 + (np.arange(n) * n_sessions) // n
        run = 1 + (np.arange(n) % 12)
        trial = np.arange(n)
        table = TrialTable(trials_img, session, run, trial, np.isin(trials_img, shared))
        W = rng.standard_normal((code_dim, n_voxels[s])).astype(np.float32)
        sess_offset = rng.standard_normal((n_sessions + 1, n_voxels[s])).astype(np.float32)
        betas = codes[trials_img] @ W + noise * rng.standard_normal((n, n_voxels[s])) + sess_offset[session]
        write_subject(processed, s, table, betas.astype(np.float32), zscore=True)
    return {"shared": shared, "own": own, "n_voxels": n_voxels, "stimuli": stim, "processed": processed}
