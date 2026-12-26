"""Natural Scenes Dataset: on-disk format, preparation and PyTorch datasets.

Processed layout (everything the rest of the code reads), under `data.root`:

    processed/nsd/
        shared1000.npy             sorted int64 NSD 73k image IDs (0-based) of the shared test set
        subj01/
            betas.h5               dataset "betas": float32 (n_trials, N_s), z-scored per voxel per session
            trials.csv             one row per trial, in the same order as betas.h5
        subj02/ ...

`trials.csv` columns: row, image_id (0-based 73k ID), session, run, trial, shared1000.

Two preparation routes write this layout:
  * `prepare_from_mindeye2`  the `pscotti/mindeyev2` Hugging Face release (default)
  * `prepare_from_official`  the official NSD files (betas_fithrf_GLMdenoise_RR + nsdgeneral)

Both route through `write_subject`, which applies the per-session z-scoring.
The number of voxels N_s is always read from the files, never hard-coded.
"""

from __future__ import annotations

import glob
import io
import logging
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

log = logging.getLogger(__name__)

TRIAL_COLUMNS = ("row", "image_id", "session", "run", "trial", "shared1000")
N_NSD_IMAGES = 73000


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------


def resolve(root: str | Path, p: str | Path) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else Path(root) / p


def subject_dir(processed_dir: Path, subject: int) -> Path:
    return Path(processed_dir) / f"subj{subject:02d}"


# --------------------------------------------------------------------------------------
# Trial table
# --------------------------------------------------------------------------------------


@dataclass
class TrialTable:
    """Per-trial metadata of one subject; index i is row i of betas.h5."""

    image_id: np.ndarray  # int64, 0-based NSD 73k ID
    session: np.ndarray  # int64, 1-based
    run: np.ndarray
    trial: np.ndarray
    shared1000: np.ndarray  # bool

    def __len__(self) -> int:
        return len(self.image_id)

    @property
    def rows(self) -> np.ndarray:
        return np.arange(len(self), dtype=np.int64)

    def chronological_order(self, rows: np.ndarray | None = None) -> np.ndarray:
        rows = self.rows if rows is None else np.asarray(rows)
        order = np.lexsort((self.trial[rows], self.run[rows], self.session[rows]))
        return rows[order]

    def save(self, path: Path) -> None:
        arr = np.stack(
            [self.rows, self.image_id, self.session, self.run, self.trial, self.shared1000.astype(np.int64)],
            axis=1,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, arr, fmt="%d", delimiter=",", header=",".join(TRIAL_COLUMNS), comments="")

    @classmethod
    def load(cls, path: Path) -> "TrialTable":
        arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        if not np.array_equal(arr[:, 0], np.arange(len(arr))):
            raise ValueError(f"{path}: 'row' column must be 0..n-1 in order")
        return cls(arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5].astype(bool))

    def fingerprint(self) -> str:
        import hashlib

        h = hashlib.sha1()
        for a in (self.image_id, self.session, self.run, self.trial):
            h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
        return h.hexdigest()[:16]


# --------------------------------------------------------------------------------------
# Per-session z-scoring and writing
# --------------------------------------------------------------------------------------


def zscore_per_session(betas: np.ndarray, sessions: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Z-score each voxel within each session, using every trial of that session.

    This is unsupervised normalisation (no image information), so including the
    test-image trials of a session in its statistics is not leakage; it matches
    the NSD / MindEye convention.
    """
    out = np.empty_like(betas, dtype=np.float32)
    for s in np.unique(sessions):
        m = sessions == s
        x = betas[m].astype(np.float32)
        mu = x.mean(0, keepdims=True)
        sd = x.std(0, keepdims=True)
        out[m] = (x - mu) / (sd + eps)
    return out


def write_subject(
    processed_dir: Path,
    subject: int,
    table: TrialTable,
    betas: np.ndarray,
    zscore: bool = True,
    dtype: str = "float32",
) -> None:
    """Write betas (z-scored in float32, then stored as `dtype`: float16 halves disk and RAM;
    z-scores keep ~3 significant digits) and the trial table."""
    if betas.shape[0] != len(table):
        raise ValueError(f"betas has {betas.shape[0]} rows but trial table has {len(table)}")
    if not np.isfinite(betas).all():
        n_bad = int((~np.isfinite(betas)).any(0).sum())
        log.warning("subj%02d: %d voxels with non-finite values, set to 0", subject, n_bad)
        betas = np.nan_to_num(betas, nan=0.0, posinf=0.0, neginf=0.0)
    if zscore:
        betas = zscore_per_session(betas, table.session)
    d = subject_dir(processed_dir, subject)
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / "betas.h5.tmp", "w") as f:
        f.create_dataset("betas", data=betas.astype(dtype), chunks=(1, betas.shape[1]))
        f.attrs["zscored_per_session"] = bool(zscore)
        f.attrs["subject"] = subject
    os.replace(d / "betas.h5.tmp", d / "betas.h5")
    table.save(d / "trials.csv")
    log.info("subj%02d: wrote %d trials x %d voxels to %s", subject, betas.shape[0], betas.shape[1], d)


def write_shared1000(processed_dir: Path, ids: np.ndarray) -> None:
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    np.save(Path(processed_dir) / "shared1000.npy", ids)


def load_shared1000(processed_dir: Path) -> np.ndarray:
    return np.load(Path(processed_dir) / "shared1000.npy").astype(np.int64)


def _shared_ids_from_array(arr: np.ndarray) -> np.ndarray:
    """Accept either a length-73000 boolean mask or a list of 0-based IDs."""
    arr = np.asarray(arr).squeeze()
    if arr.dtype == bool or (arr.size == N_NSD_IMAGES and set(np.unique(arr)) <= {0, 1}):
        return np.flatnonzero(arr.astype(bool)).astype(np.int64)
    return np.unique(arr.astype(np.int64))


# --------------------------------------------------------------------------------------
# Preparation: MindEye2 release (pscotti/mindeyev2)
# --------------------------------------------------------------------------------------

# Column indices of the per-trial "behav" array in the MindEye2 webdataset tars
# (see the dataset README; -1 stands for NaN).
_ME2_COCOIDX, _ME2_SUBJECT, _ME2_SESSION, _ME2_RUN, _ME2_TRIAL, _ME2_GLOBAL, _ME2_SHARED = 0, 1, 2, 3, 4, 5, 16


def _iter_mindeye2_behav(tar_paths: Sequence[str]) -> Iterator[np.ndarray]:
    for tp in tar_paths:
        with tarfile.open(tp) as tf:
            for member in tf:
                if member.name.endswith(".behav.npy"):
                    data = tf.extractfile(member).read()
                    yield np.load(io.BytesIO(data)).reshape(-1)


def read_mindeye2_trials(mindeye2_dir: Path, subject: int) -> tuple[np.ndarray, TrialTable]:
    """Read trial metadata from the webdataset tars.

    Returns (global_trial rows into the betas hdf5, TrialTable in global_trial order).
    Reads `train/` and `new_test/` (the README says never to use the old `test/`).
    Trials are de-duplicated by global trial index, so it does not matter which tar
    a trial lives in: our own split logic decides train/test from the image ID.
    """
    base = Path(mindeye2_dir) / "wds" / f"subj{subject:02d}"
    tars = sorted(glob.glob(str(base / "train" / "*.tar"))) + sorted(glob.glob(str(base / "new_test" / "*.tar")))
    if not tars:
        raise FileNotFoundError(f"no webdataset tars under {base}")
    rows: dict[int, np.ndarray] = {}
    for b in _iter_mindeye2_behav(tars):
        rows[int(b[_ME2_GLOBAL])] = b
    g = np.array(sorted(rows), dtype=np.int64)
    B = np.stack([rows[i] for i in g]).astype(np.int64)
    if (B[:, _ME2_SUBJECT] != subject).any():
        raise ValueError(f"subj{subject:02d}: tars contain trials of another subject")
    table = TrialTable(
        image_id=B[:, _ME2_COCOIDX],
        session=B[:, _ME2_SESSION],
        run=B[:, _ME2_RUN],
        trial=B[:, _ME2_TRIAL],
        shared1000=B[:, _ME2_SHARED] == 1,
    )
    return g, table


def prepare_from_mindeye2(
    mindeye2_dir: Path, processed_dir: Path, subjects: Sequence[int], zscore: bool = True,
    dtype: str = "float32", delete_raw: bool = False,
) -> None:
    """delete_raw: remove each subject's raw betas file (~1.9 GB) once it has been converted."""
    mindeye2_dir = Path(mindeye2_dir)
    shared = _shared_ids_from_array(np.load(mindeye2_dir / "shared1000.npy"))
    write_shared1000(processed_dir, shared)
    shared_set = set(shared.tolist())
    for s in subjects:
        g, table = read_mindeye2_trials(mindeye2_dir, s)
        # The authoritative definition of "test" is the shared1000 ID list.
        flag_from_ids = np.array([i in shared_set for i in table.image_id])
        if not np.array_equal(flag_from_ids, table.shared1000):
            log.warning("subj%02d: behav shared1000 flag disagrees with shared1000.npy; using the ID list", s)
        table.shared1000 = flag_from_ids
        raw_path = mindeye2_dir / f"betas_all_subj{s:02d}_fp32_renorm.hdf5"
        with h5py.File(raw_path, "r") as f:
            betas = f["betas"][:][g]
        write_subject(processed_dir, s, table, betas, zscore=zscore, dtype=dtype)
        del betas
        if delete_raw:
            raw_path.unlink()
            log.info("subj%02d: deleted raw %s", s, raw_path)


# --------------------------------------------------------------------------------------
# Preparation: official NSD release
# --------------------------------------------------------------------------------------


def prepare_from_official(
    nsd_dir: Path, processed_dir: Path, subjects: Sequence[int], zscore: bool = True, beta_scale: float = 300.0,
    dtype: str = "float32",
) -> None:
    """Build the processed layout from the official NSD files.

    Expects the standard NSD S3 layout under `nsd_dir`:
      nsddata/experiments/nsd/nsd_expdesign.mat                         (sharedix, 1-based)
      nsddata/ppdata/subjXX/behav/responses.tsv                         (SESSION RUN TRIAL 73KID)
      nsddata/ppdata/subjXX/func1pt8mm/roi/nsdgeneral.nii.gz            (1 = in ROI)
      nsddata_betas/ppdata/subjXX/func1pt8mm/betas_fithrf_GLMdenoise_RR/betas_sessionNN.hdf5
    The beta hdf5 files store int16 values = percent signal change x 300.

    NOTE: written against the documented layout but not yet run on the real files;
    the mask orientation check below guards the most likely failure.
    """
    import nibabel as nib
    from scipy.io import loadmat

    nsd_dir = Path(nsd_dir)
    design = loadmat(nsd_dir / "nsddata/experiments/nsd/nsd_expdesign.mat")
    shared = np.asarray(design["sharedix"]).reshape(-1).astype(np.int64) - 1
    write_shared1000(processed_dir, shared)
    shared_set = set(shared.tolist())

    for s in subjects:
        resp_path = nsd_dir / f"nsddata/ppdata/subj{s:02d}/behav/responses.tsv"
        with open(resp_path) as f:
            header = f.readline().strip().split("\t")
        resp = np.loadtxt(resp_path, delimiter="\t", skiprows=1)
        col = {h: i for i, h in enumerate(header)}
        session = resp[:, col["SESSION"]].astype(np.int64)
        table = TrialTable(
            image_id=resp[:, col["73KID"]].astype(np.int64) - 1,
            session=session,
            run=resp[:, col["RUN"]].astype(np.int64),
            trial=resp[:, col["TRIAL"]].astype(np.int64),
            shared1000=np.array([i - 1 in shared_set for i in resp[:, col["73KID"]].astype(np.int64)]),
        )
        mask = nib.load(nsd_dir / f"nsddata/ppdata/subj{s:02d}/func1pt8mm/roi/nsdgeneral.nii.gz").get_fdata() > 0
        beta_dir = nsd_dir / f"nsddata_betas/ppdata/subj{s:02d}/func1pt8mm/betas_fithrf_GLMdenoise_RR"
        chunks = []
        for sess in np.unique(session):
            with h5py.File(beta_dir / f"betas_session{sess:02d}.hdf5", "r") as f:
                vol = f["betas"]  # (750, *spatial)
                spatial = tuple(vol.shape[1:])
                if spatial == mask.shape:
                    m = mask
                elif spatial == mask.shape[::-1]:
                    m = mask.T  # hdf5 written from MATLAB: axes reversed
                else:
                    raise ValueError(f"mask shape {mask.shape} does not match betas {spatial}")
                data = vol[:]
            chunks.append(data.reshape(data.shape[0], -1)[:, m.reshape(-1)].astype(np.float32) / beta_scale)
        betas = np.concatenate(chunks, 0)
        write_subject(processed_dir, s, table, betas, zscore=zscore, dtype=dtype)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


class SubjectData:
    """Trial table + (lazily opened or in-memory) betas of one subject."""

    def __init__(self, processed_dir: Path, subject: int, in_memory: bool = True):
        self.subject = subject
        d = subject_dir(processed_dir, subject)
        self.table = TrialTable.load(d / "trials.csv")
        self.betas_path = d / "betas.h5"
        with h5py.File(self.betas_path, "r") as f:
            n, self.n_voxels = f["betas"].shape
            self._betas = f["betas"][:] if in_memory else None
        if n != len(self.table):
            raise ValueError(f"subj{subject:02d}: {n} beta rows vs {len(self.table)} trials")
        self._h5: h5py.File | None = None  # opened per process on first access

    def betas(self, rows: int | np.ndarray) -> np.ndarray:
        """float32 betas (files may store float16)."""
        return self._read(rows).astype(np.float32, copy=False)

    def _read(self, rows):
        if self._betas is not None:
            return self._betas[rows]
        if self._h5 is None:
            self._h5 = h5py.File(self.betas_path, "r")
        if np.isscalar(rows):
            return self._h5["betas"][int(rows)]
        uniq, inv = np.unique(np.asarray(rows), return_inverse=True)  # h5py needs increasing indices
        return self._h5["betas"][uniq][inv]

    def __getstate__(self):  # make picklable for DataLoader workers
        state = self.__dict__.copy()
        state["_h5"] = None
        return state


def load_subjects(processed_dir: Path, subjects: Sequence[int], in_memory: bool = True,
                  expected_voxels: dict | None = None) -> dict[int, SubjectData]:
    out = {}
    for s in subjects:
        sd = SubjectData(processed_dir, s, in_memory=in_memory)
        exp = (expected_voxels or {}).get(s) or (expected_voxels or {}).get(str(s))
        if exp is not None and int(exp) != sd.n_voxels:
            raise ValueError(f"subj{s:02d}: config expects {exp} voxels, files have {sd.n_voxels}")
        out[s] = sd
    return out


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------


class NSDTrialDataset(Dataset):
    """Single-trial items from several subjects.

    Each item is a dict with `subject`, `betas` (float32 [N_s]), `image_id`, `row`,
    and, when a target cache is given, `c` and `z0`. Because N_s differs per subject,
    batch with `SubjectBatchSampler` so that every batch holds a single subject.
    """

    def __init__(self, subjects: dict[int, SubjectData], rows: dict[int, np.ndarray], targets=None,
                 transform=None, aug_seed: int = 0):
        self.subjects = subjects
        self.targets = targets
        self.transform = transform
        self.aug_seed = aug_seed
        subj, r = [], []
        for s in sorted(rows):
            rr = np.asarray(rows[s], dtype=np.int64)
            subj.append(np.full(len(rr), s, dtype=np.int64))
            r.append(rr)
        self.item_subject = np.concatenate(subj) if subj else np.zeros(0, np.int64)
        self.item_row = np.concatenate(r) if r else np.zeros(0, np.int64)

    def __len__(self) -> int:
        return len(self.item_row)

    def __getitem__(self, key) -> dict:
        # key is an index, or (index, epoch) from SubjectBatchSampler(with_epoch=True). The
        # augmentation RNG is seeded by (aug_seed, epoch, index): reproducible, independent of
        # DataLoader workers and of the global RNG (needed for exact resume).
        i, epoch = key if isinstance(key, tuple) else (key, 0)
        s, row = int(self.item_subject[i]), int(self.item_row[i])
        sd = self.subjects[s]
        betas = torch.from_numpy(np.asarray(sd.betas(row), dtype=np.float32))
        if self.transform is not None:
            g = torch.Generator().manual_seed(int(np.random.SeedSequence([self.aug_seed, epoch, i]).generate_state(1)[0]))
            betas = self.transform(betas, g)
        image_id = int(sd.table.image_id[row])
        item = {"subject": s, "betas": betas, "image_id": image_id, "row": row}
        if self.targets is not None:
            item.update(self.targets.get(image_id))
        return item


class NSDTestDataset(Dataset):
    """Test items: one per (subject, shared image).

    mode="average": betas averaged over the repeats of the image (up to 3), the
                    standard evaluation setting.
    mode="single":  one item per trial (single-trial evaluation).
    """

    def __init__(self, subjects: dict[int, SubjectData], rows: dict[int, np.ndarray], targets=None,
                 mode: str = "average"):
        if mode not in ("average", "single"):
            raise ValueError(mode)
        self.subjects, self.targets, self.mode = subjects, targets, mode
        self.items: list[tuple[int, int, np.ndarray]] = []  # (subject, image_id, rows)
        for s in sorted(rows):
            table = subjects[s].table
            rr = np.asarray(rows[s], dtype=np.int64)
            if mode == "single":
                self.items += [(s, int(table.image_id[r]), np.array([r])) for r in rr]
            else:
                ids = table.image_id[rr]
                for img in np.unique(ids):
                    self.items.append((s, int(img), np.sort(rr[ids == img])))

    @property
    def item_subject(self) -> np.ndarray:
        return np.array([it[0] for it in self.items], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        s, img, rows = self.items[i]
        b = self.subjects[s].betas(rows).reshape(len(rows), -1).astype(np.float32)
        item = {"subject": s, "betas": torch.from_numpy(b.mean(0)), "image_id": img,
                "n_repeats": len(rows), "row": int(rows[0])}
        if self.targets is not None:
            item.update(self.targets.get(img))
        return item


class SubjectBatchSampler(Sampler[list[int]]):
    """Yields batches in which all items come from one subject.

    Subjects are interleaved: the per-subject batch lists are concatenated and
    shuffled, so each epoch visits every subject in proportion to its data.
    The `epoch` is mixed into the seed; call `set_epoch` each epoch.
    """

    def __init__(self, item_subject: np.ndarray, batch_size: int, shuffle: bool = True,
                 drop_last: bool = False, seed: int = 0, with_epoch: bool = False):
        self.item_subject = np.asarray(item_subject)
        self.with_epoch = with_epoch  # yield (index, epoch) pairs for per-epoch augmentation seeds
        self.batch_size, self.shuffle, self.drop_last, self.seed = batch_size, shuffle, drop_last, seed
        self.epoch = 0
        self.start_batch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def skip_batches(self, n: int) -> None:
        """Start the next iteration at batch `n` (exact mid-epoch resume, no data loading)."""
        self.start_batch = n

    def _batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        batches = []
        for s in np.unique(self.item_subject):
            idx = np.flatnonzero(self.item_subject == s)
            if self.shuffle:
                idx = rng.permutation(idx)
            for i in range(0, len(idx), self.batch_size):
                b = idx[i:i + self.batch_size]
                if self.drop_last and len(b) < self.batch_size:
                    continue
                batches.append(b.tolist())
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._batches()[self.start_batch:]
        self.start_batch = 0
        if self.with_epoch:
            batches = [[(i, self.epoch) for i in b] for b in batches]
        return iter(batches)

    def __len__(self) -> int:
        n = 0
        for s in np.unique(self.item_subject):
            k = int((self.item_subject == s).sum())
            n += k // self.batch_size if self.drop_last else -(-k // self.batch_size)
        return n


def collate(batch: list[dict]) -> dict:
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if isinstance(v[0], torch.Tensor) else torch.as_tensor(v)
    return out


# --------------------------------------------------------------------------------------
# Stimuli
# --------------------------------------------------------------------------------------


class StimulusReader:
    """Reads NSD images by 0-based 73k ID and returns float tensors in [0, 1], [3, H, W].

    Supports the official `nsd_stimuli.hdf5` (key "imgBrick", uint8 [73000,425,425,3])
    and MindEye2's `coco_images_224_float16.hdf5` (key "images", float16 [73000,3,224,224]).
    The 224 px file is too low-resolution for 768 px VAE targets; prefer the official one.
    Also reads compact subset files (see stimuli.save_image_subset) that store an
    `image_ids` dataset next to the images: IDs are then mapped to rows.
    """

    def __init__(self, path: Path, key: str):
        self.path, self.key = Path(path), key
        self._f = None
        self._pos = None

    def _ds(self):
        if self._f is None:
            self._f = h5py.File(self.path, "r")
            if "image_ids" in self._f:
                self._pos = {int(i): p for p, i in enumerate(self._f["image_ids"][:])}
        return self._f[self.key]

    def _rows(self, ids: np.ndarray) -> np.ndarray:
        self._ds()
        if self._pos is None:
            return ids
        missing = [int(i) for i in ids if int(i) not in self._pos]
        if missing:
            raise KeyError(f"{self.path} does not contain images {missing[:5]}")
        return np.array([self._pos[int(i)] for i in ids], dtype=np.int64)

    def __len__(self) -> int:
        return self._ds().shape[0]

    def get(self, ids: Sequence[int]) -> torch.Tensor:
        rows = self._rows(np.asarray(ids, dtype=np.int64))
        uniq, inv = np.unique(rows, return_inverse=True)
        raw = self._ds()[uniq]  # h5py needs strictly increasing indices
        x = torch.from_numpy(np.ascontiguousarray(raw))
        if x.shape[-1] == 3 and x.shape[1] != 3:  # HWC
            x = x.permute(0, 3, 1, 2)
        x = x.float()
        if raw.dtype == np.uint8:
            x = x / 255.0
        return x[torch.from_numpy(inv)].clamp(0, 1)

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f, self._pos = None, None

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_f"] = None
        d["_pos"] = None
        return d
