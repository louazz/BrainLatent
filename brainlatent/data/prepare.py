"""Prepare NSD into the processed layout, build the deterministic splits, store test images.

    python -m brainlatent.data.prepare                                   # data + splits (+ test_images if remote)
    python -m brainlatent.data.prepare --steps splits
    python -m brainlatent.data.prepare --extra configs/lean.yaml          # low-disk mode
    python -m brainlatent.data.prepare --debug                            # synthetic data

Steps (`--steps`, comma-separated):
  data         raw betas -> processed/nsd/subjXX (subjects already processed are skipped)
  splits       train/val/test/calibration split file, leakage-checked
  test_images  (data.stimuli.source=remote) download only the shared test images (~0.5 GB)

`data.source`:  mindeye2 (pscotti/mindeyev2) | official (NSD S3 files) | synthetic (tests/debug)
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from brainlatent.data.nsd import TrialTable, load_shared1000, prepare_from_mindeye2, prepare_from_official, \
    resolve, subject_dir
from brainlatent.data.splits import SplitConfig, Splits, load_or_build_splits
from brainlatent.utils.config import Config, config_from_args, make_parser, save_config

log = logging.getLogger(__name__)


def splits_path(cfg: Config) -> Path:
    sc = SplitConfig.from_cfg(cfg.splits)
    return resolve(cfg.data.root, cfg.splits.dir) / f"{sc.name()}.json"


def log_free_space(path: Path) -> None:
    path = Path(path)
    while not path.exists():
        path = path.parent
    log.info("free disk space at %s: %.1f GB", path, shutil.disk_usage(path).free / 1e9)


def prepare_data(cfg: Config) -> None:
    d = cfg.data
    processed = resolve(d.root, d.processed_dir)
    dtype = d.get("betas_dtype", "float32")
    todo = [s for s in d.subjects
            if d.get("overwrite") or not (subject_dir(processed, s) / "betas.h5").exists()]
    skipped = sorted(set(d.subjects) - set(todo))
    if skipped and d.source != "synthetic":
        log.info("already processed, skipping: %s (data.overwrite=true to redo)", skipped)
    if d.source == "mindeye2":
        if todo:
            prepare_from_mindeye2(resolve(d.root, d.raw.mindeye2_dir), processed, todo, d.zscore_per_session,
                                  dtype=dtype, delete_raw=bool(d.get("delete_raw", False)))
    elif d.source == "official":
        if todo:
            prepare_from_official(resolve(d.root, d.raw.official_dir), processed, todo, d.zscore_per_session,
                                  dtype=dtype)
    elif d.source == "synthetic":
        from brainlatent.data.synthetic import make_synthetic_nsd

        make_synthetic_nsd(Path(d.root), processed_dir=d.processed_dir, stimuli_path=d.stimuli.path,
                           subjects=d.subjects, **(d.get("synthetic") or {}))
    else:
        raise ValueError(f"unknown data.source '{d.source}'")


def get_splits(cfg: Config, rebuild: bool = False) -> Splits:
    """Load (or build once and save) the split file for this config. Always leakage-checked."""
    processed = resolve(cfg.data.root, cfg.data.processed_dir)
    tables = {s: TrialTable.load(subject_dir(processed, s) / "trials.csv") for s in cfg.data.subjects}
    return load_or_build_splits(splits_path(cfg), tables, load_shared1000(processed),
                                SplitConfig.from_cfg(cfg.splits), rebuild=rebuild)


def test_image_ids(cfg: Config) -> np.ndarray:
    """Shared test images seen by at least one configured subject."""
    processed = resolve(cfg.data.root, cfg.data.processed_dir)
    shared = load_shared1000(processed)
    seen = np.unique(np.concatenate([TrialTable.load(subject_dir(processed, s) / "trials.csv").image_id
                                     for s in cfg.data.subjects]))
    return np.intersect1d(shared, seen)


def save_test_images(cfg: Config) -> Path | None:
    from brainlatent.data.stimuli import remote_reader, save_image_subset, test_images_path

    if cfg.data.stimuli.get("source", "local") != "remote":
        log.info("test_images: stimuli are local; nothing to do")
        return None
    ids = test_image_ids(cfg)
    return save_image_subset(remote_reader(cfg), ids, test_images_path(cfg))


def main(argv=None) -> None:
    ap = make_parser(__doc__, "configs/data.yaml")
    ap.add_argument("--steps", default=None, help="comma list of: data, splits, test_images")
    ap.add_argument("--rebuild-splits", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = config_from_args(args)
    default = "data,splits" + (",test_images" if cfg.data.stimuli.get("source") == "remote" else "")
    steps = set((args.steps or default).split(","))
    unknown = steps - {"data", "splits", "test_images"}
    if unknown:
        raise ValueError(f"unknown steps {sorted(unknown)}")
    log_free_space(resolve(cfg.data.root, "."))
    if "data" in steps:
        prepare_data(cfg)
        save_config(cfg, resolve(cfg.data.root, cfg.data.processed_dir) / "prepare_config.yaml")
    if "splits" in steps:
        sp = get_splits(cfg, rebuild=args.rebuild_splits)
        for s in sp.all_subjects:
            d = sp.subjects[s]
            log.info("subj%02d  train %6d  val %5d  test %5d trials", s, len(d["train"]), len(d["val"]),
                     len(d["test"]))
        for m, d in sp.calibration.items():
            log.info("stage3 subj%02d %s min: calib train %d / val %d trials", sp.holdout_subject, m,
                     len(d["train"]), len(d["val"]))
        log.info("splits OK (no leakage): %s", splits_path(cfg))
    if "test_images" in steps:
        save_test_images(cfg)
    log_free_space(resolve(cfg.data.root, "."))


if __name__ == "__main__":
    main()
