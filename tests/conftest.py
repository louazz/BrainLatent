from __future__ import annotations

from pathlib import Path

import pytest

from brainlatent.utils.config import load_config

REPO = Path(__file__).resolve().parents[1]


def make_debug_cfg(root: Path, *overrides: str):
    return load_config(REPO / "configs/debug_data.yaml", [f"data.root={root}", *overrides])


@pytest.fixture(scope="session")
def debug_data(tmp_path_factory):
    """Synthetic NSD (subjects 1,2,5,7; holdout 7) prepared, split and cached once per session."""
    from brainlatent.data.cache_targets import cache_targets, image_ids_for_subjects, targets_path
    from brainlatent.data.nsd import StimulusReader, resolve
    from brainlatent.data.prepare import get_splits, prepare_data
    from brainlatent.models.generator_backend import build_backend

    root = tmp_path_factory.mktemp("debug_data")
    cfg = make_debug_cfg(root)
    prepare_data(cfg)
    splits = get_splits(cfg)
    processed = resolve(cfg.data.root, cfg.data.processed_dir)
    backend = build_backend(cfg.backend)
    stim = StimulusReader(resolve(cfg.data.root, cfg.data.stimuli.path), cfg.data.stimuli.key)
    cache_targets(backend, stim, image_ids_for_subjects(processed, cfg.data.subjects), targets_path(cfg),
                  batch_size=8)
    return {"cfg": cfg, "splits": splits, "processed": processed, "backend": backend, "stimuli": stim}
