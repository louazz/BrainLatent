"""Stage 1: self-supervised masked-autoencoder pretraining on fMRI only.

    python -m brainlatent.train.stage1 --config configs/stage1.yaml [key=value ...]
    python -m brainlatent.train.stage1 --debug

Input: betas of the training trials of all Stage 1 subjects (no images, no test trials,
not the Stage 3 hold-out subject). Loss: MSE on masked voxel groups (see mae_decoder.py).
Trainable: adapters, encoder, MAE decoder. Output: {output_root}/{run_name}/best.pt.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from brainlatent.data.pretrain_sources import load_pretrain_sources
from brainlatent.models.brain_model import build_mae_model, count_parameters
from brainlatent.train.common import (DataBundle, Trainer, batch_subject, config_from_args, make_loader, make_parser,
                                      setup_run)

log = logging.getLogger(__name__)


def mae_step(model, batch, step: int = 0):
    out = model(batch["betas"], batch_subject(batch))
    return out["loss"], {"loss": out["loss"].detach()}


@torch.no_grad()
def mae_eval(model, loader, seed: int = 1234):
    """Masked MSE with a fixed masking seed, so validation is comparable across steps."""
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    tot, n = 0.0, 0
    for batch in loader:
        betas = batch["betas"].to(next(model.parameters()).device)
        out = model(betas, batch_subject(batch), generator=g)
        tot += out["loss"].item() * len(betas)
        n += len(betas)
    return {"loss": tot / max(n, 1)}


def main(argv=None):
    args = make_parser(__doc__, "configs/stage1.yaml").parse_args(argv)
    cfg = config_from_args(args)
    out = setup_run(cfg)
    data = DataBundle(cfg, need_targets=False)
    subjects = data.splits.stage_subjects("stage1")
    train_rows, val_rows = data.splits.rows("stage1", "train"), data.splits.rows("stage1", "val")
    n_vox = data.n_voxels(subjects)
    train_ds = data.trial_dataset(train_rows, targets=False, what="stage1 train")
    val_ds = data.trial_dataset(val_rows, targets=False, what="stage1 val")

    extra = load_pretrain_sources(cfg.stage1.get("extra_sources"), cfg)
    if extra:
        from torch.utils.data import ConcatDataset

        from brainlatent.data.nsd import NSDTrialDataset

        parts = [train_ds]
        for src in extra:
            parts.append(NSDTrialDataset(src.subjects, src.rows))
            n_vox.update({s: sd.n_voxels for s, sd in src.subjects.items()})
        item_subject = np.concatenate([p.item_subject for p in parts])
        train_ds = ConcatDataset(parts)
        train_ds.item_subject = item_subject

    model = build_mae_model(cfg.model, n_vox)
    log.info("Stage 1 subjects %s, voxels %s, params %.1fM", subjects, n_vox, count_parameters(model) / 1e6)
    t = cfg.train
    train_loader = make_loader(train_ds, int(t.batch_size), True, int(cfg.seed), int(t.num_workers), drop_last=True)
    val_loader = make_loader(val_ds, int(t.batch_size), False, 0, 0)
    meta = {"stage": "stage1", "trained_subjects": sorted(n_vox), "n_voxels": n_vox,
            "split": data.splits.meta["name"], "holdout_subject": data.splits.holdout_subject}
    trainer = Trainer(cfg, model, out, mae_step, mae_eval, meta)
    state = trainer.fit(train_loader, val_loader)
    log.info("Stage 1 done: best %s = %s -> %s", trainer.monitor, state["best"], out / "best.pt")
    return out


if __name__ == "__main__":
    main()
