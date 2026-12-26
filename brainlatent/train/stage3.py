"""Stage 3: calibrate a NEW subject by training only its adapter A_new.

    python -m brainlatent.train.stage3 --config configs/stage3.yaml [key=value ...]
    python -m brainlatent.train.stage3 --debug

Requires Stage 1 and 2 to have been run with the same `splits.holdout_subject` (the
hold-out subject must not be among the Stage 2 checkpoint's subjects; checked). For every
budget in `stage3.minutes` it trains a fresh A_new on the first N minutes of that
subject's data (see splits.py) and writes
    {output_root}/{run_name}/subjXX_{m}min/best.pt
plus a quick, diffusion-free test evaluation of each budget (c_hat retrieval, CLIP cosine,
z0 MSE) to {output_root}/{run_name}/scaling_quick.csv and a scaling plot.
Full image metrics per budget: run reconstruct.py + evaluate.py on each checkpoint
(scripts/run_all.sh does this), then `python -m brainlatent.eval.scaling`.
"""

from __future__ import annotations

import csv
import logging

import numpy as np
import torch
import torch.nn.functional as F

from brainlatent.data.transforms import build_beta_augment
from brainlatent.eval.metrics import retrieval_accuracy
from brainlatent.models.adapter import subject_key
from brainlatent.models.brain_model import BrainLatentModel, build_brain_model, count_parameters
from brainlatent.train.common import (DataBundle, Trainer, clone_cfg, config_from_args, make_loader,
                                      make_parser, resolve_output, setup_run)
from brainlatent.train.stage2 import AlignmentStep, alignment_eval
from brainlatent.utils.checkpoint import load_checkpoint
from brainlatent.utils.config import Config

log = logging.getLogger(__name__)


def freeze_all_but_adapter(model: BrainLatentModel, subject: int) -> list[str]:
    model.requires_grad_(False)
    model.adapters[subject].requires_grad_(True)
    model.frozen_in_eval = True
    names = assert_only_adapter_trainable(model, subject)
    return names


def assert_only_adapter_trainable(model, subject: int) -> list[str]:
    prefix = f"adapters.adapters.{subject_key(subject)}."
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n in names if not n.startswith(prefix)]
    if bad or not names:
        raise AssertionError(f"Stage 3 must train only {prefix}*; trainable: {bad or 'nothing'}")
    return names


def build_stage3_model(ck: dict, holdout: int, n_vox_new: int) -> BrainLatentModel:
    meta = ck["meta"]
    trained = [int(s) for s in meta["trained_subjects"]]
    if holdout in trained:
        raise ValueError(f"subject {holdout} was used in Stage 2 ({trained}); rerun Stages 1-2 with "
                         f"splits.holdout_subject={holdout}")
    n_vox = {int(k): v for k, v in meta["n_voxels"].items()}
    n_vox[holdout] = n_vox_new
    model = build_brain_model(Config(ck["config"]["model"]), n_vox, meta["clip_dim"], tuple(meta["latent_shape"]))
    res = model.load_state_dict(ck["model"], strict=False)
    new_prefix = f"adapters.adapters.{subject_key(holdout)}."
    if res.unexpected_keys or any(not k.startswith(new_prefix) for k in res.missing_keys):
        raise KeyError(f"unexpected checkpoint mismatch: missing {res.missing_keys[:5]}, "
                       f"unexpected {res.unexpected_keys[:5]}")
    return model


@torch.no_grad()
def quick_test_eval(model, dataset, device, n_candidates=300, n_draws=30) -> dict:
    model.eval().to(device)
    c_hat, c, z_err = [], [], []
    for i in range(len(dataset)):
        it = dataset[i]
        out = model(it["betas"].unsqueeze(0).to(device), it["subject"])
        c_hat.append(out["c_hat"][0].float().cpu())
        c.append(it["c"])
        z_err.append(F.mse_loss(out["z_hat"][0].float().cpu(), it["z0"]).item())
    c_hat, c = torch.stack(c_hat), torch.stack(c)
    fwd, bwd = retrieval_accuracy(c_hat.numpy(), c.numpy(), n_candidates, n_draws)
    return {"retrieval_image": fwd, "retrieval_brain": bwd, "c_cosine": F.cosine_similarity(c_hat, c).mean().item(),
            "z_mse": float(np.mean(z_err)), "n_test": len(dataset)}


def main(argv=None):
    args = make_parser(__doc__, "configs/stage3.yaml").parse_args(argv)
    cfg = config_from_args(args)
    root_out = setup_run(cfg)
    data = DataBundle(cfg, need_targets=True)
    holdout = data.splits.holdout_subject
    if holdout is None:
        raise ValueError("Stage 3 needs splits.holdout_subject (and Stages 1-2 trained with it)")
    ck = load_checkpoint(resolve_output(cfg, cfg.stage3.init_from))
    if ck["meta"].get("holdout_subject") not in (None, holdout):
        raise ValueError(f"Stage 2 checkpoint was trained with holdout {ck['meta'].get('holdout_subject')}")
    aug = build_beta_augment(cfg.get("augment"))
    test_ds = data.test_dataset({holdout: data.splits.rows("stage3", "test")[holdout]})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    minutes = cfg.stage3.minutes
    available = [float(m) for m in data.splits.meta["calibration"]["minutes"]]
    results = []
    for m in minutes:
        if float(m) not in available:
            raise ValueError(f"{m} min not in splits.calibration.minutes {available}")
        run_cfg = clone_cfg(cfg)
        run_cfg.run_name = f"{cfg.run_name}/{subject_key(holdout)}_{float(m):g}min"
        out = setup_run(run_cfg)
        train_rows = data.splits.rows("stage3", "train", minutes=m)
        val_rows = data.splits.rows("stage3", "val", minutes=m)
        train_ds = data.trial_dataset(train_rows, transform=aug, what=f"stage3 {m}min train")
        val_ds = data.trial_dataset(val_rows, what=f"stage3 {m}min val")
        model = build_stage3_model(ck, holdout, data.subjects[holdout].n_voxels)
        names = freeze_all_but_adapter(model, holdout)
        log.info("Stage 3 subj%02d, %g min: %d train / %d val trials; trainable %d tensors, %.2fM params", holdout,
                 float(m), len(train_ds), len(val_ds), len(names), count_parameters(model, True) / 1e6)
        t = run_cfg.train
        bs = min(int(t.batch_size), len(train_ds))
        train_loader = make_loader(train_ds, bs, True, int(cfg.seed), int(t.num_workers), drop_last=True)
        val_loader = make_loader(val_ds, int(t.get("eval_batch_size") or bs), False, 0, 0) if len(val_ds) else None
        total = int(t.get("max_steps") or 0) or len(train_loader) * int(t.epochs)
        step = AlignmentStep(run_cfg, total)
        meta = dict(ck["meta"], stage="stage3", trained_subjects=[holdout], calibration_minutes=float(m),
                    n_voxels={**{int(k): v for k, v in ck["meta"]["n_voxels"].items()},
                              holdout: data.subjects[holdout].n_voxels},
                    stage2_subjects=ck["meta"]["trained_subjects"], init_from=str(cfg.stage3.init_from))
        trainer = Trainer(run_cfg, model, out, step, alignment_eval(step.loss), meta)
        trainer.fit(train_loader, val_loader)
        assert_only_adapter_trainable(trainer.acc.unwrap_model(trainer.model), holdout)
        best = load_checkpoint(out / "best.pt")
        model.load_state_dict(best["model"])
        q = quick_test_eval(model, test_ds, device, int(cfg.stage3.get("retrieval_candidates", 300)),
                            int(cfg.stage3.get("retrieval_draws", 30)))
        q.update({"subject": holdout, "minutes": float(m), "n_train_trials": len(train_ds),
                  "checkpoint": str(out / "best.pt")})
        log.info("subj%02d %g min test: %s", holdout, float(m),
                 "  ".join(f"{k}={v:.3f}" for k, v in q.items() if isinstance(v, float)))
        results.append(q)
    from brainlatent.utils.logging import setup_logging

    setup_logging(root_out)  # per-budget runs redirected the log file
    path = root_out / "scaling_quick.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    from brainlatent.eval.report import plot_scaling

    plot_scaling([r["minutes"] for r in results],
                 {k: [r[k] for r in results] for k in ("retrieval_image", "retrieval_brain", "c_cosine", "z_mse")},
                 root_out / "scaling_quick.png", f"subj{holdout:02d}: test metrics vs calibration data")
    log.info("data-scaling results: %s", path)
    return root_out


if __name__ == "__main__":
    main()
