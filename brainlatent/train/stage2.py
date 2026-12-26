"""Stage 2: align fMRI to the generator's latents (CLIP embedding c, VAE latent z0).

    python -m brainlatent.train.stage2 --config configs/stage2.yaml [key=value ...]
    python -m brainlatent.train.stage2 --debug

Initialised from Stage 1 (adapters + encoder). Trainable: adapters, encoder (lower LR),
both heads, the InfoNCE temperature. Augmentation: voxel dropout + Gaussian noise on
betas; optional BiMixCo mixup for the first `mixco.until_frac` of training.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from brainlatent.data.transforms import build_beta_augment
from brainlatent.losses import AlignmentLoss, retrieval_top1, sample_mix
from brainlatent.models.brain_model import build_brain_model, count_parameters
from brainlatent.train.common import (DataBundle, Trainer, batch_subject, config_from_args, make_loader, make_parser,
                                      resolve_output, setup_run)
from brainlatent.utils.checkpoint import load_checkpoint, load_weights

log = logging.getLogger(__name__)


class AlignmentStep:
    """Training step shared by Stage 2 and Stage 3."""

    def __init__(self, cfg, total_steps: int):
        self.loss = AlignmentLoss(cfg.loss)
        m = cfg.get("mixco") or {}
        self.mix_enabled = bool(m.get("enabled", False))
        self.mix_alpha, self.mix_prob = float(m.get("alpha", 0.15)), float(m.get("prob", 0.5))
        self.mix_until = int(float(m.get("until_frac", 0.33)) * total_steps)

    def __call__(self, model, batch, step: int):
        s = batch_subject(batch)
        betas = batch["betas"]
        mix = None
        if self.mix_enabled and step < self.mix_until and len(betas) > 1:
            mix = sample_mix(len(betas), self.mix_alpha, self.mix_prob, betas.device)
            betas = mix.mix(betas)
        raw = model.module if hasattr(model, "module") else model
        out = model(betas, s)
        total, logs = self.loss(raw, out, batch["c"], batch["z0"], mix)
        return total, {k: v.detach() if torch.is_tensor(v) else v for k, v in logs.items()}


def alignment_eval(loss_fn: AlignmentLoss):
    @torch.no_grad()
    def run(model, loader):
        dev = next(model.parameters()).device
        sums, n = {}, 0
        preds, targets, ids = {}, {}, {}
        for batch in loader:
            s = batch_subject(batch)
            betas, c, z0 = (batch[k].to(dev) for k in ("betas", "c", "z0"))
            out = model(betas, s)
            _, logs = loss_fn(model, out, c, z0)
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + float(v) * len(betas)
            n += len(betas)
            preds.setdefault(s, []).append(out["c_hat"].float())
            targets.setdefault(s, []).append(c.float())
            ids.setdefault(s, []).append(batch["image_id"].to(dev))
        res = {k: v / max(n, 1) for k, v in sums.items()}
        fwd, bwd, cos = [], [], []
        for s in preds:
            # average repeats of the same image: identical targets would make retrieval ill-posed
            p, t, img = torch.cat(preds[s]), torch.cat(targets[s]), torch.cat(ids[s])
            uniq, inv = torch.unique(img, return_inverse=True)
            p = torch.zeros(len(uniq), p.shape[1], device=dev).index_add_(0, inv, p) / \
                torch.bincount(inv, minlength=len(uniq)).unsqueeze(1)
            t = torch.zeros(len(uniq), t.shape[1], device=dev).index_add_(0, inv, t) / \
                torch.bincount(inv, minlength=len(uniq)).unsqueeze(1)
            f, b = retrieval_top1(p, t)
            fwd.append(f)
            bwd.append(b)
            cos.append(F.cosine_similarity(p, t).mean().item())
        res.update({"retrieval_fwd": sum(fwd) / len(fwd), "retrieval_bwd": sum(bwd) / len(bwd),
                    "c_cosine": sum(cos) / len(cos)})
        return res

    return run


def init_from_stage1(model, cfg, subjects) -> None:
    path = cfg.stage2.get("init_from")
    if not path:
        log.warning("stage2.init_from not set: training from scratch")
        return
    p = resolve_output(cfg, path)
    if not p.exists():
        if cfg.stage2.get("require_init", True):
            raise FileNotFoundError(f"Stage 1 checkpoint {p} not found (set stage2.require_init=false to skip)")
        log.warning("Stage 1 checkpoint %s not found: training from scratch", p)
        return
    ck = load_checkpoint(p)
    s1_nvox = {int(k): v for k, v in ck["meta"]["n_voxels"].items()}
    missing_subj = [s for s in subjects if s not in s1_nvox]
    if missing_subj:
        log.warning("Stage 1 has no adapters for subjects %s: they start from random init", missing_subj)
    for s in subjects:
        if s in s1_nvox and s1_nvox[s] != model.adapters[s].n_voxels:
            raise ValueError(f"subj{s:02d}: Stage 1 has {s1_nvox[s]} voxels, data has {model.adapters[s].n_voxels}")
    prefixes = ["encoder."] + [f"adapters.adapters.subj{s:02d}." for s in subjects if s in s1_nvox]
    if model.adapters.shared_up is not None:
        prefixes.append("adapters.shared_up.")
    load_weights(model, ck["model"], prefixes=prefixes, strict=True)
    log.info("initialised encoder + adapters from %s", p)


def main(argv=None):
    args = make_parser(__doc__, "configs/stage2.yaml").parse_args(argv)
    cfg = config_from_args(args)
    out = setup_run(cfg)
    data = DataBundle(cfg, need_targets=True)
    subjects = data.splits.stage_subjects("stage2")
    n_vox = data.n_voxels(subjects)
    aug = build_beta_augment(cfg.get("augment"))
    train_ds = data.trial_dataset(data.splits.rows("stage2", "train"), transform=aug, what="stage2 train")
    val_ds = data.trial_dataset(data.splits.rows("stage2", "val"), what="stage2 val")
    tc = data.targets
    model = build_brain_model(cfg.model, n_vox, tc.clip_dim, tc.latent_shape)
    init_from_stage1(model, cfg, subjects)
    if model.semantic_head.prior is not None:
        import numpy as np

        model.semantic_head.prior.c_std.fill_(float(np.std(tc._c.astype(np.float32))) if tc._c is not None else 1.0)
    log.info("Stage 2 subjects %s, params %.1fM", subjects, count_parameters(model) / 1e6)

    t = cfg.train
    train_loader = make_loader(train_ds, int(t.batch_size), True, int(cfg.seed), int(t.num_workers), drop_last=True)
    val_loader = make_loader(val_ds, int(t.eval_batch_size or t.batch_size), False, 0, 0)
    total = int(t.get("max_steps") or 0) or len(train_loader) * int(t.epochs)
    step = AlignmentStep(cfg, total)
    lr_by_prefix = {"encoder.": float(t.lr) * float(t.encoder_lr_mult),
                    "adapters.": float(t.lr) * float(t.get("adapter_lr_mult", t.encoder_lr_mult))}
    meta = {"stage": "stage2", "trained_subjects": subjects, "n_voxels": n_vox, "clip_dim": tc.clip_dim,
            "latent_shape": list(tc.latent_shape), "backend": tc.backend, "resolution": tc.resolution,
            "split": data.splits.meta["name"], "holdout_subject": data.splits.holdout_subject}
    trainer = Trainer(cfg, model, out, step, alignment_eval(step.loss), meta, lr_by_prefix)
    state = trainer.fit(train_loader, val_loader)
    log.info("Stage 2 done: best %s = %s -> %s", trainer.monitor, state["best"], out / "best.pt")
    return out


if __name__ == "__main__":
    main()
