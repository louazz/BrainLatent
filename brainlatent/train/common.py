"""Shared training machinery: CLI/config, data building, a resumable Accelerate trainer.

Config resolution order (later wins):
    stage config (+ its _base_ files) -> --extra files -> [--debug: configs/debug.yaml
    -> the stage's `debug_overrides`] -> command-line key=value overrides
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from brainlatent.data.nsd import (NSDTestDataset, NSDTrialDataset, SubjectBatchSampler, collate, load_shared1000,
                                  load_subjects, resolve)
from brainlatent.data.splits import Splits
from brainlatent.utils.checkpoint import load_checkpoint, save_checkpoint, set_rng_state
from brainlatent.utils.config import Config, save_config
from brainlatent.utils.config import config_from_args, make_parser, resolve_config

_REEXPORTED = (config_from_args, make_parser, resolve_config)  # entry points import these from here
from brainlatent.utils.logging import MetricLogger, setup_logging
from brainlatent.utils.seed import seed_everything, worker_init_fn

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------


def output_dir(cfg: Config) -> Path:
    return resolve(".", cfg.output_root) / cfg.run_name


def resolve_output(cfg: Config, p: str | Path) -> Path:
    """Paths like 'stage1/best.pt' are relative to output_root."""
    return resolve(resolve(".", cfg.output_root), p)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def ensure_data(cfg: Config) -> None:
    """In debug mode, build the synthetic dataset + splits + target cache if missing.
    Runs with isolated RNG state so a first run (which builds the data) and later runs
    initialise models identically."""
    import random

    np_state, py_state = np.random.get_state(), random.getstate()
    with torch.random.fork_rng(devices=[]):
        _ensure_data(cfg)
    np.random.set_state(np_state)
    random.setstate(py_state)


def _ensure_data(cfg: Config) -> None:
    from brainlatent.data.cache_targets import cache_targets, image_ids_for_subjects, targets_path
    from brainlatent.data.nsd import StimulusReader
    from brainlatent.data.prepare import get_splits, prepare_data
    from brainlatent.models.generator_backend import build_backend

    processed = resolve(cfg.data.root, cfg.data.processed_dir)
    if not (processed / "shared1000.npy").exists():
        if cfg.data.source != "synthetic":
            raise FileNotFoundError(f"{processed} not prepared; run `python -m brainlatent.data.prepare` first")
        prepare_data(cfg)
    get_splits(cfg)
    tp = targets_path(cfg)
    if not tp.exists() and cfg.data.source == "synthetic":
        stim = StimulusReader(resolve(cfg.data.root, cfg.data.stimuli.path), cfg.data.stimuli.key)
        cache_targets(build_backend(cfg.backend), stim, image_ids_for_subjects(processed, cfg.data.subjects), tp,
                      batch_size=int(cfg.cache.batch_size))


class DataBundle:
    def __init__(self, cfg: Config, need_targets: bool):
        from brainlatent.data.cache_targets import TargetCache, targets_path
        from brainlatent.data.prepare import get_splits

        ensure_data(cfg)
        self.processed = resolve(cfg.data.root, cfg.data.processed_dir)
        self.splits: Splits = get_splits(cfg)
        self.shared = load_shared1000(self.processed)
        self.subjects = load_subjects(self.processed, cfg.data.subjects, in_memory=cfg.data.in_memory,
                                      expected_voxels=cfg.data.get("expected_voxels"))
        self.targets = TargetCache(targets_path(cfg), in_memory=cfg.cache.get("in_memory", True)) \
            if need_targets else None

    def n_voxels(self, subjects) -> dict[int, int]:
        return {s: self.subjects[s].n_voxels for s in subjects}

    def assert_no_test_images(self, rows: dict[int, np.ndarray], what: str) -> None:
        """Runtime guard on top of the split checks: training rows never show a test image."""
        for s, r in rows.items():
            bad = np.isin(self.subjects[s].table.image_id[r], self.shared)
            if bad.any():
                raise AssertionError(f"{what}: subj{s:02d} has {int(bad.sum())} trials of shared test images")

    def trial_dataset(self, rows, transform=None, targets: bool = True, what: str = "train") -> NSDTrialDataset:
        self.assert_no_test_images(rows, what)
        return NSDTrialDataset(self.subjects, rows, self.targets if targets else None, transform)

    def test_dataset(self, rows, mode: str = "average") -> NSDTestDataset:
        return NSDTestDataset(self.subjects, rows, self.targets, mode)


def make_loader(dataset, batch_size: int, shuffle: bool, seed: int, num_workers: int = 0,
                drop_last: bool = False) -> DataLoader:
    with_epoch = isinstance(dataset, NSDTrialDataset) and dataset.transform is not None
    if with_epoch:
        dataset.aug_seed = seed
    sampler = SubjectBatchSampler(dataset.item_subject, batch_size, shuffle=shuffle, drop_last=drop_last, seed=seed,
                                  with_epoch=with_epoch)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, num_workers=num_workers,
                      worker_init_fn=worker_init_fn, persistent_workers=num_workers > 0,
                      pin_memory=torch.cuda.is_available())


def batch_subject(batch: dict) -> int:
    s = batch["subject"]
    assert bool((s == s[0]).all()), "a batch must contain a single subject"
    return int(s[0])


# --------------------------------------------------------------------------------------
# Optimisation
# --------------------------------------------------------------------------------------


def param_groups(model: nn.Module, base_lr: float, weight_decay: float, lr_by_prefix: dict | None = None):
    """AdamW groups: no decay for biases/norms/embeddings/temperature; per-prefix learning rates."""
    lr_by_prefix = lr_by_prefix or {}
    groups: dict[tuple[float, float], list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = base_lr
        for prefix, plr in lr_by_prefix.items():
            if name.startswith(prefix):
                lr = float(plr)
        no_decay = p.ndim <= 1 or name.endswith(("pos_embed", "mask_token", "query")) or "logit_scale" in name
        key = (lr, 0.0 if no_decay else weight_decay)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": lr, "initial_lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def warmup_cosine(optimizer, warmup: int, total: int, min_ratio: float = 0.01):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------


StepFn = Callable[[nn.Module, dict, int], tuple[torch.Tensor, dict]]  # (model, batch, global step)
EvalFn = Callable[[nn.Module, DataLoader], dict]


class Trainer:
    """Epoch loop with AMP, grad accumulation/clipping, eval, best/last checkpoints, resume.

    Validation runs on the main process with the unwrapped model (val sets are small),
    which keeps metrics exact under multi-GPU without gathering.
    """

    def __init__(self, cfg: Config, model: nn.Module, out_dir: Path, step_fn: StepFn, eval_fn: EvalFn,
                 meta: dict, lr_by_prefix: dict | None = None):
        from accelerate import Accelerator

        t = cfg.train
        mp = t.get("mixed_precision", "no")
        if mp != "no" and not torch.cuda.is_available():
            mp = "no"
        log_with = "wandb" if t.get("wandb", {}).get("enabled") else None
        self.acc = Accelerator(mixed_precision=mp, gradient_accumulation_steps=int(t.get("grad_accum", 1)),
                               log_with=log_with, cpu=not torch.cuda.is_available())
        if log_with:
            self.acc.init_trackers(t.wandb.get("project", "brainlatent"), config=cfg.to_dict(),
                                   init_kwargs={"wandb": {"name": cfg.run_name}})
        self.cfg, self.out_dir, self.meta = cfg, Path(out_dir), meta
        self.step_fn, self.eval_fn = step_fn, eval_fn
        self.monitor, self.mode = t.get("monitor", "val/loss"), t.get("monitor_mode", "min")
        self.model = model
        self.optimizer = torch.optim.AdamW(
            param_groups(model, float(t.lr), float(t.get("weight_decay", 0.05)), lr_by_prefix),
            betas=tuple(t.get("betas", (0.9, 0.95))))
        self.metrics = MetricLogger(self.out_dir, self.acc, use_tracker=bool(log_with))
        self.state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best": None}
        self._pending_rng = None

    # -- checkpoint helpers -------------------------------------------------------------

    def _meta(self):
        return dict(self.meta, step=self.state["step"], epoch=self.state["epoch"], best=self.state["best"],
                    monitor=self.monitor)

    def save(self, name: str, full: bool) -> None:
        if not self.acc.is_main_process:
            return
        model = self.acc.unwrap_model(self.model)
        save_checkpoint(self.out_dir / name, model, self._meta(), self.cfg.to_dict(),
                        self.optimizer if full else None, self.scheduler if full else None,
                        dict(self.state) if full else None)

    def try_resume(self) -> bool:
        path = self.out_dir / "last.pt"
        if not (self.cfg.train.get("resume", True) and path.exists()):
            return False
        ck = load_checkpoint(path)
        self.acc.unwrap_model(self.model).load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        self.state.update(ck["trainer_state"])
        # Restored right before the first resumed step: creating the DataLoader iterator
        # consumes a global random draw, which must not shift the restored stream.
        self._pending_rng = ck.get("rng")
        log.info("resumed from %s at step %d (epoch %d, batch %d)", path, self.state["step"], self.state["epoch"],
                 self.state["batch_in_epoch"])
        return True

    def _improved(self, value: float) -> bool:
        best = self.state["best"]
        return best is None or (value < best if self.mode == "min" else value > best)

    # -- main loop ----------------------------------------------------------------------

    def evaluate(self, val_loader) -> dict:
        if not self.acc.is_main_process or val_loader is None:
            return {}
        model = self.acc.unwrap_model(self.model)
        was_training = model.training
        model.eval()
        with torch.no_grad(), self.acc.autocast():
            res = self.eval_fn(model, val_loader)
        model.train(was_training)
        return {f"val/{k}": float(v) for k, v in res.items()}

    def _validate_and_checkpoint(self, val_loader) -> None:
        if self.state.get("last_eval_step") == self.state["step"]:
            return
        self.state["last_eval_step"] = self.state["step"]
        res = self.evaluate(val_loader)
        if self.acc.is_main_process and res:
            self.metrics.log(res, self.state["step"])
            log.info("step %d  %s", self.state["step"], "  ".join(f"{k}={v:.4f}" for k, v in res.items()))
            v = res.get(self.monitor)
            if v is not None and math.isfinite(v) and self._improved(v):
                self.state["best"] = v
                self.save("best.pt", full=False)
                log.info("new best %s = %.5f", self.monitor, v)
        self.save("last.pt", full=True)
        self.acc.wait_for_everyone()

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None) -> dict:
        t = self.cfg.train
        steps_per_epoch = math.ceil(len(train_loader) / int(t.get("grad_accum", 1)))
        total = int(t.get("max_steps") or 0) or steps_per_epoch * int(t.epochs)
        self.scheduler = warmup_cosine(self.optimizer, int(t.get("warmup_steps", 0)), total,
                                       float(t.get("min_lr_ratio", 0.01)))
        self.try_resume()
        sampler = train_loader.batch_sampler
        self.model, self.optimizer, train_loader = self.acc.prepare(self.model, self.optimizer, train_loader)
        eval_every = int(t.get("eval_every") or 0)
        save_every = int(t.get("save_every") or 0)
        log_every = int(t.get("log_every", 50))
        stop_after = int(t.get("stop_after_steps") or 0)  # graceful exit (e.g. wall-clock limits); resume later
        clip = float(t.get("grad_clip", 0) or 0)
        self.model.train()
        done = self.state["step"] >= total
        while not done and self.state["epoch"] < int(t.epochs):
            sampler.set_epoch(self.state["epoch"])
            skip = self.state["batch_in_epoch"]
            sampler.skip_batches(skip)
            for i, batch in enumerate(train_loader, start=skip):
                if self._pending_rng is not None:
                    set_rng_state(self._pending_rng)
                    self._pending_rng = None
                with self.acc.accumulate(self.model):
                    with self.acc.autocast():
                        loss, logs = self.step_fn(self.model, batch, self.state["step"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at step {self.state['step']}: {logs}")
                    self.acc.backward(loss)
                    if self.acc.sync_gradients and clip > 0:
                        self.acc.clip_grad_norm_(self.model.parameters(), clip)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                self.state["batch_in_epoch"] = i + 1
                if not self.acc.sync_gradients:
                    continue
                self.scheduler.step()
                self.state["step"] += 1
                step = self.state["step"]
                if step % log_every == 0 or step == 1:
                    rec = {f"train/{k}": float(v) for k, v in logs.items()}
                    rec["train/lr"] = self.scheduler.get_last_lr()[0]
                    self.metrics.log(rec, step)
                    log.info("ep %d step %d/%d  %s", self.state["epoch"], step, total,
                             "  ".join(f"{k[6:]}={v:.4f}" for k, v in rec.items() if k != "train/lr"))
                if eval_every and step % eval_every == 0:
                    self._validate_and_checkpoint(val_loader)
                elif save_every and step % save_every == 0:
                    self.save("last.pt", full=True)
                if step >= total:
                    done = True
                    break
                if stop_after and step >= stop_after:
                    self.save("last.pt", full=True)
                    log.info("stopping after %d steps (train.stop_after_steps); resume to continue", step)
                    self.acc.end_training()
                    return dict(self.state)
            if self.state["batch_in_epoch"] >= len(train_loader):  # epoch completed
                self.state["epoch"] += 1
                self.state["batch_in_epoch"] = 0
            if not eval_every or done:
                self._validate_and_checkpoint(val_loader)
        if self.state["best"] is None:  # no val metric: keep the final weights as "best"
            self.save("best.pt", full=False)
        self.acc.end_training()
        return dict(self.state)


# --------------------------------------------------------------------------------------
# Run setup
# --------------------------------------------------------------------------------------


def setup_run(cfg: Config) -> Path:
    out = output_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    seed_everything(int(cfg.seed), deterministic=bool(cfg.get("deterministic", False)))
    save_config(cfg, out / "config.yaml")
    if cfg.get("debug"):
        log.info("DEBUG run: synthetic data, mock generator, tiny model")
    return out


def clone_cfg(cfg: Config) -> Config:
    return copy.deepcopy(cfg)
