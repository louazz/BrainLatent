"""Reconstruct test images with K samples per trial and per-pixel / semantic uncertainty.

    python -m brainlatent.inference.reconstruct --config configs/reconstruct.yaml [key=value ...]
    python -m brainlatent.inference.reconstruct --debug
    # on a small GPU (e.g. 4 GB):
    python -m brainlatent.inference.reconstruct --extra configs/low_vram.yaml

For each test trial (repeat-averaged by default):
  1. fMRI -> A_s -> E_phi -> c_hat, z0_hat
  2. img2img: noise z0_hat to `strength`, denoise conditioned on c_hat
  3. K samples with different, trial-specific seeds
  4. VAE-decode -> x^(1..K)
  5. pixel mean, CLIP medoid, per-pixel variance, semantic uncertainty
  6. PNGs + arrays.npz per trial; trials.csv and predictions.npz per run

Modes (reconstruct.modes):
  real      the trial's own fMRI
  shuffled  "prior-only": fMRI of another test image of the same subject (a derangement)
  noise     "prior-only": i.i.d. N(0,1) betas (the scale of z-scored data)
In prior-only modes the whole input is replaced, so both c_hat and z0_hat come from the
control fMRI (`prior_only_replace: semantic` replaces only c_hat). Seeds depend on
(subject, image, k) only, so real and control runs share their diffusion noise:
the comparison is paired.

Output: {output_root}/{run_name}/{mode}/subjXX/{image_id:05d}/...
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import torch

from brainlatent.data.stimuli import open_stimuli
from brainlatent.inference.uncertainty import clip_stats, heatmap, pixel_stats, save_png, to_uint8
from brainlatent.models.brain_model import build_brain_model
from brainlatent.models.generator_backend import build_backend
from brainlatent.train.common import DataBundle, config_from_args, make_parser, resolve_output, setup_run
from brainlatent.utils.checkpoint import load_checkpoint

log = logging.getLogger(__name__)
MODES = ("real", "shuffled", "noise")


def trial_seed(base: int, subject: int, image_id: int, k: int) -> int:
    return int((base * 1_000_003 + subject * 100_003 + image_id * 101 + k) % (2**31 - 1))


def load_model(cfg, ckpt_path: Path):
    ck = load_checkpoint(ckpt_path)
    meta = ck["meta"]
    ck_cfg = ck["config"]
    from brainlatent.utils.config import Config

    model = build_brain_model(Config(ck_cfg["model"]), {int(k): v for k, v in meta["n_voxels"].items()},
                              meta["clip_dim"], tuple(meta["latent_shape"]))
    model.load_state_dict(ck["model"])
    model.eval().requires_grad_(False)
    return model, meta


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    if n < 2:
        return np.arange(n)
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def control_betas(dataset, mode: str, seed: int) -> dict[int, torch.Tensor]:
    """Per item index: replacement betas for prior-only modes."""
    out = {}
    subj = dataset.item_subject
    for s in np.unique(subj):
        idx = np.flatnonzero(subj == s)
        rng = np.random.default_rng([seed, int(s)])
        if mode == "shuffled":
            perm = derangement(len(idx), rng)
            for i, j in zip(idx, idx[perm]):
                out[int(i)] = dataset[int(j)]["betas"]
        elif mode == "noise":
            n = dataset.subjects[int(s)].n_voxels
            for i in idx:
                out[int(i)] = torch.from_numpy(rng.standard_normal(n).astype(np.float32))
    return out


@torch.no_grad()
def predict_latents(model, dataset, device, mode: str, rc, seed: int) -> dict:
    """c_hat / z_hat for every item, honouring the prior-only mode."""
    ctrl = control_betas(dataset, mode, seed) if mode != "real" else {}
    replace = rc.get("prior_only_replace", "both")
    res = {"c_hat": [], "z_hat": [], "c": [], "subject": [], "image_id": [], "n_repeats": []}
    g = torch.Generator(device=device).manual_seed(seed)
    for i in range(len(dataset)):
        it = dataset[i]
        s = it["subject"]
        real = it["betas"].unsqueeze(0).to(device)
        out = model.predict(real, s, generator=g)
        if mode != "real":
            ctl = model.predict(ctrl[i].unsqueeze(0).to(device), s, generator=g)
            out["c_hat"] = ctl["c_hat"]
            if replace == "both":
                out["z_hat"] = ctl["z_hat"]
        res["c_hat"].append(out["c_hat"][0].float().cpu())
        res["z_hat"].append(out["z_hat"][0].float().cpu())
        res["c"].append(it["c"])
        res["subject"].append(s)
        res["image_id"].append(it["image_id"])
        res["n_repeats"].append(it["n_repeats"])
    return {k: torch.stack(v) if torch.is_tensor(v[0]) else np.array(v) for k, v in res.items()}


@torch.no_grad()
def reconstruct_trial(backend, c_hat, z_hat, seeds, rc) -> torch.Tensor:
    """K samples [K,3,H,W] in [0,1]."""
    out = []
    bs = int(rc.get("batch_size", len(seeds)))
    for i in range(0, len(seeds), bs):
        sd = seeds[i:i + bs]
        lat = backend.generate(c_hat.expand(len(sd), -1), z_hat.expand(len(sd), -1, -1, -1), float(rc.strength), sd,
                               num_inference_steps=int(rc.num_inference_steps),
                               guidance_scale=float(rc.guidance_scale), noise_level=int(rc.get("noise_level", 0)))
        out.append(backend.decode_latents(lat).cpu())
    return torch.cat(out)


def run_mode(cfg, model, backend, data, dataset, stimuli, mode: str, out_root: Path, device) -> Path:
    from accelerate import PartialState

    state = PartialState()
    rc = cfg.reconstruct
    seed = int(rc.seed)
    mode_dir = out_root / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    preds = predict_latents(model, dataset, device, mode, rc, seed)
    if state.is_main_process:
        np.savez(mode_dir / "predictions.npz", subject=preds["subject"], image_id=preds["image_id"],
                 n_repeats=preds["n_repeats"], c_hat=preds["c_hat"].numpy(), c=preds["c"].numpy(),
                 z_hat=preds["z_hat"].numpy().astype(np.float16))
    K = int(rc.K)
    n = len(dataset) if rc.get("max_trials") is None else min(len(dataset), int(rc.max_trials))
    rows = []
    for i in range(state.process_index, n, state.num_processes):
        s, img = int(preds["subject"][i]), int(preds["image_id"][i])
        tdir = mode_dir / f"subj{s:02d}" / f"{img:05d}"
        npz = tdir / "arrays.npz"
        if npz.exists() and not rc.get("overwrite", False):
            try:  # a file cut off by a crash or power loss is redone, not trusted
                a = dict(np.load(npz))
                rows.append(_row(s, img, preds["n_repeats"][i], a, tdir, out_root))
                continue
            except Exception as e:
                log.warning("unreadable %s (%s): reconstructing this trial again", npz, type(e).__name__)
        tdir.mkdir(parents=True, exist_ok=True)
        seeds = [trial_seed(seed, s, img, k) for k in range(K)]
        samples = reconstruct_trial(backend, preds["c_hat"][i:i + 1].to(device), preds["z_hat"][i:i + 1].to(device),
                                    seeds, rc)
        mean, var = pixel_stats(samples)
        emb = backend.encode_image_embeds(samples).cpu()
        mean_img_emb = backend.encode_image_embeds(mean.unsqueeze(0)).cpu()[0]
        cs = clip_stats(emb)
        medoid = samples[cs["medoid_idx"]]
        ps = rc.get("png_size")  # null = generator resolution
        if rc.get("save_sample_pngs", True):
            for k in range(K):
                save_png(to_uint8(samples[k]), tdir / f"sample_{k}.png", ps)
        save_png(to_uint8(mean), tdir / "mean.png", ps)
        save_png(to_uint8(medoid), tdir / "medoid.png", ps)
        save_png(heatmap(var.numpy(), vmax=rc.get("uncertainty_vmax")), tdir / "uncertainty.png", ps)
        if stimuli is not None:
            save_png(to_uint8(stimuli.get([img])[0]), tdir / "gt.png")
        if rc.get("save_full_arrays", True):
            full = dict(mean=mean.numpy().astype(np.float16), variance=var.numpy().astype(np.float32))
        else:  # compact: the PNGs hold the images; keep a 96x96 variance map
            v = torch.nn.functional.adaptive_avg_pool2d(var[None, None].float(), 96)[0, 0]
            full = dict(variance_96=v.numpy().astype(np.float16))
        arrays = dict(**full,
                      medoid_idx=cs["medoid_idx"], semantic_unc=cs["semantic_unc"],
                      pixel_unc=float(var.mean()), sample_embeds=emb.numpy(), mean_embed=mean_img_emb.numpy(),
                      medoid_embed=emb[cs["medoid_idx"]].numpy(), c_hat=preds["c_hat"][i].numpy(),
                      z_hat=preds["z_hat"][i].numpy().astype(np.float16), seeds=np.array(seeds))
        if rc.get("save_raw_samples", False):
            arrays["samples"] = samples.numpy().astype(np.float16)
        np.savez_compressed(tdir / "arrays.tmp.npz", **arrays)
        (tdir / "arrays.tmp.npz").replace(npz)
        rows.append(_row(s, img, preds["n_repeats"][i], arrays, tdir, out_root))
        if len(rows) % 10 == 0:
            log.info("[%s] %d / %d trials", mode, len(rows), n)
    _write_rows(mode_dir / f"trials.rank{state.process_index}.csv", rows)
    state.wait_for_everyone()
    if state.is_main_process:
        merged = []
        for p in sorted(mode_dir.glob("trials.rank*.csv")):
            with open(p) as f:
                merged += list(csv.DictReader(f))
            p.unlink()
        merged.sort(key=lambda r: (int(r["subject"]), int(r["image_id"])))
        _write_rows(mode_dir / "trials.csv", merged)
    return mode_dir


def _row(s, img, n_rep, a, tdir: Path, out_root: Path) -> dict:
    return {"subject": s, "image_id": img, "n_repeats": int(n_rep), "pixel_unc": float(a["pixel_unc"]),
            "semantic_unc": float(a["semantic_unc"]), "medoid_idx": int(a["medoid_idx"]),
            "dir": str(tdir.relative_to(out_root))}


def _write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "image_id", "n_repeats", "pixel_unc", "semantic_unc",
                                          "medoid_idx", "dir"])
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    args = make_parser(__doc__, "configs/reconstruct.yaml").parse_args(argv)
    cfg = config_from_args(args)
    out = setup_run(cfg)
    rc = cfg.reconstruct
    device = torch.device("cuda" if torch.cuda.is_available() and not cfg.get("debug") else "cpu")
    model, meta = load_model(cfg, resolve_output(cfg, rc.checkpoint))
    model.to(device)
    if (meta.get("backend"), meta.get("resolution")) != (cfg.backend.name, int(cfg.backend.resolution)):
        raise ValueError(f"checkpoint trained on {meta.get('backend')}@{meta.get('resolution')} targets, "
                         f"config backend is {cfg.backend.name}@{cfg.backend.resolution}")
    data = DataBundle(cfg, need_targets=True)
    subjects = rc.get("subjects") or meta["trained_subjects"]
    missing = [s for s in subjects if s not in meta["trained_subjects"]]
    if missing:
        raise ValueError(f"checkpoint has no adapters for subjects {missing}")
    rows = data.splits.rows("test", "test")
    dataset = data.test_dataset({s: rows[s] for s in subjects}, mode=rc.get("test_mode", "average"))
    backend = build_backend(cfg.backend)
    if backend.n_trainable_parameters():
        raise RuntimeError("generator backend must be frozen")
    stimuli = open_stimuli(cfg, "test", required=False)  # ground-truth images (test subset in lean mode)
    modes = rc.modes if isinstance(rc.modes, list) else [rc.modes]
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}; choose from {MODES}")
        log.info("mode %s: %d test items, K=%d, strength=%.2f", mode, len(dataset), int(rc.K), float(rc.strength))
        run_mode(cfg, model, backend, data, dataset, stimuli, mode, out, device)
    log.info("reconstructions in %s", out)
    return out


if __name__ == "__main__":
    main()
