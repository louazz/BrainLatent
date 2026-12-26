# BrainLatent

**Paper:** [doi:10.33545/27076571.2026.v7.i12a.95939](https://www.doi.org/10.33545/27076571.2026.v7.i12a.95939) · **Results and figures:** [RESULTS.md](RESULTS.md)

Reconstruct the images a person viewed from their fMRI (Natural Scenes Dataset), and report
how uncertain each reconstruction is.

```
fMRI v_s ─► SubjectAdapter A_s ─► FMRIEncoder E_φ ─┬─► SemanticHead ─► ĉ  (CLIP ViT-H image embedding, 1024-d)
 (N_s voxels)  (N_s→r→T·d)      (ViT, MAE-pretrained)  └─► LowLevelHead ─► ẑ0 (VAE latent, 4×96×96)
                                                                │
   frozen Stable unCLIP 2.1: noise ẑ0 to strength t*, denoise conditioned on ĉ, K seeds
                                                                ▼
         K samples ─► pixel mean, CLIP medoid, per-pixel variance map, semantic uncertainty
```

Training stages: **1** MAE pretraining on fMRI only → **2** alignment to cached CLIP/VAE targets →
**3** (separate experiment) calibrate a new subject by training only its adapter.

---

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python ≥ 3.11
pip install torch torchvision                           # pick the CUDA build for your machine
pip install -e ".[dev]"
pytest                                                  # ~20 s on CPU: unit, leakage, shape, freezing, smoke tests
scripts/run_all.sh --debug                              # whole pipeline on synthetic data, mock diffusion, CPU
```

**Model weights.** The original `stabilityai/stable-diffusion-2-1-unclip` repo has been removed from the
Hugging Face Hub. The default `backend.model_id` is the public mirror `sd2-community/stable-diffusion-2-1-unclip`
(no login needed). Its UNet, image encoder and VAE files have the same SHA-256 hashes as
`diffusers/stable-diffusion-2-1-unclip-i2i-h`, Hugging Face's own copy. `backend.variant: fp16` downloads the
half-precision safetensors (~3 GB); `backend.variant=null backend.dtype=float32` downloads full precision.
`backend.model_id` can also point to a local directory with the same layout.

Evaluation downloads AlexNet / InceptionV3 / EfficientNet-B1 (torchvision), CLIP ViT-L/14
(`openai/clip-vit-large-patch14`) and SwAV (torch.hub, GitHub) on first use.

## 2. Data

Accept the [NSD Terms and Conditions](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions) first.
`pscotti/mindeyev2` is an NSD derivative covered by the same terms (it states no separate licence).

```bash
scripts/download_nsd.sh data 1 2 5 7      # MindEye2 betas + trial tars, and nsd_stimuli.hdf5 (~37 GB, AWS CLI)
```

* **Betas:** MindEye2's `nsdgeneral` single-trial betas (`betas_all_subjXX_fp32_renorm.hdf5`), re-z-scored
  per voxel per session (idempotent on these files). `data.source: official` reads the original NSD files
  instead (`nibabel` needed; written to the documented layout but not yet run on the real files).
* **Images:** the official 425 px `nsd_stimuli.hdf5`. MindEye2's 224 px file also works (`data.stimuli.key:
  images`) but is too low-resolution for 768 px VAE targets.
* Voxel counts are read from the files (`data.expected_voxels` can assert them). Image resolution is
  `backend.resolution`. All paths are under `data.root`.

### Low-disk mode (≈ 8 GB for subject 1, ≈ 12 GB for subjects 1, 2, 5, 7)

```bash
scripts/prepare_lean.sh 1                 # later: scripts/prepare_lean.sh 1 2 5 7 (adds subjects in place)
SKIP_HOLDOUT=1 scripts/run_all.sh --extra configs/lean.yaml --extra configs/model_small.yaml --extra configs/low_vram.yaml
```

`configs/lean.yaml`:
* **Images are streamed, not downloaded.** `nsd_stimuli.hdf5` is uncompressed and contiguous, so image *i*
  is one 541,875-byte range of the file on the NSD server. Target caching fetches training images with
  parallel HTTP range requests (verified bit-identical to h5py reads) and keeps only `c` and `z0`. Only the
  shared test images are stored (`processed/nsd/test_images.h5`, ≈ 0.5 GB), for evaluation.
* **Brain data is float16**, and each subject's raw MindEye2 file is deleted after conversion. Subjects are
  processed one at a time, so only one raw file (1.9 GB) exists at once.
* Individual sample PNGs are not saved (mean / medoid / uncertainty PNGs and `arrays.npz` are).

Every step resumes. Re-running with more subjects grows the target cache in place without recomputing
finished images. With a single subject there is no hold-out experiment, hence `SKIP_HOLDOUT=1` (Stage 3
needs subject 7 plus at least one other). Streaming speed depends on your link. Here it measured about
0.8 images/s, so subject 1's ~10k images take about 3.5 h.

The scripts set `HF_HUB_DISABLE_XET=1`: on a slow connection the Hub's xet backend stalled while plain
HTTP downloads progressed. Set it yourself when calling Python directly.

## 3. Pipeline, in order

Everything is a module with `--config`, `--extra <yaml>` (repeatable), `--debug` and `key=value` overrides.
Console aliases (`bl-prepare`, `bl-train-stage1`, …) are installed by `pip install -e .`.

| # | Step | Command | Output (under `output_root`, default `outputs/`) |
|---|---|---|---|
| 0 | Prepare + splits | `python -m brainlatent.data.prepare` | `data/processed/nsd/`, `data/splits/*.json` |
| 1 | Cache targets | `python -m brainlatent.data.cache_targets` | `data/cache/stable_unclip_2_1_768px/targets.h5` |
| 2 | Stage 1 (MAE) | `python -m brainlatent.train.stage1` | `stage1/best.pt` |
| 3 | Stage 2 (align) | `python -m brainlatent.train.stage2` | `stage2/best.pt` |
| 4 | Reconstruct | `python -m brainlatent.inference.reconstruct reconstruct.modes=[real,shuffled,noise]` | `recon/{mode}/subjXX/{image}/` |
| 5 | Evaluate | `python -m brainlatent.eval.evaluate` | `eval/report.md`, `results.csv`, `figures/` |

**Stage 3 / new-subject experiment** (separate output root, subject 7 held out from *all* earlier stages):

```bash
H="output_root=outputs/holdout07 splits.holdout_subject=7"
python -m brainlatent.train.stage1 $H && python -m brainlatent.train.stage2 $H
python -m brainlatent.train.stage3 $H                 # one A_new per budget: 15 / 30 / 60 / 120 min
# per budget m: reconstruct + evaluate, then the curve
python -m brainlatent.inference.reconstruct $H run_name=stage3/subj07_60min/recon reconstruct.checkpoint=stage3/subj07_60min/best.pt
python -m brainlatent.eval.evaluate $H run_name=stage3/subj07_60min/eval eval.recon_dir=stage3/subj07_60min/recon
python -m brainlatent.eval.scaling --config configs/stage3.yaml $H   # -> outputs/holdout07/stage3/scaling.md
```

`scripts/run_all.sh` runs all of the above (`SKIP_MAIN=1` / `SKIP_HOLDOUT=1` to run only one part). Every
step resumes when re-run: training from `last.pt`, caching and reconstruction skip finished items.

### Small GPUs (e.g. RTX 3050, 4 GB)

```bash
scripts/run_all.sh --extra configs/model_small.yaml --extra configs/low_vram.yaml
```

`model_small.yaml` is a 43M-parameter model (T=64, d=512, 6 layers). `low_vram.yaml` caches the empty-prompt
text embedding and drops the text encoder, keeps CLIP on the CPU, enables VAE slicing/tiling and generates one
sample at a time. `python scripts/benchmark_generator.py --low-vram` measures your GPU without downloading
weights (random weights, same architecture).

## 4. Expected compute and time

Measured on an **RTX 3050 Laptop (4 GB)**:

| What | Setting | Measured |
|---|---|---|
| Generator weights on GPU | low_vram, fp16 (UNet + VAE) | 1.8 GiB, **peak 3.1 GiB** |
| Sampling | 768 px, 50 steps × strength 0.75 = 38 steps, CFG 7.5 | 0.42 s/step, **≈17 s/sample** |
| Reconstruction | K=8, 1000 test images, 1 subject, 1 mode | ≈2.2 min/trial, **≈37 h** |
| Stage 1 | small preset, batch 64, bf16, N_s=15.7k | 0.12 s/step, 0.6 GiB |
| Stage 2 | small preset, batch 32, bf16 | 0.16 s/step, 1.0 GiB |

Estimates (**not measured**) for the default model (513M parameters, ~8 GB of AdamW state) on one 24–48 GB GPU:

| Stage | Work | Estimate |
|---|---|---|
| Prepare | 4 subjects | minutes (I/O-bound) |
| Cache targets | ~38k images, ViT-H + VAE encode at 768 px | ~0.5–1 h (hours on a 4 GB GPU) |
| Stage 1 | ~105k trials, 50 epochs, batch 64 (~80k steps) | ~4–8 h |
| Stage 2 | ~105k trials, 50 epochs, batch 32 (~160k steps) | ~6–12 h |
| Stage 3 | ≤1,800 trials per budget, adapter only | minutes per budget |
| Reconstruct | ~2–4 s/sample, K=8: 1000 trials ≈ 5–9 h per subject per mode | the main run (4 subjects × 3 modes) ≈ 2.5–4.5 days |
| Evaluate | 6 feature models, 4 subjects × 3 modes | < 1 h |

The prior-only controls triple reconstruction cost. `reconstruct.max_trials` or a smaller `reconstruct.K`
gives a faster faithfulness estimate, but say so when you report it.

## 5. What is where

```
configs/          data, model, model_small, train_common, stage1-3, reconstruct, eval, debug, low_vram, lean
brainlatent/
  data/           nsd.py (layout, MindEye2/official import, datasets, sampler), splits.py, cache_targets.py,
                  stimuli.py (local / remote byte-range / test-subset image readers),
                  transforms.py, synthetic.py, prepare.py, pretrain_sources.py (BOLD5000 / THINGS hooks)
  models/         adapter.py, encoder.py, mae_decoder.py, heads.py, brain_model.py, generator_backend.py
  losses.py       InfoNCE (+BiMixCo) + MSE/L1
  train/          common.py (config, Trainer: AMP, accumulation, best/last checkpoints, exact resume), stage1-3.py
  inference/      reconstruct.py, uncertainty.py
  eval/           metrics.py, calibration.py, report.py, evaluate.py, scaling.py
  utils/          config.py, checkpoint.py, logging.py, seed.py
scripts/          download_nsd.sh, prepare_lean.sh, cache_targets.sh, run_all.sh, benchmark_generator.py
tests/            leakage, data, cache, model shapes, freezing, losses/metrics, CPU pipeline smoke + resume
```

## 6. Design decisions and assumptions

**Splits and leakage.**
* **Test** = every trial of the shared-1000 images. These never enter any training or validation split of
  any stage, Stage 1 included. This is checked whenever splits are built or loaded, again when a dataset is
  built (`DataBundle.assert_no_test_images`), and by `tests/test_splits_leakage.py`.
* **Val** = 300 non-shared images per subject. All repeats of an image fall on the same side.
* **Stage 3 hold-out:** the subject is absent from Stage 1/2. Its budget is the first N trials in time order,
  at 12.5 trials per minute: MindEye2's "1 session ≈ 1 h ≈ 750 trials". `calibration.unit: sessions` counts
  whole sessions instead. 10% of the images inside the budget form its validation set, so model selection
  never sees data beyond the budget.
* Evaluation averages the 3 repeats per test image; `reconstruct.test_mode: single` evaluates single trials.

**Conditioning format.** Checked against diffusers' `StableUnCLIPImg2ImgPipeline`: unCLIP takes **one pooled
1024-d CLIP ViT-H/14 `image_embeds` vector**, noise-augmented by `noise_level`, concatenated with its
noise-level embedding and passed to the UNet as `class_labels`. The text prompt is empty. So `c` is that
vector, computed with the pipeline's own `CLIPImageProcessor`.

**img2img.** The diffusers pipeline is image *variation* (no `strength`), so `generate` runs its own
SDEdit-style loop: add noise to ẑ0 at the timestep set by `strength`, then denoise with DDIM, the
v-prediction UNet and classifier-free guidance on the image embedding (zeros for unconditional, as in the
pipeline). Each sample gets a seed that depends only on (subject, image, k). Real and prior-only runs
therefore share their noise, so the faithfulness comparison is paired.

**`z0`.** The VAE posterior mean × scaling factor (deterministic).

**MAE in voxel space.** The adapter is dense, so dropping tokens alone would not hide information. Voxels are
split into T contiguous groups, one per token. A masked token's voxel group is zeroed in the input, its token
is dropped from the encoder, and a per-subject grouped linear layer maps decoded token t back to group t. The
loss is MSE on the masked voxels only (`tests/test_models.py` checks that masked voxels cannot influence the
output).

**Adapter size.** A full-rank `N_s → T·d` layer is about 4×10⁹ parameters per subject, so the default is
low-rank, r = 256 (about 70M per subject). `adapter.shared_up: true` shares the up-projection across
subjects, which makes a new subject's adapter tiny.

**LowLevelHead.** A separable token-mixing and channel MLP produces a 12×12 grid, then a conv decoder
upsamples 12→24→48→96. A dense token-to-grid layer would need about 10⁹ parameters.

**Diffusion prior.** Optional and off by default (`semantic_head.diffusion_prior.enabled`). It is a small
MLP denoiser in CLIP space with x0-prediction, a cosine schedule and DDIM sampling.

**BiMixCo.** Optional and off by default. Mixed inputs use soft labels in both InfoNCE directions, and the
regression targets are mixed with the same λ (our choice).

**Evaluation conventions (MindEye2).**
* PixCorr uses RGB at 425 px, as MindEye2 does (the prompt said grayscale; `eval.pixcorr_gray: true`
  switches to grayscale). SSIM uses grayscale at 425 px with a Gaussian window (σ = 1.5).
* 2-way identification uses AlexNet(2/5), InceptionV3 and CLIP ViT-L/14.
* EfficientNet-B1 and SwAV are reported as mean correlation **distance** (lower is better), as in MindEye2,
  not as identification.
* Retrieval is top-1 among 300 test items, averaged over 30 draws.
* CLIP ViT-L/14 is loaded through `transformers` (same weights as OpenAI `clip`).

**Uncertainty.**
* Pixel uncertainty is the per-pixel variance across the K samples, averaged over channels.
* Semantic uncertainty is the mean pairwise CLIP-embedding cosine distance between samples.
* The medoid is the sample closest to the mean sample embedding, all in the generator's ViT-H space.

**Calibration.** Uncertainty has no probability scale. ECE is therefore computed after a cross-fitted
isotonic map from uncertainty to the per-trial CLIP 2-way accuracy (see `eval/calibration.py`). The report
also gives Spearman ρ against 1 − SSIM and CLIP distance, and error-vs-coverage with oracle and random
baselines.

**Reproducibility.**
* Fixed seeds, and the config is saved in every run directory and checkpoint.
* Split files store a fingerprint of the data they were built from.
* Augmentation RNG is per item, seeded by (seed, epoch, index). A run interrupted with
  `train.stop_after_steps` and resumed reproduces the uninterrupted run's losses exactly (tested). Weights
  match to CPU floating-point noise (~1e-5).

**Multi-GPU.** Training uses Accelerate (`accelerate launch -m brainlatent.train.stage2 ...`). Validation and
checkpointing run on the main process. Reconstruction shards trials across processes.

## 7. Extending

* **New generator** (SDXL-unCLIP, Versatile Diffusion): subclass `GeneratorBackend` (`encode_image_embeds`,
  `encode_latents`, `decode_latents`, `generate`) and register it in `build_backend`. Head output sizes come
  from the target cache, so nothing else changes.
* **Extra Stage 1 data** (BOLD5000, THINGS-fMRI): write the processed layout and register a loader in
  `data/pretrain_sources.py`. Subject IDs 101–104 and 201–203 are reserved for them, and COCO overlap with
  the NSD test images must be filtered out. Then set `stage1.extra_sources: [bold5000]`.
* **Fine-tuning the generator** is deliberately unsupported: the backend's `train()` is a no-op and its
  parameters are frozen (tested).
