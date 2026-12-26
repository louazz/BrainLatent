"""Benchmark GPU memory and speed of the img2img sampler without downloading weights.

Builds full-size Stable unCLIP 2.1 UNet + VAE with RANDOM weights (same architecture,
so memory and speed are representative; outputs are meaningless) and runs our sampler.

    python scripts/benchmark_generator.py [--resolution 768] [--steps 50] [--strength 0.75] [--low-vram]
"""

from __future__ import annotations

import argparse
import time

import torch


def build(resolution: int, low_vram: bool, device: str):
    from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, StableUnCLIPImg2ImgPipeline, \
        UNet2DConditionModel
    from diffusers.pipelines.stable_diffusion.stable_unclip_image_normalizer import StableUnCLIPImageNormalizer

    from brainlatent.models.generator_backend import GeneratorBackend, StableUnCLIPBackend

    dtype = torch.float16
    unet = UNet2DConditionModel(  # SD 2.1 (v) architecture + unCLIP class-embedding projection
        sample_size=resolution // 8, in_channels=4, out_channels=4, layers_per_block=2,
        block_out_channels=(320, 640, 1280, 1280), attention_head_dim=(5, 10, 20, 20),
        down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
        up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3, cross_attention_dim=1024,
        use_linear_projection=True, class_embed_type="projection", projection_class_embeddings_input_dim=2048,
    ).to(dtype)
    vae = AutoencoderKL(block_out_channels=(128, 256, 512, 512), layers_per_block=2, latent_channels=4,
                        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                        sample_size=resolution).to(dtype)
    pipe = StableUnCLIPImg2ImgPipeline(
        feature_extractor=None, image_encoder=None, image_normalizer=StableUnCLIPImageNormalizer(1024).to(dtype),
        image_noising_scheduler=DDPMScheduler(beta_schedule="squaredcos_cap_v2"), tokenizer=None, text_encoder=None,
        unet=unet, scheduler=DDIMScheduler(prediction_type="v_prediction", beta_schedule="scaled_linear"), vae=vae)
    b = StableUnCLIPBackend.__new__(StableUnCLIPBackend)
    GeneratorBackend.__init__(b, resolution)
    b.model_id, b.low_vram, b.cpu_offload, b.scheduler_name = "random", low_vram, False, "ddim"
    b.torch_dtype, b.device_ = dtype, torch.device(device)
    b.clip_device = torch.device("cpu")
    b.vae, b.clip_dim, b.scaling_factor, b.pipe = vae.to(device), 1024, 0.18215, None
    if low_vram:
        vae.enable_slicing()
        vae.enable_tiling()
    prompt = (torch.randn(1, 77, 1024, dtype=dtype), torch.randn(1, 77, 1024, dtype=dtype))
    b.attach_pipeline(pipe, prompt_embeds=prompt)
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resolution", type=int, default=768)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--strength", type=float, default=0.75)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--low-vram", action="store_true")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    torch.cuda.reset_peak_memory_stats()
    b = build(a.resolution, a.low_vram, "cuda")
    print(f"GPU: {torch.cuda.get_device_name()}  weights on GPU: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    r = a.resolution // 8
    c, z = torch.randn(a.batch, 1024, device="cuda"), torch.randn(a.batch, 4, r, r, device="cuda")
    b.generate(c, z, a.strength, list(range(a.batch)), num_inference_steps=2, guidance_scale=a.guidance)  # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    lat = b.generate(c, z, a.strength, list(range(a.batch)), num_inference_steps=a.steps, guidance_scale=a.guidance)
    torch.cuda.synchronize()
    t_gen = time.time() - t0
    t0 = time.time()
    b.decode_latents(lat)
    torch.cuda.synchronize()
    t_dec = time.time() - t0
    n_steps = int(round(a.steps * a.strength))
    per_sample = (t_gen + t_dec) / a.batch
    print(f"{a.resolution}px, batch {a.batch}, {n_steps} denoising steps, CFG {a.guidance}: "
          f"{t_gen / n_steps:.2f} s/step, decode {t_dec:.2f} s, {per_sample:.1f} s/sample")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"estimate: {per_sample * a.K / 60:.1f} min/trial at K={a.K}; "
          f"{per_sample * a.K * 1000 / 3600:.1f} h per 1000 test images per subject")


if __name__ == "__main__":
    main()
