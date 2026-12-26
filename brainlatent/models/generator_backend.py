"""Frozen pretrained generator behind a small interface.

Training code only ever sees `GeneratorBackend`; swapping Stable unCLIP 2.1 for
SDXL-unCLIP or Versatile Diffusion means writing one more subclass.

Conditioning format of Stable unCLIP 2.1 (checked against diffusers'
`StableUnCLIPImg2ImgPipeline._encode_image` / `noise_image_embeddings`):
  * ONE pooled vector per image: `CLIPVisionModelWithProjection(...).image_embeds`,
    OpenCLIP ViT-H/14 projected to 1024-d. No token embeddings.
  * The pipeline then noises it (`noise_level`, default 0), appends a timestep
    embedding of the noise level (-> 2048-d) and feeds that to the UNet as
    `class_labels`. The unconditional branch of classifier-free guidance uses zeros.
    The text prompt is still an input; we use the empty prompt for both branches.
  * Hence the semantic target `c` is the 1024-d `image_embeds`, un-normalised.

VAE targets `z0` are `vae.encode(2x-1).latent_dist.mean * scaling_factor` at the
configured resolution (4 x res/8 x res/8; 4x96x96 at 768 px). We use the posterior
mean, not a sample, so targets are deterministic.

img2img: diffusers' "StableUnCLIPImg2ImgPipeline" is an image-*variation* pipeline:
it has no `strength` and always starts from pure noise. `generate` therefore runs its
own loop with the pipeline's UNet and scheduler: noise z0_hat to the timestep given by
`strength`, then denoise conditioned on c_hat (SDEdit-style img2img).
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainlatent.data.transforms import resize_images


class GeneratorBackend(ABC, nn.Module):
    """Frozen encoder/decoder/generator. All parameters have requires_grad=False."""

    name: str = "abstract"
    clip_dim: int
    latent_channels: int = 4
    vae_downsample: int = 8

    def __init__(self, resolution: int):
        super().__init__()
        self.resolution = int(resolution)

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        r = self.resolution // self.vae_downsample
        return (self.latent_channels, r, r)

    def freeze(self) -> "GeneratorBackend":
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        return self

    def train(self, mode: bool = True):  # always stays in eval mode
        return super().train(False)

    def n_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @abstractmethod
    def encode_image_embeds(self, images: torch.Tensor) -> torch.Tensor:
        """[B,3,H,W] in [0,1] (any H,W) -> [B, clip_dim] conditioning embedding c."""

    @abstractmethod
    def encode_latents(self, images: torch.Tensor) -> torch.Tensor:
        """[B,3,H,W] in [0,1] -> [B, *latent_shape] scaled VAE latent z0 (resized to `resolution`)."""

    @abstractmethod
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """[B, *latent_shape] -> [B,3,res,res] in [0,1]."""

    @abstractmethod
    def generate(self, image_embeds: torch.Tensor, init_latents: torch.Tensor | None, strength: float,
                 seeds: Sequence[int], num_inference_steps: int = 50, guidance_scale: float = 7.5,
                 noise_level: int = 0) -> torch.Tensor:
        """One sample per row: img2img from `init_latents` at `strength` (1.0 = pure noise),
        conditioned on `image_embeds`. Row i uses torch.Generator seeded with seeds[i].
        Returns latents [B, *latent_shape]."""


def _seeded_noise(shape, seeds: Sequence[int]) -> torch.Tensor:
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds])


# --------------------------------------------------------------------------------------
# Stable unCLIP 2.1
# --------------------------------------------------------------------------------------


# stabilityai/stable-diffusion-2-1-unclip has been removed from the Hub (it now returns 401
# like a nonexistent repo). This community mirror holds byte-identical UNet / image-encoder /
# VAE weights (same SHA-256 as the diffusers org copy diffusers/stable-diffusion-2-1-unclip-i2i-h)
# plus fp16 safetensors variants.
DEFAULT_UNCLIP_MODEL_ID = "sd2-community/stable-diffusion-2-1-unclip"


class StableUnCLIPBackend(GeneratorBackend):
    """Stable unCLIP 2.1 via diffusers.

    Memory options (all default off; `low_vram: true` turns on the first three):
      text_encoder_offload  encode the empty prompt once, then delete the text encoder
      vae_slicing           decode/encode one image at a time, with tiling
      clip_device: cpu      keep the CLIP image encoder (1.3 GB fp16) off the GPU
      cpu_offload           diffusers model CPU offload (slow, last resort)
    With low_vram the generator needs ~1.9 GB of fp16 weights on the GPU (UNet + VAE).
    """

    name = "stable_unclip_2_1"
    clip_dim = 1024

    def __init__(self, resolution: int = 768, model_id: str = DEFAULT_UNCLIP_MODEL_ID,
                 dtype: str = "float16", variant: str | None = "fp16", device: str | None = None,
                 load_generator: bool = False,
                 low_vram: bool = False, clip_device: str | None = None, cpu_offload: bool = False,
                 scheduler: str = "ddim"):
        super().__init__(resolution)
        from diffusers import AutoencoderKL
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.model_id, self.low_vram, self.cpu_offload, self.scheduler_name = model_id, low_vram, cpu_offload, scheduler
        # variant="fp16": download the half-precision safetensors (~3 GB instead of ~6 GB).
        # Use variant=null with dtype=float32 for full-precision weights.
        self.load_kw = {"variant": variant, "use_safetensors": True} if variant else {"use_safetensors": True}
        self.torch_dtype = getattr(torch, dtype)
        self.device_ = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.clip_device = torch.device(clip_device or ("cpu" if low_vram else self.device_))
        self.feature_extractor = CLIPImageProcessor.from_pretrained(model_id, subfolder="feature_extractor")
        self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            model_id, subfolder="image_encoder", torch_dtype=self.torch_dtype, **self.load_kw)
        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=self.torch_dtype,
                                                 **self.load_kw)
        self.clip_dim = self.image_encoder.config.projection_dim
        self.scaling_factor = float(self.vae.config.scaling_factor)
        self.pipe = None
        self._prompt = None
        self.vae.to(self.device_)
        clip_dtype = self.torch_dtype if self.clip_device.type == "cuda" else torch.float32
        self.image_encoder.to(self.clip_device, clip_dtype)
        if low_vram:
            self.vae.enable_slicing()
            self.vae.enable_tiling()
        self.freeze()
        if load_generator:
            self.load_generator()

    def load_generator(self):
        """Load UNet, text encoder and scheduler (not needed for target caching)."""
        from diffusers import DDIMScheduler, StableUnCLIPImg2ImgPipeline

        pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(
            self.model_id, image_encoder=self.image_encoder, vae=self.vae,
            feature_extractor=self.feature_extractor, torch_dtype=self.torch_dtype, **self.load_kw)
        if self.scheduler_name == "ddim":
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        return self.attach_pipeline(pipe)

    def attach_pipeline(self, pipe, prompt_embeds: tuple | None = None):
        """Freeze and register the pipeline's UNet / text encoder as submodules (so
        `n_trainable_parameters` covers them), and cache the empty-prompt embeddings."""
        pipe.set_progress_bar_config(disable=True)
        self.unet = pipe.unet
        pipe.image_normalizer.to(self.device_)
        if prompt_embeds is None:
            pipe.text_encoder.requires_grad_(False).eval().to(self.device_)
            with torch.no_grad():
                prompt_embeds = pipe.encode_prompt("", self.device_, 1, True, negative_prompt="")
        self._prompt = tuple(e.detach().to(self.device_) for e in prompt_embeds)
        if self.low_vram or pipe.text_encoder is None:
            pipe.text_encoder = None  # empty-prompt embeddings are cached
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            self.text_encoder = pipe.text_encoder
        self.freeze()
        if self.cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.unet.to(self.device_)
        self.pipe = pipe
        return pipe

    def _clip_dtype(self):
        return next(self.image_encoder.parameters()).dtype

    @torch.no_grad()
    def encode_image_embeds(self, images: torch.Tensor) -> torch.Tensor:
        # Use the pipeline's own CLIPImageProcessor on uint8 HWC arrays so that the
        # cached targets match exactly what the pipeline computes from a PIL image.
        arr = (images.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        pix = self.feature_extractor(images=list(arr), return_tensors="pt").pixel_values
        pix = pix.to(self.clip_device, self._clip_dtype())
        return self.image_encoder(pix).image_embeds.float().to(self.device_)

    @torch.no_grad()
    def encode_latents(self, images: torch.Tensor) -> torch.Tensor:
        x = resize_images(images.float(), self.resolution).to(self.device_, self.torch_dtype)
        posterior = self.vae.encode(2 * x - 1).latent_dist
        return (posterior.mean * self.scaling_factor).float()

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        z = latents.to(self.device_, self.torch_dtype) / self.scaling_factor
        x = self.vae.decode(z).sample
        return ((x.float() + 1) / 2).clamp(0, 1)

    @torch.no_grad()
    def generate(self, image_embeds, init_latents, strength, seeds, num_inference_steps=50, guidance_scale=7.5,
                 noise_level=0):
        pipe = self.pipe or self.load_generator()
        dev, dtype, B = self.device_, self.torch_dtype, len(seeds)
        sched = pipe.scheduler
        sched.set_timesteps(num_inference_steps, device=dev)
        init_t = min(int(round(num_inference_steps * strength)), num_inference_steps)
        timesteps = sched.timesteps[(num_inference_steps - init_t) * sched.order:]
        if len(timesteps) == 0:  # strength ~ 0: nothing to denoise
            return init_latents.float().to(dev).clone()
        noise = _seeded_noise(self.latent_shape, seeds).to(dev, dtype)
        if strength >= 1.0 or init_latents is None:
            latents = noise * sched.init_noise_sigma
        else:
            latents = sched.add_noise(init_latents.to(dev, dtype), noise, timesteps[:1].repeat(B))
        gens = [torch.Generator().manual_seed(int(s) + 1) for s in seeds]
        emb = pipe.noise_image_embeddings(image_embeds.to(dev, dtype), noise_level=noise_level, generator=gens)
        cond, uncond = self._prompt
        do_cfg = guidance_scale > 1.0
        if do_cfg:
            text = torch.cat([uncond.expand(B, -1, -1), cond.expand(B, -1, -1)]).to(dtype)
            labels = torch.cat([torch.zeros_like(emb), emb])
        else:
            text, labels = cond.expand(B, -1, -1).to(dtype), emb
        step_kw = {"generator": gens[0]} if "generator" in inspect.signature(sched.step).parameters else {}
        for t in timesteps:
            inp = torch.cat([latents] * 2) if do_cfg else latents
            inp = sched.scale_model_input(inp, t)
            eps = pipe.unet(inp, t, encoder_hidden_states=text, class_labels=labels, return_dict=False)[0]
            if do_cfg:
                e_u, e_c = eps.chunk(2)
                eps = e_u + guidance_scale * (e_c - e_u)
            latents = sched.step(eps, t, latents, **step_kw, return_dict=False)[0]
        return latents.float()


# --------------------------------------------------------------------------------------
# Mock backend (CPU, deterministic, no downloads) for tests and --debug runs
# --------------------------------------------------------------------------------------


class MockBackend(GeneratorBackend):
    """Fixed random projections standing in for CLIP, the VAE and the diffusion model.

    Same interface and shapes as the real backend (configurable), so the whole
    pipeline can run on CPU in CI. `generate` mixes the init latent, seeded noise and
    a projection of the conditioning, so outputs depend on all three like the real one.
    """

    name = "mock"

    def __init__(self, resolution: int = 64, clip_dim: int = 32, seed: int = 0):
        super().__init__(resolution)
        self.clip_dim = clip_dim
        g = torch.Generator().manual_seed(seed)
        self.clip_proj = nn.Parameter(torch.randn(3 * 16 * 16, clip_dim, generator=g) / 16.0)
        self.enc = nn.Conv2d(3, self.latent_channels, self.vae_downsample, stride=self.vae_downsample)
        self.dec = nn.ConvTranspose2d(self.latent_channels, 3, self.vae_downsample, stride=self.vae_downsample)
        n_lat = self.latent_channels * (resolution // self.vae_downsample) ** 2
        self.cond_proj = nn.Parameter(torch.randn(clip_dim, n_lat, generator=g) / clip_dim ** 0.5)
        with torch.no_grad():
            for m in (self.enc, self.dec):
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.1)
                m.bias.zero_()
        self.freeze()

    @torch.no_grad()
    def encode_image_embeds(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images.float(), size=(16, 16), mode="area").flatten(1)
        return x @ self.clip_proj

    @torch.no_grad()
    def encode_latents(self, images: torch.Tensor) -> torch.Tensor:
        return self.enc(2 * resize_images(images.float(), self.resolution) - 1)

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return ((torch.tanh(self.dec(latents)) + 1) / 2).clamp(0, 1)

    @torch.no_grad()
    def generate(self, image_embeds, init_latents, strength, seeds, num_inference_steps=50, guidance_scale=7.5,
                 noise_level=0):
        noise = _seeded_noise(self.latent_shape, seeds)
        cond = (image_embeds.float().cpu() @ self.cond_proj).view(-1, *self.latent_shape)
        base = init_latents.float().cpu() if (init_latents is not None and strength < 1) else 0.0
        s = float(min(max(strength, 0.0), 1.0))
        return (1 - s) * base + s * (cond + 0.3 * noise)


def build_backend(cfg) -> GeneratorBackend:
    """cfg: {name: stable_unclip_2_1|mock, resolution: int, ...backend kwargs}."""
    cfg = dict(cfg)
    name = cfg.pop("name")
    registry = {"stable_unclip_2_1": StableUnCLIPBackend, "mock": MockBackend}
    if name not in registry:
        raise ValueError(f"unknown generator backend '{name}'")
    cls = registry[name]
    # Merged configs may carry keys meant for another backend (e.g. model_id): keep only ours.
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in cfg.items() if k in accepted})


def backend_cache_tag(cfg) -> str:
    """Directory name identifying which backend/resolution produced cached targets."""
    return f"{cfg['name']}_{int(cfg['resolution'])}px"


__all__ = ["GeneratorBackend", "StableUnCLIPBackend", "MockBackend", "build_backend", "backend_cache_tag"]
