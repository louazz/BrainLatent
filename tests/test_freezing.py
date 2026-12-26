"""The diffusion model, VAE and CLIP have zero trainable parameters; in Stage 3 only A_new trains.

The real-backend checks use a *tiny, randomly initialised* Stable unCLIP assembled from
the real diffusers / transformers classes (no download), which also exercises our custom
img2img sampling loop against the real UNet / scheduler / image-noising APIs.
"""

from __future__ import annotations

import pytest
import torch

from brainlatent.models.generator_backend import GeneratorBackend, MockBackend, StableUnCLIPBackend
from brainlatent.train.stage3 import assert_only_adapter_trainable, freeze_all_but_adapter
from tests.test_models import NV, small_model_cfg

CLIP_DIM = 32


def tiny_unclip_backend(resolution: int = 64) -> StableUnCLIPBackend:
    from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, StableUnCLIPImg2ImgPipeline, \
        UNet2DConditionModel
    from diffusers.pipelines.stable_diffusion.stable_unclip_image_normalizer import StableUnCLIPImageNormalizer
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        sample_size=resolution // 8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32, attention_head_dim=4, class_embed_type="projection",
        projection_class_embeddings_input_dim=2 * CLIP_DIM)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 8, 8, 8),
                        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                        norm_num_groups=8, sample_size=resolution)
    enc = CLIPVisionModelWithProjection(CLIPVisionConfig(
        hidden_size=32, intermediate_size=37, num_hidden_layers=1, num_attention_heads=4, image_size=32,
        patch_size=8, projection_dim=CLIP_DIM))
    fe = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    pipe = StableUnCLIPImg2ImgPipeline(
        feature_extractor=fe, image_encoder=enc, image_normalizer=StableUnCLIPImageNormalizer(CLIP_DIM),
        image_noising_scheduler=DDPMScheduler(beta_schedule="squaredcos_cap_v2"), tokenizer=None,
        text_encoder=None, unet=unet, scheduler=DDIMScheduler(prediction_type="v_prediction"), vae=vae)

    b = StableUnCLIPBackend.__new__(StableUnCLIPBackend)
    GeneratorBackend.__init__(b, resolution)
    b.model_id, b.low_vram, b.cpu_offload, b.scheduler_name = "tiny", False, False, "ddim"
    b.torch_dtype, b.device_, b.clip_device = torch.float32, torch.device("cpu"), torch.device("cpu")
    b.feature_extractor, b.image_encoder, b.vae = fe, enc, vae
    b.clip_dim, b.scaling_factor, b.pipe, b._prompt = CLIP_DIM, float(vae.config.scaling_factor), None, None
    b.freeze()
    prompt = (torch.randn(1, 5, 32), torch.randn(1, 5, 32))
    b.attach_pipeline(pipe, prompt_embeds=prompt)
    return b


@pytest.fixture(scope="module")
def tiny_backend():
    return tiny_unclip_backend()


def test_real_backend_components_frozen(tiny_backend):
    b = tiny_backend
    for name, m in {"unet": b.unet, "vae": b.vae, "clip": b.image_encoder}.items():
        assert sum(p.numel() for p in m.parameters()) > 0, name
        assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 0, name
    assert b.n_trainable_parameters() == 0
    b.train()
    assert not b.training and not b.unet.training


def test_real_backend_encode_decode_generate(tiny_backend):
    b = tiny_backend
    x = torch.rand(2, 3, 40, 40)
    c = b.encode_image_embeds(x)
    z = b.encode_latents(x)
    assert c.shape == (2, CLIP_DIM) and z.shape == (2, 4, 8, 8)
    assert b.decode_latents(z).shape == (2, 3, 64, 64)
    out1 = b.generate(c, z, 0.75, seeds=[1, 2], num_inference_steps=4, guidance_scale=3.0)
    out2 = b.generate(c, z, 0.75, seeds=[1, 2], num_inference_steps=4, guidance_scale=3.0)
    out3 = b.generate(c, z, 0.75, seeds=[5, 6], num_inference_steps=4, guidance_scale=3.0)
    assert out1.shape == (2, 4, 8, 8) and torch.isfinite(out1).all()
    assert torch.allclose(out1, out2) and not torch.allclose(out1, out3)
    # strength -> 0 keeps the init latent; pure noise start ignores it
    assert torch.allclose(b.generate(c, z, 0.0, seeds=[1, 2], num_inference_steps=4), z, atol=1e-5)
    full_a = b.generate(c, z, 1.0, seeds=[1, 2], num_inference_steps=4, guidance_scale=1.0)
    full_b = b.generate(c, z * 0 + 3, 1.0, seeds=[1, 2], num_inference_steps=4, guidance_scale=1.0)
    assert torch.allclose(full_a, full_b)


def test_no_gradient_flows_into_backend(tiny_backend):
    b = tiny_backend
    with torch.enable_grad():
        z = b.encode_latents(torch.rand(1, 3, 64, 64))
    assert not z.requires_grad


def test_mock_backend_frozen():
    assert MockBackend().n_trainable_parameters() == 0


def test_stage3_only_new_adapter_trainable():
    from brainlatent.models.brain_model import build_brain_model

    model = build_brain_model(small_model_cfg(), NV, CLIP_DIM, (4, 8, 8))
    names = freeze_all_but_adapter(model, 7)
    assert names and all(n.startswith("adapters.adapters.subj07.") for n in names)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == sum(p.numel() for p in model.adapters[7].parameters())
    # frozen sub-networks stay in eval mode during training
    model.train()
    assert model.adapters.training and not model.encoder.training and not model.semantic_head.training
    # a stray trainable parameter is caught
    model.logit_scale.requires_grad_(True)
    with pytest.raises(AssertionError, match="logit_scale"):
        assert_only_adapter_trainable(model, 7)


def test_stage3_shared_up_projection_stays_frozen():
    from brainlatent.models.brain_model import build_brain_model

    cfg = small_model_cfg()
    cfg.adapter.shared_up = True
    model = build_brain_model(cfg, NV, CLIP_DIM, (4, 8, 8))
    names = freeze_all_but_adapter(model, 7)
    assert not any("shared_up" in n for n in names)
    assert not any(p.requires_grad for p in model.adapters.shared_up.parameters())
