"""Build the PersonaLive neutral portrait pipeline from local weights."""
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKL
from omegaconf import OmegaConf
from transformers import AttentionInterface, CLIPVisionModelWithProjection

from .liveportrait.motion_extractor import MotionExtractor
from .models.motion_encoder.encoder import MotEncoder
from .models.pose_guider import PoseGuider
from .models.unet_2d_condition import UNet2DConditionModel
from .models.unet_3d import UNet3DConditionModel
from .pipelines.pipeline_pose2vid import Pose2VideoPipeline
from .scheduler.scheduler_ddim import DDIMScheduler


def _portrait_attention(module, query, key, value, attention_mask, scaling, **kwargs):
    """Preserve the portrait encoder's query scaling and half-precision softmax."""
    scores = (query * scaling) @ key.transpose(-1, -2)
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(dim=-1)
    return (weights @ value).transpose(1, 2).contiguous(), weights


def _read(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _build_unets(config_path, checkpoints, options, device):
    # The portrait checkpoints contain every spatial and temporal parameter.
    config = UNet2DConditionModel.load_config(config_path)
    with init_empty_weights():
        reference = UNet2DConditionModel.from_config(config)
        denoiser = UNet3DConditionModel.from_spatial_config(config, **options)

    reference.load_state_dict(_read(checkpoints / "reference_unet.pth"), strict=True, assign=True)
    reference.to(device=device, dtype=torch.float16).eval()
    state = _read(checkpoints / "denoising_unet.pth")
    state.update(_read(checkpoints / "temporal_module.pth"))
    denoiser.load_state_dict(state, strict=True, assign=True)
    denoiser.to(device=device, dtype=torch.float16)
    return reference, denoiser


def build_pipeline(weights, device):
    weight_dtype = torch.float16
    spatial = weights / "sd-image-variations-diffusers"
    checkpoints = weights / "personalive"
    infer_config = OmegaConf.load(Path(__file__).with_name("inference.yaml"))
    vae = AutoencoderKL.from_pretrained(
        weights / "sd-vae-ft-mse", local_files_only=True, use_safetensors=True
    ).to(device, dtype=weight_dtype)
    reference_unet, denoising_unet = _build_unets(
        spatial / "unet/config.json", checkpoints, infer_config.unet_additional_kwargs, device
    )

    motion_encoder = MotEncoder().to(dtype=weight_dtype, device=device).eval()
    pose_guider = PoseGuider().to(device=device, dtype=weight_dtype)
    pose_encoder = MotionExtractor(num_kp=21).to(device=device, dtype=weight_dtype).eval()
    AttentionInterface.register("mugenmorph_clip", _portrait_attention)
    image_enc = CLIPVisionModelWithProjection.from_pretrained(
        spatial / "image_encoder", attn_implementation="mugenmorph_clip",
        local_files_only=True, weights_only=True,
    ).to(dtype=weight_dtype, device=device)

    sched_kwargs = OmegaConf.to_container(infer_config.noise_scheduler_kwargs)
    scheduler = DDIMScheduler(**sched_kwargs)

    motion_encoder.load_state_dict(_read(checkpoints / "motion_encoder.pth"), strict=True)
    pose_guider.load_state_dict(_read(checkpoints / "pose_guider.pth"), strict=True)
    pose_encoder.load_state_dict(_read(checkpoints / "motion_extractor.pth"), strict=False)

    pipe = Pose2VideoPipeline(
        vae=vae,
        image_encoder=image_enc,
        reference_unet=reference_unet,
        denoising_unet=denoising_unet,
        motion_encoder=motion_encoder,
        pose_encoder=pose_encoder,
        pose_guider=pose_guider,
        scheduler=scheduler,
    ).to(device)
    return pipe
