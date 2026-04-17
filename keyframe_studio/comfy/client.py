from __future__ import annotations

import base64
import io
import time
from typing import Any

from PIL import Image

from .config import (
    ResolvedComfyUIConfig,
    list_available_checkpoints,
    list_available_loras,
    resolve_comfyui_config,
)
from .images import (
    ActorCropRegion,
    _build_actor_free_init_image,
    _composite_actor_crop,
    _crop_and_resize_image,
    _crop_image_data_url,
    _encode_image_data_url,
    _encode_png_base64,
    _open_data_url_image,
    _plan_actor_crop,
    _resolve_environment_denoise,
    _resolve_ground_denoise,
    _subtract_mask_data_url,
)
from .prompts import _build_workflow_prompt_bundle, _prepend_trigger_phrases
from .transport import (
    ComfyUIError,
    _extract_output_image_refs,
    _fetch_output_image,
    _queue_prompt,
    _select_output_image_ref_by_prefix,
    _wait_for_history,
    ping_comfyui,
    upload_reference_image,
)
from .workflows import build_external_workflow, list_external_workflow_names

__all__ = [
    "ComfyUIError",
    "ActorCropRegion",
    "ResolvedComfyUIConfig",
    "build_actor_inpaint_workflow",
    "build_environment_img2img_workflow",
    "build_holistic_img2img_workflow",
    "build_layered_img2img_workflow",
    "list_available_checkpoints",
    "list_available_loras",
    "ping_comfyui",
    "render_img2img_preview",
    "resolve_comfyui_config",
    "upload_reference_image",
]

def _append_workflow_node(workflow: dict[str, dict[str, Any]], class_type: str, inputs: dict[str, Any]) -> str:
    node_id = str(len(workflow) + 1)
    workflow[node_id] = {
        "class_type": class_type,
        "inputs": inputs,
    }
    return node_id


def _initialize_workflow_model_and_clip(
    workflow: dict[str, dict[str, Any]],
    *,
    checkpoint: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
) -> tuple[str, list[Any], list[Any]]:
    checkpoint_id = _append_workflow_node(workflow, "CheckpointLoaderSimple", {"ckpt_name": checkpoint})
    model_ref: list[Any] = [checkpoint_id, 0]
    clip_ref: list[Any] = [checkpoint_id, 1]

    if lora_name:
        lora_id = _append_workflow_node(
            workflow,
            "LoraLoader",
            {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora_name,
                "strength_model": lora_strength_model,
                "strength_clip": lora_strength_clip,
            },
        )
        model_ref = [lora_id, 0]
        clip_ref = [lora_id, 1]

    return checkpoint_id, model_ref, clip_ref


def build_environment_img2img_workflow(
    *,
    init_image_name: str,
    ground_mask_name: str,
    background_mask_name: str,
    depth_image_name: str,
    background_prompt: str,
    ground_prompt: str,
    negative_prompt: str,
    checkpoint: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    depth_controlnet: str,
    depth_strength: float,
    depth_start_percent: float,
    depth_end_percent: float,
    steps: int,
    cfg: float,
    background_denoise: float,
    ground_denoise: float,
    seed: int,
    sampler_name: str,
    scheduler: str,
    save_debug_intermediates: bool = False,
) -> dict[str, dict[str, Any]]:
    workflow: dict[str, dict[str, Any]] = {}

    init_image_id = _append_workflow_node(workflow, "LoadImage", {"image": init_image_name})
    checkpoint_id, model_ref, clip_ref = _initialize_workflow_model_and_clip(
        workflow,
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )
    controlnet_id = _append_workflow_node(
        workflow,
        "ControlNetLoader",
        {"control_net_name": depth_controlnet},
    )
    depth_id = _append_workflow_node(workflow, "LoadImage", {"image": depth_image_name})
    negative_text_id = _append_workflow_node(
        workflow,
        "CLIPTextEncode",
        {"text": negative_prompt, "clip": clip_ref},
    )
    background_text_id = _append_workflow_node(
        workflow,
        "CLIPTextEncode",
        {"text": background_prompt, "clip": clip_ref},
    )
    ground_text_id = _append_workflow_node(
        workflow,
        "CLIPTextEncode",
        {"text": ground_prompt, "clip": clip_ref},
    )
    if save_debug_intermediates:
        _append_workflow_node(
            workflow,
            "SaveImage",
            {
                "filename_prefix": "keyframe_studio_scene",
                "images": [init_image_id, 0],
            },
        )

    background_apply_id = _append_workflow_node(
        workflow,
        "ControlNetApplyAdvanced",
        {
            "positive": [background_text_id, 0],
            "negative": [negative_text_id, 0],
            "control_net": [controlnet_id, 0],
            "image": [depth_id, 0],
            "strength": depth_strength,
            "start_percent": depth_start_percent,
            "end_percent": depth_end_percent,
        },
    )
    background_mask_id = _append_workflow_node(
        workflow,
        "LoadImageMask",
        {"image": background_mask_name, "channel": "red"},
    )
    background_inpaint_id = _append_workflow_node(
        workflow,
        "InpaintModelConditioning",
        {
            "positive": [background_apply_id, 0],
            "negative": [background_apply_id, 1],
            "vae": [checkpoint_id, 2],
            "pixels": [init_image_id, 0],
            "mask": [background_mask_id, 0],
            "noise_mask": True,
        },
    )
    background_sample_id = _append_workflow_node(
        workflow,
        "KSampler",
        {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": background_denoise,
            "model": model_ref,
            "positive": [background_inpaint_id, 0],
            "negative": [background_inpaint_id, 1],
            "latent_image": [background_inpaint_id, 2],
        },
    )
    background_decode_id = _append_workflow_node(
        workflow,
        "VAEDecode",
        {"samples": [background_sample_id, 0], "vae": [checkpoint_id, 2]},
    )
    if save_debug_intermediates:
        _append_workflow_node(
            workflow,
            "SaveImage",
            {
                "filename_prefix": "keyframe_studio_background",
                "images": [background_decode_id, 0],
            },
        )

    ground_apply_id = _append_workflow_node(
        workflow,
        "ControlNetApplyAdvanced",
        {
            "positive": [ground_text_id, 0],
            "negative": [negative_text_id, 0],
            "control_net": [controlnet_id, 0],
            "image": [depth_id, 0],
            "strength": depth_strength,
            "start_percent": depth_start_percent,
            "end_percent": depth_end_percent,
        },
    )
    ground_mask_id = _append_workflow_node(
        workflow,
        "LoadImageMask",
        {"image": ground_mask_name, "channel": "red"},
    )
    ground_inpaint_id = _append_workflow_node(
        workflow,
        "InpaintModelConditioning",
        {
            "positive": [ground_apply_id, 0],
            "negative": [ground_apply_id, 1],
            "vae": [checkpoint_id, 2],
            "pixels": [background_decode_id, 0],
            "mask": [ground_mask_id, 0],
            "noise_mask": True,
        },
    )
    ground_sample_id = _append_workflow_node(
        workflow,
        "KSampler",
        {
            "seed": seed + 1,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": ground_denoise,
            "model": model_ref,
            "positive": [ground_inpaint_id, 0],
            "negative": [ground_inpaint_id, 1],
            "latent_image": [ground_inpaint_id, 2],
        },
    )
    ground_decode_id = _append_workflow_node(
        workflow,
        "VAEDecode",
        {"samples": [ground_sample_id, 0], "vae": [checkpoint_id, 2]},
    )
    if save_debug_intermediates:
        _append_workflow_node(
            workflow,
            "SaveImage",
            {
                "filename_prefix": "keyframe_studio_ground",
                "images": [ground_decode_id, 0],
            },
        )

    _append_workflow_node(
        workflow,
        "SaveImage",
        {
            "filename_prefix": "keyframe_studio_environment",
            "images": [ground_decode_id, 0],
        },
    )
    return workflow


def build_actor_inpaint_workflow(
    *,
    init_image_name: str,
    reference_image_name: str | None,
    actor_mask_name: str,
    depth_image_name: str,
    base_prompt: str,
    negative_prompt: str,
    checkpoint: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    ip_adapter_enabled: bool,
    ip_adapter_preset: str,
    ip_adapter_weight: float,
    ip_adapter_weight_type: str,
    ip_adapter_start_at: float,
    ip_adapter_end_at: float,
    ip_adapter_embeds_scaling: str,
    depth_controlnet: str,
    depth_strength: float,
    depth_start_percent: float,
    depth_end_percent: float,
    steps: int,
    cfg: float,
    denoise: float,
    seed: int,
    sampler_name: str,
    scheduler: str,
    pose_image_name: str | None = None,
    pose_controlnet: str | None = None,
    pose_strength: float = 0.9,
    pose_start_percent: float = 0.0,
    pose_end_percent: float = 1.0,
) -> dict[str, dict[str, Any]]:
    workflow: dict[str, dict[str, Any]] = {}

    init_image_id = _append_workflow_node(workflow, "LoadImage", {"image": init_image_name})
    checkpoint_id, model_ref, clip_ref = _initialize_workflow_model_and_clip(
        workflow,
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )
    controlnet_id = _append_workflow_node(
        workflow,
        "ControlNetLoader",
        {"control_net_name": depth_controlnet},
    )
    depth_id = _append_workflow_node(workflow, "LoadImage", {"image": depth_image_name})
    actor_mask_id = _append_workflow_node(
        workflow,
        "LoadImageMask",
        {"image": actor_mask_name, "channel": "red"},
    )
    base_text_id = _append_workflow_node(workflow, "CLIPTextEncode", {"text": base_prompt, "clip": clip_ref})
    negative_text_id = _append_workflow_node(
        workflow,
        "CLIPTextEncode",
        {"text": negative_prompt, "clip": clip_ref},
    )

    actor_model_ref = model_ref
    if ip_adapter_enabled and reference_image_name:
        reference_image_id = _append_workflow_node(workflow, "LoadImage", {"image": reference_image_name})
        prep_reference_id = _append_workflow_node(
            workflow,
            "PrepImageForClipVision",
            {
                "image": [reference_image_id, 0],
                "interpolation": "LANCZOS",
                "crop_position": "pad",
                "sharpening": 0.0,
            },
        )
        ip_adapter_loader_id = _append_workflow_node(
            workflow,
            "IPAdapterUnifiedLoader",
            {
                "model": model_ref,
                "preset": ip_adapter_preset,
            },
        )
        ip_adapter_apply_id = _append_workflow_node(
            workflow,
            "IPAdapterAdvanced",
            {
                "model": [ip_adapter_loader_id, 0],
                "ipadapter": [ip_adapter_loader_id, 1],
                "image": [prep_reference_id, 0],
                "weight": ip_adapter_weight,
                "weight_type": ip_adapter_weight_type,
                "combine_embeds": "concat",
                "start_at": ip_adapter_start_at,
                "end_at": ip_adapter_end_at,
                "embeds_scaling": ip_adapter_embeds_scaling,
                "attn_mask": [actor_mask_id, 0],
            },
        )
        actor_model_ref = [ip_adapter_apply_id, 0]

    actor_apply_id = _append_workflow_node(
        workflow,
        "ControlNetApplyAdvanced",
        {
            "positive": [base_text_id, 0],
            "negative": [negative_text_id, 0],
            "control_net": [controlnet_id, 0],
            "image": [depth_id, 0],
            "strength": depth_strength,
            "start_percent": depth_start_percent,
            "end_percent": depth_end_percent,
        },
    )
    actor_positive_ref: list[Any] = [actor_apply_id, 0]
    actor_negative_ref: list[Any] = [actor_apply_id, 1]
    if pose_controlnet and pose_image_name:
        pose_controlnet_id = _append_workflow_node(
            workflow,
            "ControlNetLoader",
            {"control_net_name": pose_controlnet},
        )
        pose_image_id = _append_workflow_node(workflow, "LoadImage", {"image": pose_image_name})
        pose_apply_id = _append_workflow_node(
            workflow,
            "ControlNetApplyAdvanced",
            {
                "positive": actor_positive_ref,
                "negative": actor_negative_ref,
                "control_net": [pose_controlnet_id, 0],
                "image": [pose_image_id, 0],
                "strength": pose_strength,
                "start_percent": pose_start_percent,
                "end_percent": pose_end_percent,
            },
        )
        actor_positive_ref = [pose_apply_id, 0]
        actor_negative_ref = [pose_apply_id, 1]

    actor_inpaint_id = _append_workflow_node(
        workflow,
        "InpaintModelConditioning",
        {
            "positive": actor_positive_ref,
            "negative": actor_negative_ref,
            "vae": [checkpoint_id, 2],
            "pixels": [init_image_id, 0],
            "mask": [actor_mask_id, 0],
            "noise_mask": True,
        },
    )
    actor_sample_id = _append_workflow_node(
        workflow,
        "KSampler",
        {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": denoise,
            "model": actor_model_ref,
            "positive": [actor_inpaint_id, 0],
            "negative": [actor_inpaint_id, 1],
            "latent_image": [actor_inpaint_id, 2],
        },
    )
    actor_decode_id = _append_workflow_node(
        workflow,
        "VAEDecode",
        {"samples": [actor_sample_id, 0], "vae": [checkpoint_id, 2]},
    )
    _append_workflow_node(
        workflow,
        "SaveImage",
        {
            "filename_prefix": "keyframe_studio_actor",
            "images": [actor_decode_id, 0],
        },
    )
    return workflow


def build_layered_img2img_workflow(
    *,
    init_image_name: str,
    reference_image_name: str | None,
    actor_mask_name: str,
    ground_mask_name: str,
    background_mask_name: str,
    depth_image_name: str,
    base_prompt: str,
    background_prompt: str,
    ground_prompt: str,
    negative_prompt: str,
    checkpoint: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    ip_adapter_enabled: bool,
    ip_adapter_preset: str,
    ip_adapter_weight: float,
    ip_adapter_weight_type: str,
    ip_adapter_start_at: float,
    ip_adapter_end_at: float,
    ip_adapter_embeds_scaling: str,
    depth_controlnet: str,
    depth_strength: float,
    depth_start_percent: float,
    depth_end_percent: float,
    steps: int,
    cfg: float,
    denoise: float,
    seed: int,
    sampler_name: str,
    scheduler: str,
    pose_image_name: str | None = None,
    pose_controlnet: str | None = None,
    pose_strength: float = 0.9,
    pose_start_percent: float = 0.0,
    pose_end_percent: float = 1.0,
    save_debug_intermediates: bool = False,
) -> dict[str, dict[str, Any]]:
    workflow: dict[str, dict[str, Any]] = {}

    init_image_id = _append_workflow_node(workflow, "LoadImage", {"image": init_image_name})
    checkpoint_id = _append_workflow_node(workflow, "CheckpointLoaderSimple", {"ckpt_name": checkpoint})
    model_ref: list[Any] = [checkpoint_id, 0]
    clip_ref: list[Any] = [checkpoint_id, 1]

    if lora_name:
        lora_id = _append_workflow_node(
            workflow,
            "LoraLoader",
            {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora_name,
                "strength_model": lora_strength_model,
                "strength_clip": lora_strength_clip,
            },
        )
        model_ref = [lora_id, 0]
        clip_ref = [lora_id, 1]

    controlnet_id = _append_workflow_node(
        workflow,
        "ControlNetLoader",
        {"control_net_name": depth_controlnet},
    )
    depth_id = _append_workflow_node(workflow, "LoadImage", {"image": depth_image_name})
    base_text_id = _append_workflow_node(workflow, "CLIPTextEncode", {"text": base_prompt, "clip": clip_ref})
    negative_text_id = _append_workflow_node(
        workflow,
        "CLIPTextEncode",
        {"text": negative_prompt, "clip": clip_ref},
    )
    background_text_id = _append_workflow_node(
        workflow,
        "CLIPTextEncode",
        {"text": background_prompt, "clip": clip_ref},
    )
    ground_text_id = _append_workflow_node(workflow, "CLIPTextEncode", {"text": ground_prompt, "clip": clip_ref})
    if save_debug_intermediates:
        _append_workflow_node(
            workflow,
            "SaveImage",
            {
                "filename_prefix": "keyframe_studio_scene",
                "images": [init_image_id, 0],
            },
        )

    # Use the actor-free proxy as the environment base so layout stays locked to the
    # upstream segmentation passes instead of being reimagined by an unmasked full-frame sample.
    background_apply_id = _append_workflow_node(
        workflow,
        "ControlNetApplyAdvanced",
        {
            "positive": [background_text_id, 0],
            "negative": [negative_text_id, 0],
            "control_net": [controlnet_id, 0],
            "image": [depth_id, 0],
            "strength": depth_strength,
            "start_percent": depth_start_percent,
            "end_percent": depth_end_percent,
        },
    )
    background_mask_id = _append_workflow_node(
        workflow,
        "LoadImageMask",
        {"image": background_mask_name, "channel": "red"},
    )
    background_inpaint_id = _append_workflow_node(
        workflow,
        "InpaintModelConditioning",
        {
            "positive": [background_apply_id, 0],
            "negative": [background_apply_id, 1],
            "vae": [checkpoint_id, 2],
            "pixels": [init_image_id, 0],
            "mask": [background_mask_id, 0],
            "noise_mask": True,
        },
    )
    background_sample_id = _append_workflow_node(
        workflow,
        "KSampler",
        {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": denoise,
            "model": model_ref,
            "positive": [background_inpaint_id, 0],
            "negative": [background_inpaint_id, 1],
            "latent_image": [background_inpaint_id, 2],
        },
    )
    background_decode_id = _append_workflow_node(
        workflow,
        "VAEDecode",
        {"samples": [background_sample_id, 0], "vae": [checkpoint_id, 2]},
    )
    if save_debug_intermediates:
        _append_workflow_node(
            workflow,
            "SaveImage",
            {
                "filename_prefix": "keyframe_studio_background",
                "images": [background_decode_id, 0],
            },
        )

    ground_apply_id = _append_workflow_node(
        workflow,
        "ControlNetApplyAdvanced",
        {
            "positive": [ground_text_id, 0],
            "negative": [negative_text_id, 0],
            "control_net": [controlnet_id, 0],
            "image": [depth_id, 0],
            "strength": depth_strength,
            "start_percent": depth_start_percent,
            "end_percent": depth_end_percent,
        },
    )
    ground_mask_id = _append_workflow_node(
        workflow,
        "LoadImageMask",
        {"image": ground_mask_name, "channel": "red"},
    )
    ground_inpaint_id = _append_workflow_node(
        workflow,
        "InpaintModelConditioning",
        {
            "positive": [ground_apply_id, 0],
            "negative": [ground_apply_id, 1],
            "vae": [checkpoint_id, 2],
            "pixels": [background_decode_id, 0],
            "mask": [ground_mask_id, 0],
            "noise_mask": True,
        },
    )
    ground_sample_id = _append_workflow_node(
        workflow,
        "KSampler",
        {
            "seed": seed + 1,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": denoise,
            "model": model_ref,
            "positive": [ground_inpaint_id, 0],
            "negative": [ground_inpaint_id, 1],
            "latent_image": [ground_inpaint_id, 2],
        },
    )
    ground_decode_id = _append_workflow_node(
        workflow,
        "VAEDecode",
        {"samples": [ground_sample_id, 0], "vae": [checkpoint_id, 2]},
    )
    if save_debug_intermediates:
        _append_workflow_node(
            workflow,
            "SaveImage",
            {
                "filename_prefix": "keyframe_studio_ground",
                "images": [ground_decode_id, 0],
            },
        )

    actor_mask_id = _append_workflow_node(
        workflow,
        "LoadImageMask",
        {"image": actor_mask_name, "channel": "red"},
    )
    actor_model_ref = model_ref
    if ip_adapter_enabled and reference_image_name:
        reference_image_id = _append_workflow_node(workflow, "LoadImage", {"image": reference_image_name})
        prep_reference_id = _append_workflow_node(
            workflow,
            "PrepImageForClipVision",
            {
                "image": [reference_image_id, 0],
                "interpolation": "LANCZOS",
                "crop_position": "pad",
                "sharpening": 0.0,
            },
        )
        ip_adapter_loader_id = _append_workflow_node(
            workflow,
            "IPAdapterUnifiedLoader",
            {
                "model": model_ref,
                "preset": ip_adapter_preset,
            },
        )
        ip_adapter_apply_id = _append_workflow_node(
            workflow,
            "IPAdapterAdvanced",
            {
                "model": [ip_adapter_loader_id, 0],
                "ipadapter": [ip_adapter_loader_id, 1],
                "image": [prep_reference_id, 0],
                "weight": ip_adapter_weight,
                "weight_type": ip_adapter_weight_type,
                "combine_embeds": "concat",
                "start_at": ip_adapter_start_at,
                "end_at": ip_adapter_end_at,
                "embeds_scaling": ip_adapter_embeds_scaling,
                "attn_mask": [actor_mask_id, 0],
            },
        )
        actor_model_ref = [ip_adapter_apply_id, 0]

    actor_apply_id = _append_workflow_node(
        workflow,
        "ControlNetApplyAdvanced",
        {
            "positive": [base_text_id, 0],
            "negative": [negative_text_id, 0],
            "control_net": [controlnet_id, 0],
            "image": [depth_id, 0],
            "strength": depth_strength,
            "start_percent": depth_start_percent,
            "end_percent": depth_end_percent,
        },
    )
    actor_positive_ref: list[Any] = [actor_apply_id, 0]
    actor_negative_ref: list[Any] = [actor_apply_id, 1]
    if pose_controlnet and pose_image_name:
        pose_controlnet_id = _append_workflow_node(
            workflow,
            "ControlNetLoader",
            {"control_net_name": pose_controlnet},
        )
        pose_image_id = _append_workflow_node(workflow, "LoadImage", {"image": pose_image_name})
        pose_apply_id = _append_workflow_node(
            workflow,
            "ControlNetApplyAdvanced",
            {
                "positive": actor_positive_ref,
                "negative": actor_negative_ref,
                "control_net": [pose_controlnet_id, 0],
                "image": [pose_image_id, 0],
                "strength": pose_strength,
                "start_percent": pose_start_percent,
                "end_percent": pose_end_percent,
            },
        )
        actor_positive_ref = [pose_apply_id, 0]
        actor_negative_ref = [pose_apply_id, 1]
    actor_inpaint_id = _append_workflow_node(
        workflow,
        "InpaintModelConditioning",
        {
            "positive": actor_positive_ref,
            "negative": actor_negative_ref,
            "vae": [checkpoint_id, 2],
            "pixels": [ground_decode_id, 0],
            "mask": [actor_mask_id, 0],
            "noise_mask": True,
        },
    )
    actor_sample_id = _append_workflow_node(
        workflow,
        "KSampler",
        {
            "seed": seed + 2,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": denoise,
            "model": actor_model_ref,
            "positive": [actor_inpaint_id, 0],
            "negative": [actor_inpaint_id, 1],
            "latent_image": [actor_inpaint_id, 2],
        },
    )
    actor_decode_id = _append_workflow_node(
        workflow,
        "VAEDecode",
        {"samples": [actor_sample_id, 0], "vae": [checkpoint_id, 2]},
    )
    _append_workflow_node(
        workflow,
        "SaveImage",
        {
            "filename_prefix": "keyframe_studio_preview",
            "images": [actor_decode_id, 0],
        },
    )
    return workflow


def build_holistic_img2img_workflow(
    *,
    init_image_name: str,
    reference_image_name: str | None,
    actor_mask_name: str | None,
    depth_image_name: str,
    pose_image_name: str | None,
    base_prompt: str,
    negative_prompt: str,
    checkpoint: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    ip_adapter_preset: str,
    ip_adapter_weight: float,
    ip_adapter_weight_type: str,
    ip_adapter_start_at: float,
    ip_adapter_end_at: float,
    ip_adapter_embeds_scaling: str,
    depth_controlnet: str,
    depth_strength: float,
    depth_start_percent: float,
    depth_end_percent: float,
    pose_controlnet: str | None,
    pose_strength: float,
    pose_start_percent: float,
    pose_end_percent: float,
    steps: int,
    cfg: float,
    denoise: float,
    seed: int,
    sampler_name: str,
    scheduler: str,
) -> dict[str, dict[str, Any]]:
    """Single-pass full-frame img2img.

    The proxy preview is encoded once; all ControlNets (depth + pose) and the
    IP-Adapter act on the full frame in a single KSampler call.  There are NO
    separate passes for background / ground / actor — the model sees the entire
    scene context during every denoising step, giving coherent lighting,
    pose-consistent character integration and natural ground/sky blending.

    IP-Adapter is constrained to the actor region via ``actor_mask_name`` so
    the reference character appearance does not bleed into the background.
    """
    workflow: dict[str, dict[str, Any]] = {}

    # ── Model + LoRA ─────────────────────────────────────────────────────────
    checkpoint_id, model_ref, clip_ref = _initialize_workflow_model_and_clip(
        workflow,
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )

    # ── Init image → latent ──────────────────────────────────────────────────
    init_image_id = _append_workflow_node(workflow, "LoadImage", {"image": init_image_name})
    vae_encode_id = _append_workflow_node(
        workflow,
        "VAEEncode",
        {"pixels": [init_image_id, 0], "vae": [checkpoint_id, 2]},
    )

    # ── Text conditioning ────────────────────────────────────────────────────
    positive_text_id = _append_workflow_node(workflow, "CLIPTextEncode", {"text": base_prompt, "clip": clip_ref})
    negative_text_id = _append_workflow_node(
        workflow, "CLIPTextEncode", {"text": negative_prompt, "clip": clip_ref}
    )
    positive_ref: list[Any] = [positive_text_id, 0]
    negative_ref: list[Any] = [negative_text_id, 0]

    # ── Depth ControlNet (full frame) ────────────────────────────────────────
    depth_cn_id = _append_workflow_node(
        workflow, "ControlNetLoader", {"control_net_name": depth_controlnet}
    )
    depth_img_id = _append_workflow_node(workflow, "LoadImage", {"image": depth_image_name})
    depth_apply_id = _append_workflow_node(
        workflow,
        "ControlNetApplyAdvanced",
        {
            "positive": positive_ref,
            "negative": negative_ref,
            "control_net": [depth_cn_id, 0],
            "image": [depth_img_id, 0],
            "strength": depth_strength,
            "start_percent": depth_start_percent,
            "end_percent": depth_end_percent,
        },
    )
    positive_ref = [depth_apply_id, 0]
    negative_ref = [depth_apply_id, 1]

    # ── Pose ControlNet (full frame, optional) ───────────────────────────────
    if pose_controlnet and pose_image_name:
        pose_cn_id = _append_workflow_node(
            workflow, "ControlNetLoader", {"control_net_name": pose_controlnet}
        )
        pose_img_id = _append_workflow_node(workflow, "LoadImage", {"image": pose_image_name})
        pose_apply_id = _append_workflow_node(
            workflow,
            "ControlNetApplyAdvanced",
            {
                "positive": positive_ref,
                "negative": negative_ref,
                "control_net": [pose_cn_id, 0],
                "image": [pose_img_id, 0],
                "strength": pose_strength,
                "start_percent": pose_start_percent,
                "end_percent": pose_end_percent,
            },
        )
        positive_ref = [pose_apply_id, 0]
        negative_ref = [pose_apply_id, 1]

    # ── IP-Adapter (actor region only, optional) ─────────────────────────────
    if reference_image_name:
        ref_img_id = _append_workflow_node(workflow, "LoadImage", {"image": reference_image_name})
        prep_ref_id = _append_workflow_node(
            workflow,
            "PrepImageForClipVision",
            {
                "image": [ref_img_id, 0],
                "interpolation": "LANCZOS",
                "crop_position": "pad",
                "sharpening": 0.0,
            },
        )
        ipa_loader_id = _append_workflow_node(
            workflow,
            "IPAdapterUnifiedLoader",
            {"model": model_ref, "preset": ip_adapter_preset},
        )
        ipa_inputs: dict[str, Any] = {
            "model": [ipa_loader_id, 0],
            "ipadapter": [ipa_loader_id, 1],
            "image": [prep_ref_id, 0],
            "weight": ip_adapter_weight,
            "weight_type": ip_adapter_weight_type,
            "combine_embeds": "concat",
            "start_at": ip_adapter_start_at,
            "end_at": ip_adapter_end_at,
            "embeds_scaling": ip_adapter_embeds_scaling,
        }
        if actor_mask_name:
            actor_mask_id = _append_workflow_node(
                workflow, "LoadImageMask", {"image": actor_mask_name, "channel": "red"}
            )
            ipa_inputs["attn_mask"] = [actor_mask_id, 0]
        ipa_apply_id = _append_workflow_node(workflow, "IPAdapterAdvanced", ipa_inputs)
        model_ref = [ipa_apply_id, 0]

    # ── Single KSampler (full frame) ─────────────────────────────────────────
    sample_id = _append_workflow_node(
        workflow,
        "KSampler",
        {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": denoise,
            "model": model_ref,
            "positive": positive_ref,
            "negative": negative_ref,
            "latent_image": [vae_encode_id, 0],
        },
    )
    decode_id = _append_workflow_node(
        workflow,
        "VAEDecode",
        {"samples": [sample_id, 0], "vae": [checkpoint_id, 2]},
    )
    _append_workflow_node(
        workflow,
        "SaveImage",
        {"filename_prefix": "keyframe_studio_holistic", "images": [decode_id, 0]},
    )
    return workflow



def render_img2img_preview(
    *,
    prompt: str,
    reference_image_base64: str,
    style_reference_image_base64: str | None = None,
    init_image_base64: str | None = None,
    pose_image_base64: str | None = None,
    actor_mask_base64: str,
    ground_mask_base64: str,
    background_mask_base64: str,
    depth_image_base64: str,
    checkpoint: str | None = None,
    lora_name: str | None = None,
    lora_trigger_words: str | None = None,
    lora_strength_model: float | None = None,
    lora_strength_clip: float | None = None,
    style_lora_enabled: bool | None = None,
    style_lora_name: str | None = None,
    style_lora_trigger_words: str | None = None,
    style_lora_strength_model: float | None = None,
    style_lora_strength_clip: float | None = None,
    negative_prompt: str | None = None,
    background_prompt: str | None = None,
    ground_prompt: str | None = None,
    ip_adapter_enabled: bool | None = None,
    ip_adapter_preset: str | None = None,
    ip_adapter_weight: float | None = None,
    ip_adapter_weight_type: str | None = None,
    ip_adapter_start_at: float | None = None,
    ip_adapter_end_at: float | None = None,
    ip_adapter_embeds_scaling: str | None = None,
    depth_controlnet: str | None = None,
    depth_strength: float | None = None,
    depth_start_percent: float | None = None,
    depth_end_percent: float | None = None,
    pose_controlnet: str | None = None,
    pose_strength: float | None = None,
    pose_start_percent: float | None = None,
    pose_end_percent: float | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
    seed: int | None = None,
    render_mode: str = "layered",
    workflow_name: str | None = None,
    save_debug_intermediates: bool = False,
) -> dict[str, Any]:
    config = resolve_comfyui_config()
    if not ping_comfyui(config.base_url):
        raise ComfyUIError("ComfyUI is not reachable. Please start the local ComfyUI server first.")

    resolved_init_image_base64 = init_image_base64 or reference_image_base64
    scene_init_image_base64 = _build_actor_free_init_image(
        resolved_init_image_base64,
        actor_mask_base64,
        ground_mask_data_url=ground_mask_base64,
    )
    environment_ground_mask_base64 = _subtract_mask_data_url(ground_mask_base64, actor_mask_base64)
    environment_background_mask_base64 = _subtract_mask_data_url(background_mask_base64, actor_mask_base64)
    controlnet_name = depth_controlnet or config.depth_controlnet_default
    pose_controlnet_name = pose_controlnet or config.pose_controlnet_default
    resolved_lora_name = (lora_name if lora_name is not None else config.lora_default) or None
    resolved_trigger_words = (
        lora_trigger_words if lora_trigger_words is not None else config.lora_trigger_words_default
    ).strip()
    resolved_style_lora_enabled = (
        style_lora_enabled if style_lora_enabled is not None else config.style_lora_enabled_default
    )
    resolved_style_lora_name = (
        style_lora_name if style_lora_name is not None else config.style_lora_default
    ) or None
    if not resolved_style_lora_enabled:
        resolved_style_lora_name = None
    resolved_style_lora_trigger_words = (
        style_lora_trigger_words
        if style_lora_trigger_words is not None
        else config.style_lora_trigger_words_default
    ).strip()
    resolved_base_prompt = prompt or config.base_prompt_default
    resolved_background_prompt = background_prompt or config.background_prompt_default
    resolved_ground_prompt = ground_prompt or config.ground_prompt_default
    resolved_ip_adapter_enabled = (
        ip_adapter_enabled if ip_adapter_enabled is not None else config.ip_adapter_enabled_default
    )
    resolved_ip_adapter_preset = ip_adapter_preset or config.ip_adapter_preset_default
    resolved_ip_adapter_weight = (
        ip_adapter_weight if ip_adapter_weight is not None else config.ip_adapter_weight_default
    )
    resolved_ip_adapter_weight_type = ip_adapter_weight_type or config.ip_adapter_weight_type_default
    resolved_ip_adapter_start_at = (
        ip_adapter_start_at if ip_adapter_start_at is not None else config.ip_adapter_start_at_default
    )
    resolved_ip_adapter_end_at = (
        ip_adapter_end_at if ip_adapter_end_at is not None else config.ip_adapter_end_at_default
    )
    resolved_ip_adapter_embeds_scaling = (
        ip_adapter_embeds_scaling
        if ip_adapter_embeds_scaling is not None
        else config.ip_adapter_embeds_scaling_default
    )
    resolved_pose_strength = pose_strength if pose_strength is not None else config.pose_strength_default
    resolved_pose_start_percent = (
        pose_start_percent if pose_start_percent is not None else config.pose_start_percent_default
    )
    resolved_pose_end_percent = pose_end_percent if pose_end_percent is not None else config.pose_end_percent_default
    reference_image_name = None
    if resolved_ip_adapter_enabled and reference_image_base64:
        reference_image_name = upload_reference_image(config.base_url, reference_image_base64)
    if not controlnet_name:
        raise ComfyUIError(
            "Depth ControlNet is not configured. Set `depth_controlnet_default` in configs/runtime/comfyui.yaml."
        )
    resolved_checkpoint = checkpoint or config.checkpoint_default or ""
    resolved_negative_prompt = negative_prompt or config.negative_prompt_default
    resolved_lora_strength_model = (
        lora_strength_model if lora_strength_model is not None else config.lora_strength_model_default
    )
    resolved_lora_strength_clip = (
        lora_strength_clip if lora_strength_clip is not None else config.lora_strength_clip_default
    )
    resolved_style_lora_strength_model = (
        style_lora_strength_model
        if style_lora_strength_model is not None
        else config.style_lora_strength_model_default
    )
    resolved_style_lora_strength_clip = (
        style_lora_strength_clip
        if style_lora_strength_clip is not None
        else config.style_lora_strength_clip_default
    )
    trigger_phrases: list[str] = []
    if resolved_lora_name and resolved_trigger_words:
        trigger_phrases.append(resolved_trigger_words)
    if resolved_style_lora_name and resolved_style_lora_trigger_words:
        trigger_phrases.append(resolved_style_lora_trigger_words)
    if trigger_phrases:
        resolved_base_prompt = _prepend_trigger_phrases(resolved_base_prompt, trigger_phrases)
        resolved_background_prompt = _prepend_trigger_phrases(resolved_background_prompt, trigger_phrases)
        resolved_ground_prompt = _prepend_trigger_phrases(resolved_ground_prompt, trigger_phrases)
    workflow_prompts = _build_workflow_prompt_bundle(
        workflow_name=workflow_name,
        base_prompt=resolved_base_prompt,
        background_prompt=resolved_background_prompt,
        ground_prompt=resolved_ground_prompt,
        has_pose=bool(pose_image_base64 and pose_controlnet_name),
        has_style_reference=bool(style_reference_image_base64),
        has_style_lora=bool(resolved_style_lora_name),
    )
    resolved_depth_strength = depth_strength if depth_strength is not None else config.depth_strength_default
    resolved_depth_start_percent = (
        depth_start_percent if depth_start_percent is not None else config.depth_start_percent_default
    )
    resolved_depth_end_percent = depth_end_percent if depth_end_percent is not None else config.depth_end_percent_default
    resolved_steps = steps or config.steps_default
    resolved_cfg = cfg or config.cfg_default
    resolved_denoise = denoise if denoise is not None else config.denoise_default
    resolved_seed = seed if seed is not None else int(time.time() * 1000) % 2147483647
    resolved_render_mode = "holistic" if render_mode == "holistic" else "layered"

    if workflow_name:
        if workflow_name not in list_external_workflow_names():
            raise ComfyUIError(
                f"Unknown external workflow `{workflow_name}`. Available: {', '.join(list_external_workflow_names())}"
            )

        external_init_name = upload_reference_image(config.base_url, resolved_init_image_base64)
        external_depth_name = upload_reference_image(config.base_url, depth_image_base64)
        external_pose_name = (
            upload_reference_image(config.base_url, pose_image_base64)
            if pose_image_base64 and pose_controlnet_name
            else None
        )
        external_reference_name = (
            upload_reference_image(config.base_url, reference_image_base64)
            if reference_image_base64
            else None
        )
        external_style_name = (
            upload_reference_image(config.base_url, style_reference_image_base64)
            if style_reference_image_base64
            else None
        )
        external_actor_mask_name = (
            upload_reference_image(config.base_url, actor_mask_base64)
            if actor_mask_base64
            else None
        )

        external_workflow, external_meta = build_external_workflow(
            workflow_name=workflow_name,
            prompt=workflow_prompts.get("external_pass1", resolved_base_prompt),
            negative_prompt=resolved_negative_prompt,
            checkpoint=resolved_checkpoint,
            init_image_name=external_init_name,
            pose_image_name=external_pose_name,
            depth_image_name=external_depth_name,
            reference_image_name=external_reference_name,
            style_image_name=external_style_name,
            actor_mask_name=external_actor_mask_name,
            pose_controlnet_name=pose_controlnet_name if external_pose_name is not None else None,
            depth_controlnet_name=controlnet_name,
            pose_strength=resolved_pose_strength,
            pose_start_percent=resolved_pose_start_percent,
            pose_end_percent=resolved_pose_end_percent,
            depth_strength=resolved_depth_strength,
            depth_start_percent=resolved_depth_start_percent,
            depth_end_percent=resolved_depth_end_percent,
            lora_name=resolved_lora_name,
            lora_strength_model=resolved_lora_strength_model,
            lora_strength_clip=resolved_lora_strength_clip,
            style_lora_name=resolved_style_lora_name,
            style_lora_strength_model=resolved_style_lora_strength_model,
            style_lora_strength_clip=resolved_style_lora_strength_clip,
            seed=resolved_seed,
            steps=resolved_steps,
            cfg=resolved_cfg,
            denoise=resolved_denoise,
            refine_prompt=workflow_prompts.get("external_pass2"),
        )
        external_prompt_id = _queue_prompt(config.base_url, external_workflow)
        external_history = _wait_for_history(config.base_url, external_prompt_id, timeout=300.0)
        external_refs = _extract_output_image_refs(external_history)
        external_prefix = str(external_meta["save_prefix"])
        external_image_ref = _select_output_image_ref_by_prefix(external_refs, external_prefix)
        external_image_bytes = _fetch_output_image(config.base_url, external_image_ref)
        external_image = Image.open(io.BytesIO(external_image_bytes)).convert("RGBA")

        debug_images: dict[str, str] = {}
        if save_debug_intermediates:
            debug_images["external_final"] = base64.b64encode(external_image_bytes).decode("utf-8")

        return {
            "prompt_id": external_prompt_id,
            "prompt_ids": {
                "external": external_prompt_id,
                "environment": "",
                "actor": "",
            },
            "image_ref": external_image_ref,
            "image_png_base64": _encode_png_base64(external_image),
            "prompt": resolved_base_prompt,
            "checkpoint": resolved_checkpoint,
            "lora_name": resolved_lora_name,
            "lora_trigger_words": resolved_trigger_words if resolved_lora_name else "",
            "style_lora_name": resolved_style_lora_name,
            "style_lora_trigger_words": resolved_style_lora_trigger_words if resolved_style_lora_name else "",
            "lora_strength_model": resolved_lora_strength_model,
            "lora_strength_clip": resolved_lora_strength_clip,
            "ip_adapter_enabled": bool(external_meta.get("ipadapter_enabled")),
            "ip_adapter_preset": external_meta.get("ip_adapter_preset"),
            "ip_adapter_weight": float(external_meta.get("ip_adapter_weight", 0.0)),
            "ip_adapter_weight_type": "precise_composition" if external_meta.get("ipadapter_enabled") else "",
            "ip_adapter_start_at": float(external_meta.get("ip_adapter_start_at", 0.0)),
            "ip_adapter_end_at": float(external_meta.get("ip_adapter_end_at", 0.0)),
            "steps": int(external_meta["pass1_steps"]),
            "cfg": float(external_meta["pass1_cfg"]),
            "denoise": float(external_meta["pass1_denoise"]),
            "pass2_steps": int(external_meta.get("pass2_steps", 0)),
            "pass2_cfg": float(external_meta.get("pass2_cfg", 0.0)),
            "pass2_denoise": float(external_meta.get("pass2_denoise", 0.0)),
            "environment_denoise": 0.0,
            "ground_denoise": 0.0,
            "negative_prompt": resolved_negative_prompt,
            "background_prompt": resolved_background_prompt,
            "ground_prompt": resolved_ground_prompt,
            "depth_controlnet": controlnet_name,
            "depth_strength": float(external_meta.get("depth_strength", 0.0)),
            "pose_controlnet": pose_controlnet_name if external_pose_name is not None else None,
            "pose_strength": float(external_meta.get("pose_strength", 0.0)),
            "pose_start_percent": float(external_meta.get("pose_start_percent", 0.0)),
            "pose_end_percent": float(external_meta.get("pose_end_percent", 0.0)),
            "actor_free_init_applied": False,
            "actor_render_strategy": f"external:{workflow_name}",
            "actor_crop_applied": False,
            "actor_mask_ratio": 0.0,
            "actor_crop_box": None,
            "workflow_prompts": workflow_prompts,
            "external_workflow_meta": external_meta,
            "workflow_name": workflow_name,
            "debug_images": debug_images,
        }

    if resolved_render_mode == "holistic":
        holistic_init_name = upload_reference_image(config.base_url, resolved_init_image_base64)
        holistic_depth_name = upload_reference_image(config.base_url, depth_image_base64)
        holistic_pose_name = None
        if pose_image_base64 and pose_controlnet_name:
            holistic_pose_name = upload_reference_image(config.base_url, pose_image_base64)
        holistic_actor_mask_name = None
        if actor_mask_base64:
            holistic_actor_mask_name = upload_reference_image(config.base_url, actor_mask_base64)

        holistic_workflow = build_holistic_img2img_workflow(
            init_image_name=holistic_init_name,
            reference_image_name=reference_image_name,
            actor_mask_name=holistic_actor_mask_name,
            depth_image_name=holistic_depth_name,
            pose_image_name=holistic_pose_name,
            base_prompt=resolved_base_prompt,
            negative_prompt=resolved_negative_prompt,
            checkpoint=resolved_checkpoint,
            lora_name=resolved_lora_name,
            lora_strength_model=resolved_lora_strength_model,
            lora_strength_clip=resolved_lora_strength_clip,
            ip_adapter_preset=resolved_ip_adapter_preset,
            ip_adapter_weight=resolved_ip_adapter_weight,
            ip_adapter_weight_type=resolved_ip_adapter_weight_type,
            ip_adapter_start_at=resolved_ip_adapter_start_at,
            ip_adapter_end_at=resolved_ip_adapter_end_at,
            ip_adapter_embeds_scaling=resolved_ip_adapter_embeds_scaling,
            depth_controlnet=controlnet_name,
            depth_strength=resolved_depth_strength,
            depth_start_percent=resolved_depth_start_percent,
            depth_end_percent=resolved_depth_end_percent,
            pose_controlnet=pose_controlnet_name if holistic_pose_name is not None else None,
            pose_strength=resolved_pose_strength,
            pose_start_percent=resolved_pose_start_percent,
            pose_end_percent=resolved_pose_end_percent,
            steps=resolved_steps,
            cfg=resolved_cfg,
            denoise=resolved_denoise,
            seed=resolved_seed,
            sampler_name=config.sampler_name,
            scheduler=config.scheduler,
        )
        holistic_prompt_id = _queue_prompt(config.base_url, holistic_workflow)
        holistic_history = _wait_for_history(config.base_url, holistic_prompt_id)
        holistic_image_refs = _extract_output_image_refs(holistic_history)
        holistic_image_ref = _select_output_image_ref_by_prefix(holistic_image_refs, "keyframe_studio_holistic")
        holistic_image_bytes = _fetch_output_image(config.base_url, holistic_image_ref)
        holistic_image = Image.open(io.BytesIO(holistic_image_bytes)).convert("RGBA")

        debug_images: dict[str, str] = {}
        if save_debug_intermediates:
            debug_images["holistic"] = base64.b64encode(holistic_image_bytes).decode("utf-8")

        return {
            "prompt_id": holistic_prompt_id,
            "prompt_ids": {
                "holistic": holistic_prompt_id,
                "environment": "",
                "actor": "",
            },
            "image_ref": holistic_image_ref,
            "image_png_base64": _encode_png_base64(holistic_image),
            "prompt": resolved_base_prompt,
            "checkpoint": resolved_checkpoint,
            "lora_name": resolved_lora_name,
            "lora_trigger_words": resolved_trigger_words if resolved_lora_name else "",
            "lora_strength_model": resolved_lora_strength_model,
            "lora_strength_clip": resolved_lora_strength_clip,
            "ip_adapter_enabled": resolved_ip_adapter_enabled and reference_image_name is not None,
            "ip_adapter_preset": resolved_ip_adapter_preset,
            "ip_adapter_weight": resolved_ip_adapter_weight,
            "ip_adapter_weight_type": resolved_ip_adapter_weight_type,
            "ip_adapter_start_at": resolved_ip_adapter_start_at,
            "ip_adapter_end_at": resolved_ip_adapter_end_at,
            "steps": resolved_steps,
            "cfg": resolved_cfg,
            "denoise": resolved_denoise,
            "pass2_steps": 0,
            "pass2_cfg": 0.0,
            "pass2_denoise": 0.0,
            "environment_denoise": 0.0,
            "ground_denoise": 0.0,
            "negative_prompt": resolved_negative_prompt,
            "background_prompt": resolved_background_prompt,
            "ground_prompt": resolved_ground_prompt,
            "depth_controlnet": controlnet_name,
            "depth_strength": resolved_depth_strength,
            "pose_controlnet": pose_controlnet_name if pose_image_base64 and pose_controlnet_name else None,
            "pose_strength": resolved_pose_strength if pose_image_base64 and pose_controlnet_name else 0.0,
            "pose_start_percent": resolved_pose_start_percent if pose_image_base64 and pose_controlnet_name else 0.0,
            "pose_end_percent": resolved_pose_end_percent if pose_image_base64 and pose_controlnet_name else 0.0,
            "actor_free_init_applied": False,
            "actor_render_strategy": "holistic_single_pass",
            "actor_crop_applied": False,
            "actor_mask_ratio": 0.0,
            "actor_crop_box": None,
            "workflow_prompts": workflow_prompts,
            "external_workflow_meta": {},
            "debug_images": debug_images,
        }

    actor_crop_region = _plan_actor_crop(actor_mask_base64)
    environment_denoise = _resolve_environment_denoise(
        resolved_denoise,
        actor_crop_region.full_mask_ratio if actor_crop_region is not None else 0.0,
    )
    ground_denoise = _resolve_ground_denoise(resolved_denoise, environment_denoise)

    environment_init_name = upload_reference_image(config.base_url, scene_init_image_base64)
    environment_ground_mask_name = upload_reference_image(config.base_url, environment_ground_mask_base64)
    environment_background_mask_name = upload_reference_image(config.base_url, environment_background_mask_base64)
    environment_depth_image_name = upload_reference_image(config.base_url, depth_image_base64)
    environment_workflow = build_environment_img2img_workflow(
        init_image_name=environment_init_name,
        ground_mask_name=environment_ground_mask_name,
        background_mask_name=environment_background_mask_name,
        depth_image_name=environment_depth_image_name,
        background_prompt=resolved_background_prompt,
        ground_prompt=resolved_ground_prompt,
        negative_prompt=resolved_negative_prompt,
        checkpoint=resolved_checkpoint,
        lora_name=resolved_lora_name,
        lora_strength_model=resolved_lora_strength_model,
        lora_strength_clip=resolved_lora_strength_clip,
        depth_controlnet=controlnet_name,
        depth_strength=resolved_depth_strength,
        depth_start_percent=resolved_depth_start_percent,
        depth_end_percent=resolved_depth_end_percent,
        steps=resolved_steps,
        cfg=resolved_cfg,
        background_denoise=environment_denoise,
        ground_denoise=ground_denoise,
        seed=resolved_seed,
        sampler_name=config.sampler_name,
        scheduler=config.scheduler,
        save_debug_intermediates=save_debug_intermediates,
    )
    environment_prompt_id = _queue_prompt(config.base_url, environment_workflow)
    environment_history = _wait_for_history(config.base_url, environment_prompt_id)
    environment_image_refs = _extract_output_image_refs(environment_history)
    environment_image_ref = _select_output_image_ref_by_prefix(environment_image_refs, "keyframe_studio_environment")
    environment_image_bytes = _fetch_output_image(config.base_url, environment_image_ref)
    environment_image = Image.open(io.BytesIO(environment_image_bytes)).convert("RGBA")

    debug_images: dict[str, str] = {}
    if save_debug_intermediates:
        for key, prefix in {
            "scene": "keyframe_studio_scene",
            "background": "keyframe_studio_background",
            "ground": "keyframe_studio_ground",
        }.items():
            for candidate in environment_image_refs:
                if candidate["filename"].startswith(prefix):
                    debug_images[key] = base64.b64encode(_fetch_output_image(config.base_url, candidate)).decode("utf-8")
                    break

    actor_render_strategy = "environment_only"
    actor_prompt_id = None
    final_image = environment_image
    final_image_ref = environment_image_ref

    if actor_crop_region is not None:
        actor_render_strategy = "instance_crop"
        actor_init_crop_image = _crop_and_resize_image(environment_image, actor_crop_region)
        actor_mask_crop_image = _crop_and_resize_image(
            _open_data_url_image(actor_mask_base64, mode="L"),
            actor_crop_region,
            is_mask=True,
        )
        ground_mask_crop_base64 = _crop_image_data_url(
            ground_mask_base64,
            actor_crop_region,
            mode="L",
            is_mask=True,
        )
        actor_mask_crop_base64 = _encode_image_data_url(actor_mask_crop_image, ext=".png")
        actor_init_crop_base64 = _build_actor_free_init_image(
            _encode_image_data_url(actor_init_crop_image, ext=".png"),
            actor_mask_crop_base64,
            ground_mask_data_url=ground_mask_crop_base64,
            dilation=31,
        )
        actor_init_crop_image = _open_data_url_image(actor_init_crop_base64, mode="RGBA")
        actor_depth_crop_base64 = _crop_image_data_url(
            depth_image_base64,
            actor_crop_region,
            mode="RGB",
        )
        actor_init_image_name = upload_reference_image(config.base_url, actor_init_crop_base64)
        actor_mask_name = upload_reference_image(config.base_url, actor_mask_crop_base64)
        actor_depth_image_name = upload_reference_image(config.base_url, actor_depth_crop_base64)

        actor_pose_image_name = None
        if pose_image_base64 and pose_controlnet_name:
            actor_pose_crop_base64 = _crop_image_data_url(
                pose_image_base64,
                actor_crop_region,
                mode="RGB",
            )
            actor_pose_image_name = upload_reference_image(config.base_url, actor_pose_crop_base64)
            if save_debug_intermediates:
                debug_images["actor_pose_crop"] = actor_pose_crop_base64.split(",", 1)[1]

        actor_workflow = build_actor_inpaint_workflow(
            init_image_name=actor_init_image_name,
            reference_image_name=reference_image_name,
            actor_mask_name=actor_mask_name,
            depth_image_name=actor_depth_image_name,
            base_prompt=resolved_base_prompt,
            negative_prompt=resolved_negative_prompt,
            checkpoint=resolved_checkpoint,
            lora_name=resolved_lora_name,
            lora_strength_model=resolved_lora_strength_model,
            lora_strength_clip=resolved_lora_strength_clip,
            ip_adapter_enabled=resolved_ip_adapter_enabled and reference_image_name is not None,
            ip_adapter_preset=resolved_ip_adapter_preset,
            ip_adapter_weight=resolved_ip_adapter_weight,
            ip_adapter_weight_type=resolved_ip_adapter_weight_type,
            ip_adapter_start_at=resolved_ip_adapter_start_at,
            ip_adapter_end_at=resolved_ip_adapter_end_at,
            ip_adapter_embeds_scaling=resolved_ip_adapter_embeds_scaling,
            depth_controlnet=controlnet_name,
            depth_strength=resolved_depth_strength,
            depth_start_percent=resolved_depth_start_percent,
            depth_end_percent=resolved_depth_end_percent,
            pose_image_name=actor_pose_image_name,
            pose_controlnet=pose_controlnet_name if actor_pose_image_name is not None else None,
            pose_strength=resolved_pose_strength,
            pose_start_percent=resolved_pose_start_percent,
            pose_end_percent=resolved_pose_end_percent,
            steps=resolved_steps,
            cfg=resolved_cfg,
            denoise=resolved_denoise,
            seed=resolved_seed + 2,
            sampler_name=config.sampler_name,
            scheduler=config.scheduler,
        )
        actor_prompt_id = _queue_prompt(config.base_url, actor_workflow)
        actor_history = _wait_for_history(config.base_url, actor_prompt_id)
        actor_image_refs = _extract_output_image_refs(actor_history)
        actor_image_ref = _select_output_image_ref_by_prefix(actor_image_refs, "keyframe_studio_actor")
        actor_image_bytes = _fetch_output_image(config.base_url, actor_image_ref)
        actor_image = Image.open(io.BytesIO(actor_image_bytes)).convert("RGBA")
        actor_mask_image = _open_data_url_image(actor_mask_base64, mode="L")
        final_image = _composite_actor_crop(
            environment_image,
            actor_init_crop_image,
            actor_image,
            actor_mask_image,
            actor_crop_region,
        )
        final_image_ref = {
            "filename": "keyframe_studio_preview_composited.png",
            "subfolder": "",
            "type": "composited",
        }
        if save_debug_intermediates:
            debug_images["environment"] = base64.b64encode(environment_image_bytes).decode("utf-8")
            debug_images["actor_init_crop"] = actor_init_crop_base64.split(",", 1)[1]
            debug_images["actor_mask_crop"] = actor_mask_crop_base64.split(",", 1)[1]
            debug_images["actor_render_crop"] = base64.b64encode(actor_image_bytes).decode("utf-8")
            debug_images["composited_preview"] = _encode_png_base64(final_image)

    return {
        "prompt_id": actor_prompt_id or environment_prompt_id,
        "prompt_ids": {
            "environment": environment_prompt_id,
            "actor": actor_prompt_id or "",
        },
        "image_ref": final_image_ref,
        "image_png_base64": _encode_png_base64(final_image),
        "prompt": resolved_base_prompt,
        "checkpoint": resolved_checkpoint,
        "lora_name": resolved_lora_name,
        "lora_trigger_words": resolved_trigger_words if resolved_lora_name else "",
        "lora_strength_model": resolved_lora_strength_model,
        "lora_strength_clip": resolved_lora_strength_clip,
        "ip_adapter_enabled": resolved_ip_adapter_enabled and reference_image_name is not None,
        "ip_adapter_preset": resolved_ip_adapter_preset,
        "ip_adapter_weight": resolved_ip_adapter_weight,
        "ip_adapter_weight_type": resolved_ip_adapter_weight_type,
        "ip_adapter_start_at": resolved_ip_adapter_start_at,
        "ip_adapter_end_at": resolved_ip_adapter_end_at,
        "steps": resolved_steps,
        "cfg": resolved_cfg,
        "denoise": resolved_denoise,
        "pass2_steps": 0,
        "pass2_cfg": 0.0,
        "pass2_denoise": 0.0,
        "environment_denoise": environment_denoise,
        "ground_denoise": ground_denoise,
        "negative_prompt": resolved_negative_prompt,
        "background_prompt": resolved_background_prompt,
        "ground_prompt": resolved_ground_prompt,
        "depth_controlnet": controlnet_name,
        "depth_strength": resolved_depth_strength,
        "pose_controlnet": pose_controlnet_name if pose_image_base64 and pose_controlnet_name else None,
        "pose_strength": resolved_pose_strength if pose_image_base64 and pose_controlnet_name else 0.0,
        "pose_start_percent": resolved_pose_start_percent if pose_image_base64 and pose_controlnet_name else 0.0,
        "pose_end_percent": resolved_pose_end_percent if pose_image_base64 and pose_controlnet_name else 0.0,
        "actor_free_init_applied": True,
        "actor_render_strategy": actor_render_strategy,
        "actor_crop_applied": actor_crop_region is not None,
        "actor_mask_ratio": actor_crop_region.full_mask_ratio if actor_crop_region is not None else 0.0,
        "actor_crop_box": list(actor_crop_region.box) if actor_crop_region is not None else None,
        "workflow_prompts": workflow_prompts,
        "external_workflow_meta": {},
        "debug_images": debug_images,
    }
