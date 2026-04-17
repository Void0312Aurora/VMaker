from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
EXTERNAL_WORKFLOWS_DIR = ROOT_DIR / "resources" / "external_workflows"
OFFICIAL_WORKFLOWS_DIR = EXTERNAL_WORKFLOWS_DIR / "official"
COMMUNITY_WORKFLOWS_DIR = EXTERNAL_WORKFLOWS_DIR / "community"

OFFICIAL_POSE_2PASS_TEMPLATE = OFFICIAL_WORKFLOWS_DIR / "official_2_pass_pose_worship.png"
OFFICIAL_DEPTH_TEMPLATE = OFFICIAL_WORKFLOWS_DIR / "official_depth_controlnet.png"
COMMUNITY_IPADAPTER_PRECISE_TEMPLATE = COMMUNITY_WORKFLOWS_DIR / "ipadapter_precise_composition.json"
COMMUNITY_IPADAPTER_REGIONAL_TEMPLATE = COMMUNITY_WORKFLOWS_DIR / "ipadapter_regional_conditioning.json"
COMMUNITY_IPADAPTER_ADVANCED_TEMPLATE = COMMUNITY_WORKFLOWS_DIR / "ipadapter_advanced.json"
COMMUNITY_IPADAPTER_STYLE_TEMPLATE = COMMUNITY_WORKFLOWS_DIR / "ipadapter_style_composition.json"

WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE = "official_pose_depth_precise"
WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE_LOWREF = "official_pose_depth_precise_lowref"
WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL = "official_pose_depth_regional"
WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED = "official_pose_depth_advanced"
WORKFLOW_OFFICIAL_IMG2IMG_MINIMAL = "official_img2img_minimal"
WORKFLOW_OFFICIAL_IMG2IMG_POSE_MINIMAL = "official_img2img_pose_minimal"
WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL = "official_img2img_pose_character_minimal"
WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL = "official_img2img_pose_character_style_minimal"

# Extracted from official Comfy-Org image_to_image/workflow.png prompt metadata.
OFFICIAL_IMG2IMG_TEMPLATE: dict[str, dict[str, Any]] = {
    "23": {"inputs": {"ckpt_name": "__CKPT__"}, "class_type": "CheckpointLoaderSimple"},
    "24": {"inputs": {"text": "__PROMPT__", "clip": ["23", 1]}, "class_type": "CLIPTextEncode"},
    "25": {"inputs": {"text": "__NEG__", "clip": ["23", 1]}, "class_type": "CLIPTextEncode"},
    "26": {
        "inputs": {
            "seed": 1,
            "steps": 15,
            "cfg": 8.0,
            "sampler_name": "dpmpp_2m",
            "scheduler": "normal",
            "denoise": 0.87,
            "model": ["23", 0],
            "positive": ["24", 0],
            "negative": ["25", 0],
            "latent_image": ["28", 0],
        },
        "class_type": "KSampler",
    },
    "27": {"inputs": {"samples": ["26", 0], "vae": ["23", 2]}, "class_type": "VAEDecode"},
    "28": {"inputs": {"pixels": ["29", 0], "vae": ["23", 2]}, "class_type": "VAEEncode"},
    "29": {"inputs": {"image": "__INIT_IMAGE__", "upload": "image"}, "class_type": "LoadImage"},
    "30": {"inputs": {"images": ["27", 0], "filename_prefix": "official_img2img"}, "class_type": "SaveImage"},
}


@dataclass(frozen=True, slots=True)
class IPAdapterPreciseDefaults:
    preset: str
    weight: float
    composition_boost: float
    combine_embeds: str
    start_at: float
    end_at: float
    embeds_scaling: str


@dataclass(frozen=True, slots=True)
class IPAdapterRegionalDefaults:
    preset: str
    image_weight: float
    prompt_weight: float
    weight_type: str
    start_at: float
    end_at: float


@dataclass(frozen=True, slots=True)
class IPAdapterAdvancedDefaults:
    model_name: str
    clip_vision_name: str
    weight: float
    weight_type: str
    combine_embeds: str
    start_at: float
    end_at: float
    embeds_scaling: str
    interpolation: str
    crop_position: str
    sharpening: float


@dataclass(frozen=True, slots=True)
class IPAdapterStyleDefaults:
    preset: str
    style_weight: float
    composition_weight: float
    expand_style: bool
    combine_embeds: str
    start_at: float
    end_at: float
    embeds_scaling: str


@dataclass(frozen=True, slots=True)
class LoraBinding:
    name: str
    strength_model: float
    strength_clip: float


def list_external_workflow_names() -> list[str]:
    return [
        WORKFLOW_OFFICIAL_IMG2IMG_MINIMAL,
        WORKFLOW_OFFICIAL_IMG2IMG_POSE_MINIMAL,
        WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL,
        WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
        WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE,
        WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE_LOWREF,
        WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL,
        WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED,
    ]


def _load_prompt_template_from_png(path: Path) -> dict[str, dict[str, Any]]:
    image = Image.open(path)
    prompt = image.info.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"PNG workflow metadata missing `prompt`: {path}")
    return json.loads(prompt)


def _load_ipadapter_precise_defaults(path: Path) -> IPAdapterPreciseDefaults:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = payload.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError(f"Unexpected workflow JSON shape in {path}")

    loader = next((node for node in nodes if node.get("type") == "IPAdapterUnifiedLoader"), None)
    precise = next((node for node in nodes if node.get("type") == "IPAdapterPreciseComposition"), None)
    if not isinstance(loader, dict) or not isinstance(precise, dict):
        raise ValueError(f"IPAdapter example missing required nodes in {path}")

    loader_widgets = loader.get("widgets_values") or []
    precise_widgets = precise.get("widgets_values") or []
    if len(loader_widgets) < 1 or len(precise_widgets) < 6:
        raise ValueError(f"IPAdapter example widgets missing defaults in {path}")

    return IPAdapterPreciseDefaults(
        preset=str(loader_widgets[0]),
        weight=float(precise_widgets[0]),
        composition_boost=float(precise_widgets[1]),
        combine_embeds=str(precise_widgets[2]),
        start_at=float(precise_widgets[3]),
        end_at=float(precise_widgets[4]),
        embeds_scaling=str(precise_widgets[5]),
    )


def _load_ipadapter_regional_defaults(path: Path) -> IPAdapterRegionalDefaults:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = payload.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError(f"Unexpected workflow JSON shape in {path}")

    loader = next((node for node in nodes if node.get("type") == "IPAdapterUnifiedLoader"), None)
    regional = next((node for node in nodes if node.get("type") == "IPAdapterRegionalConditioning"), None)
    if not isinstance(loader, dict) or not isinstance(regional, dict):
        raise ValueError(f"IPAdapter regional example missing required nodes in {path}")

    loader_widgets = loader.get("widgets_values") or []
    regional_widgets = regional.get("widgets_values") or []
    if len(loader_widgets) < 1 or len(regional_widgets) < 5:
        raise ValueError(f"IPAdapter regional example widgets missing defaults in {path}")

    return IPAdapterRegionalDefaults(
        preset=str(loader_widgets[0]),
        image_weight=float(regional_widgets[0]),
        prompt_weight=float(regional_widgets[1]),
        weight_type=str(regional_widgets[2]),
        start_at=float(regional_widgets[3]),
        end_at=float(regional_widgets[4]),
    )


def _load_ipadapter_advanced_defaults(path: Path) -> IPAdapterAdvancedDefaults:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = payload.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError(f"Unexpected workflow JSON shape in {path}")

    advanced = next((node for node in nodes if node.get("type") == "IPAdapterAdvanced"), None)
    model_loader = next((node for node in nodes if node.get("type") == "IPAdapterModelLoader"), None)
    clip_loader = next((node for node in nodes if node.get("type") == "CLIPVisionLoader"), None)
    prep = next((node for node in nodes if node.get("type") == "PrepImageForClipVision"), None)
    if not all(isinstance(node, dict) for node in [advanced, model_loader, clip_loader, prep]):
        raise ValueError(f"IPAdapter advanced example missing required nodes in {path}")

    advanced_widgets = advanced.get("widgets_values") or []
    model_widgets = model_loader.get("widgets_values") or []
    clip_widgets = clip_loader.get("widgets_values") or []
    prep_widgets = prep.get("widgets_values") or []
    if len(advanced_widgets) < 6 or len(model_widgets) < 1 or len(clip_widgets) < 1 or len(prep_widgets) < 3:
        raise ValueError(f"IPAdapter advanced example widgets missing defaults in {path}")

    return IPAdapterAdvancedDefaults(
        model_name=str(model_widgets[0]),
        clip_vision_name=str(clip_widgets[0]),
        weight=float(advanced_widgets[0]),
        weight_type=str(advanced_widgets[1]),
        combine_embeds=str(advanced_widgets[2]),
        start_at=float(advanced_widgets[3]),
        end_at=float(advanced_widgets[4]),
        embeds_scaling=str(advanced_widgets[5]),
        interpolation=str(prep_widgets[0]),
        crop_position=str(prep_widgets[1]),
        sharpening=float(prep_widgets[2]),
    )


def _load_ipadapter_style_defaults(path: Path) -> IPAdapterStyleDefaults:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = payload.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError(f"Unexpected workflow JSON shape in {path}")

    loader = next((node for node in nodes if node.get("type") == "IPAdapterUnifiedLoader"), None)
    style = next((node for node in nodes if node.get("type") == "IPAdapterStyleComposition"), None)
    if not isinstance(loader, dict) or not isinstance(style, dict):
        raise ValueError(f"IPAdapter style example missing required nodes in {path}")

    loader_widgets = loader.get("widgets_values") or []
    style_widgets = style.get("widgets_values") or []
    if len(loader_widgets) < 1 or len(style_widgets) < 6:
        raise ValueError(f"IPAdapter style example widgets missing defaults in {path}")

    return IPAdapterStyleDefaults(
        preset=str(loader_widgets[0]),
        style_weight=float(style_widgets[0]),
        composition_weight=float(style_widgets[1]),
        expand_style=bool(style_widgets[2]),
        combine_embeds=str(style_widgets[3]),
        start_at=float(style_widgets[4]),
        end_at=float(style_widgets[5]),
        embeds_scaling=str(style_widgets[6] if len(style_widgets) > 6 else "V only"),
    )


def _next_prompt_node_id(workflow: dict[str, dict[str, Any]]) -> str:
    return str(max(int(node_id) for node_id in workflow) + 1)


def _append_prompt_node(
    workflow: dict[str, dict[str, Any]],
    *,
    class_type: str,
    inputs: dict[str, Any],
) -> str:
    node_id = _next_prompt_node_id(workflow)
    workflow[node_id] = {
        "class_type": class_type,
        "inputs": inputs,
    }
    return node_id


def _append_precise_ipadapter_model(
    workflow: dict[str, dict[str, Any]],
    *,
    model_ref: list[Any],
    reference_image_name: str,
    precise_defaults: IPAdapterPreciseDefaults,
    weight: float,
    composition_boost: float,
    end_at: float,
    actor_mask_name: str | None = None,
) -> list[Any]:
    ip_loader_id = _append_prompt_node(
        workflow,
        class_type="IPAdapterUnifiedLoader",
        inputs={
            "model": model_ref,
            "preset": precise_defaults.preset,
        },
    )
    reference_load_id = _append_prompt_node(
        workflow,
        class_type="LoadImage",
        inputs={"image": reference_image_name, "upload": "image"},
    )
    precise_inputs: dict[str, Any] = {
        "model": [ip_loader_id, 0],
        "ipadapter": [ip_loader_id, 1],
        "image": [reference_load_id, 0],
        "weight": weight,
        "composition_boost": composition_boost,
        "combine_embeds": precise_defaults.combine_embeds,
        "start_at": precise_defaults.start_at,
        "end_at": end_at,
        "embeds_scaling": precise_defaults.embeds_scaling,
    }
    if actor_mask_name:
        actor_mask_load_id = _append_prompt_node(
            workflow,
            class_type="LoadImageMask",
            inputs={
                "image": actor_mask_name,
                "channel": "red",
            },
        )
        precise_inputs["attn_mask"] = [actor_mask_load_id, 0]
    precise_node_id = _append_prompt_node(
        workflow,
        class_type="IPAdapterPreciseComposition",
        inputs=precise_inputs,
    )
    return [precise_node_id, 0]


def _save_prefix_for(workflow_name: str, suffix: str) -> str:
    return f"keyframe_studio_{workflow_name}_{suffix}"


def _apply_checkpoint_with_optional_lora(
    workflow: dict[str, dict[str, Any]],
    *,
    checkpoint_node_id: str,
    checkpoint: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
) -> tuple[list[Any], list[Any], list[Any]]:
    workflow[checkpoint_node_id]["inputs"]["ckpt_name"] = checkpoint
    model_ref: list[Any] = [checkpoint_node_id, 0]
    clip_ref: list[Any] = [checkpoint_node_id, 1]
    vae_ref: list[Any] = [checkpoint_node_id, 2]

    lora_bindings: list[LoraBinding] = []
    if lora_name:
        lora_bindings.append(
            LoraBinding(
                name=lora_name,
                strength_model=lora_strength_model,
                strength_clip=lora_strength_clip,
            )
        )
    model_ref, clip_ref = _apply_lora_stack(
        workflow,
        model_ref=model_ref,
        clip_ref=clip_ref,
        lora_bindings=lora_bindings,
    )

    return model_ref, clip_ref, vae_ref


def _apply_lora_stack(
    workflow: dict[str, dict[str, Any]],
    *,
    model_ref: list[Any],
    clip_ref: list[Any],
    lora_bindings: list[LoraBinding],
) -> tuple[list[Any], list[Any]]:
    seen_names: set[str] = set()
    for binding in lora_bindings:
        normalized_name = binding.name.strip()
        if not normalized_name or normalized_name in seen_names:
            continue
        lora_node_id = _append_prompt_node(
            workflow,
            class_type="LoraLoader",
            inputs={
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": normalized_name,
                "strength_model": binding.strength_model,
                "strength_clip": binding.strength_clip,
            },
        )
        model_ref = [lora_node_id, 0]
        clip_ref = [lora_node_id, 1]
        seen_names.add(normalized_name)
    return model_ref, clip_ref


def build_external_workflow(
    *,
    workflow_name: str,
    prompt: str,
    negative_prompt: str,
    checkpoint: str,
    init_image_name: str,
    pose_image_name: str | None,
    depth_image_name: str,
    reference_image_name: str | None,
    style_image_name: str | None,
    actor_mask_name: str | None,
    pose_controlnet_name: str | None,
    depth_controlnet_name: str,
    pose_strength: float,
    pose_start_percent: float,
    pose_end_percent: float,
    depth_strength: float,
    depth_start_percent: float,
    depth_end_percent: float,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    style_lora_name: str | None,
    style_lora_strength_model: float,
    style_lora_strength_clip: float,
    seed: int,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
    refine_prompt: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_MINIMAL:
        return build_official_img2img_pose_minimal_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=None,
            depth_image_name=depth_image_name,
            reference_image_name=None,
            style_image_name=None,
            actor_mask_name=None,
            pose_controlnet_name=None,
            depth_controlnet_name=depth_controlnet_name,
            pose_strength=pose_strength,
            pose_start_percent=pose_start_percent,
            pose_end_percent=pose_end_percent,
            depth_strength=depth_strength,
            depth_start_percent=depth_start_percent,
            depth_end_percent=depth_end_percent,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
            refine_prompt=refine_prompt,
            workflow_label=WORKFLOW_OFFICIAL_IMG2IMG_MINIMAL,
        )
    if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_MINIMAL:
        return build_official_img2img_pose_minimal_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            reference_image_name=None,
            style_image_name=None,
            actor_mask_name=None,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            pose_strength=pose_strength,
            pose_start_percent=pose_start_percent,
            pose_end_percent=pose_end_percent,
            depth_strength=depth_strength,
            depth_start_percent=depth_start_percent,
            depth_end_percent=depth_end_percent,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
            refine_prompt=refine_prompt,
            workflow_label=WORKFLOW_OFFICIAL_IMG2IMG_POSE_MINIMAL,
        )
    if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL:
        return build_official_img2img_pose_minimal_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            reference_image_name=reference_image_name,
            style_image_name=None,
            actor_mask_name=actor_mask_name,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            pose_strength=pose_strength,
            pose_start_percent=pose_start_percent,
            pose_end_percent=pose_end_percent,
            depth_strength=depth_strength,
            depth_start_percent=depth_start_percent,
            depth_end_percent=depth_end_percent,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
            refine_prompt=refine_prompt,
            workflow_label=WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL,
        )
    if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL:
        return build_official_img2img_pose_minimal_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            reference_image_name=reference_image_name,
            style_image_name=style_image_name,
            actor_mask_name=actor_mask_name,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            pose_strength=pose_strength,
            pose_start_percent=pose_start_percent,
            pose_end_percent=pose_end_percent,
            depth_strength=depth_strength,
            depth_start_percent=depth_start_percent,
            depth_end_percent=depth_end_percent,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
            refine_prompt=refine_prompt,
            workflow_label=WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
        )
    if workflow_name == WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE:
        return build_official_pose_depth_precise_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            reference_image_name=reference_image_name,
            style_image_name=style_image_name,
            actor_mask_name=actor_mask_name,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
        )
    if workflow_name == WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE_LOWREF:
        return build_official_pose_depth_precise_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            reference_image_name=reference_image_name,
            style_image_name=style_image_name,
            actor_mask_name=actor_mask_name,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
            precise_weight_override=0.35,
            precise_composition_boost_override=0.15,
            workflow_label=WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE_LOWREF,
        )
    if workflow_name == WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL:
        return build_official_pose_depth_regional_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            reference_image_name=reference_image_name,
            style_image_name=style_image_name,
            actor_mask_name=actor_mask_name,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
        )
    if workflow_name == WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED:
        return build_official_pose_depth_advanced_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            init_image_name=init_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            reference_image_name=reference_image_name,
            style_image_name=style_image_name,
            actor_mask_name=actor_mask_name,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            style_lora_name=style_lora_name,
            style_lora_strength_model=style_lora_strength_model,
            style_lora_strength_clip=style_lora_strength_clip,
            seed=seed,
            steps=steps,
            cfg=cfg,
            denoise=denoise,
        )
    raise ValueError(f"Unsupported external workflow: {workflow_name}")


def build_official_img2img_pose_minimal_workflow(
    *,
    prompt: str,
    negative_prompt: str,
    checkpoint: str,
    init_image_name: str,
    pose_image_name: str | None,
    depth_image_name: str,
    reference_image_name: str | None,
    style_image_name: str | None,
    actor_mask_name: str | None,
    pose_controlnet_name: str | None,
    depth_controlnet_name: str,
    pose_strength: float,
    pose_start_percent: float,
    pose_end_percent: float,
    depth_strength: float,
    depth_start_percent: float,
    depth_end_percent: float,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    style_lora_name: str | None,
    style_lora_strength_model: float,
    style_lora_strength_clip: float,
    seed: int,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
    refine_prompt: str | None = None,
    workflow_label: str = WORKFLOW_OFFICIAL_IMG2IMG_POSE_MINIMAL,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    workflow = copy.deepcopy(OFFICIAL_IMG2IMG_TEMPLATE)
    precise_defaults = _load_ipadapter_precise_defaults(COMMUNITY_IPADAPTER_PRECISE_TEMPLATE)

    model_ref, clip_ref, vae_ref = _apply_checkpoint_with_optional_lora(
        workflow,
        checkpoint_node_id="23",
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )
    model_ref, clip_ref = _apply_lora_stack(
        workflow,
        model_ref=model_ref,
        clip_ref=clip_ref,
        lora_bindings=[
            LoraBinding(
                name=style_lora_name or "",
                strength_model=style_lora_strength_model,
                strength_clip=style_lora_strength_clip,
            )
        ],
    )
    workflow["24"]["inputs"]["text"] = prompt
    workflow["24"]["inputs"]["clip"] = clip_ref
    workflow["25"]["inputs"]["text"] = negative_prompt
    workflow["25"]["inputs"]["clip"] = clip_ref
    workflow["26"]["inputs"]["seed"] = seed
    if steps is not None:
        workflow["26"]["inputs"]["steps"] = steps
    if cfg is not None:
        workflow["26"]["inputs"]["cfg"] = cfg
    if denoise is not None:
        workflow["26"]["inputs"]["denoise"] = denoise
    workflow["26"]["inputs"]["latent_image"] = ["28", 0]
    workflow["27"]["inputs"]["vae"] = vae_ref
    workflow["28"]["inputs"]["vae"] = vae_ref
    workflow["29"]["inputs"]["image"] = init_image_name
    pass1_steps = int(workflow["26"]["inputs"]["steps"])
    pass1_cfg = float(workflow["26"]["inputs"]["cfg"])
    pass1_denoise = float(workflow["26"]["inputs"]["denoise"])
    pass1_prefix = _save_prefix_for(workflow_label, "pass1")
    final_prefix = _save_prefix_for(workflow_label, "final")
    workflow["30"]["inputs"]["filename_prefix"] = pass1_prefix

    pass1_model_ref: list[Any] = model_ref
    pass1_reference_enabled = bool(
        reference_image_name
        and workflow_label
        in {
            WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL,
            WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
        }
    )
    pass1_ip_adapter_weight = 0.0
    pass1_ip_adapter_composition_boost = 0.0
    pass1_ip_adapter_end_at = 0.0
    if pass1_reference_enabled:
        pass1_ip_adapter_weight = round(min(0.38, precise_defaults.weight * 0.48), 2)
        pass1_ip_adapter_composition_boost = round(min(0.12, precise_defaults.composition_boost * 0.15), 2)
        pass1_ip_adapter_end_at = round(min(0.45, precise_defaults.end_at), 2)
        pass1_model_ref = _append_precise_ipadapter_model(
            workflow,
            model_ref=model_ref,
            reference_image_name=reference_image_name or "",
            precise_defaults=precise_defaults,
            weight=pass1_ip_adapter_weight,
            composition_boost=pass1_ip_adapter_composition_boost,
            end_at=pass1_ip_adapter_end_at,
            actor_mask_name=actor_mask_name,
        )

    workflow["26"]["inputs"]["model"] = pass1_model_ref
    positive_ref: list[Any] = ["24", 0]
    negative_ref: list[Any] = ["25", 0]

    if depth_image_name and depth_controlnet_name:
        depth_loader_id = _append_prompt_node(
            workflow,
            class_type="ControlNetLoader",
            inputs={"control_net_name": depth_controlnet_name},
        )
        depth_load_id = _append_prompt_node(
            workflow,
            class_type="LoadImage",
            inputs={"image": depth_image_name, "upload": "image"},
        )
        depth_apply_id = _append_prompt_node(
            workflow,
            class_type="ControlNetApplyAdvanced",
            inputs={
                "strength": depth_strength,
                "start_percent": depth_start_percent,
                "end_percent": depth_end_percent,
                "positive": positive_ref,
                "negative": negative_ref,
                "control_net": [depth_loader_id, 0],
                "image": [depth_load_id, 0],
            },
        )
        positive_ref = [depth_apply_id, 0]
        negative_ref = [depth_apply_id, 1]

    if pose_image_name and pose_controlnet_name:
        pose_loader_id = _append_prompt_node(
            workflow,
            class_type="ControlNetLoader",
            inputs={"control_net_name": pose_controlnet_name},
        )
        pose_load_id = _append_prompt_node(
            workflow,
            class_type="LoadImage",
            inputs={"image": pose_image_name, "upload": "image"},
        )
        pose_apply_id = _append_prompt_node(
            workflow,
            class_type="ControlNetApplyAdvanced",
            inputs={
                "strength": pose_strength,
                "start_percent": pose_start_percent,
                "end_percent": pose_end_percent,
                "positive": positive_ref,
                "negative": negative_ref,
                "control_net": [pose_loader_id, 0],
                "image": [pose_load_id, 0],
            },
        )
        positive_ref = [pose_apply_id, 0]
        negative_ref = [pose_apply_id, 1]

    workflow["26"]["inputs"]["positive"] = positive_ref
    workflow["26"]["inputs"]["negative"] = negative_ref

    pass2_prompt_text = refine_prompt or prompt
    pass2_steps = max(pass1_steps, 24)
    pass2_cfg = round(min(max(pass1_cfg, 4.5), 5.2), 2)
    pass2_denoise = round(min(0.4, max(0.25, pass1_denoise * 0.45)), 2)
    pass2_positive_id = _append_prompt_node(
        workflow,
        class_type="CLIPTextEncode",
        inputs={"text": pass2_prompt_text, "clip": clip_ref},
    )
    pass2_negative_id = _append_prompt_node(
        workflow,
        class_type="CLIPTextEncode",
        inputs={"text": negative_prompt, "clip": clip_ref},
    )
    pass2_encode_id = _append_prompt_node(
        workflow,
        class_type="VAEEncode",
        inputs={"pixels": ["27", 0], "vae": vae_ref},
    )

    # v4: keep pass-2 as a lightweight pure img2img refinement. The goal is to
    # test whether strong reference/style priors are what collapse the actor
    # into a silhouette, so we intentionally remove IP-Adapter/style-image nodes
    # from the refinement stage and keep only checkpoint + LoRA guidance.
    pass2_model_ref: list[Any] = model_ref

    pass2_sampler_id = _append_prompt_node(
        workflow,
        class_type="KSampler",
        inputs={
            "seed": seed + 101,
            "steps": pass2_steps,
            "cfg": pass2_cfg,
            "sampler_name": workflow["26"]["inputs"]["sampler_name"],
            "scheduler": workflow["26"]["inputs"]["scheduler"],
            "denoise": pass2_denoise,
            "model": pass2_model_ref,
            "positive": [pass2_positive_id, 0],
            "negative": [pass2_negative_id, 0],
            "latent_image": [pass2_encode_id, 0],
        },
    )
    pass2_decode_id = _append_prompt_node(
        workflow,
        class_type="VAEDecode",
        inputs={"samples": [pass2_sampler_id, 0], "vae": vae_ref},
    )
    _append_prompt_node(
        workflow,
        class_type="SaveImage",
        inputs={"images": [pass2_decode_id, 0], "filename_prefix": final_prefix},
    )

    metadata = {
        "workflow_name": workflow_label,
        "source_templates": [
            "official:image_to_image/workflow.png",
            str(OFFICIAL_POSE_2PASS_TEMPLATE),
            str(COMMUNITY_IPADAPTER_PRECISE_TEMPLATE),
            str(COMMUNITY_IPADAPTER_STYLE_TEMPLATE),
        ],
        "save_prefix": final_prefix,
        "pass1_save_prefix": pass1_prefix,
        "pass1_steps": pass1_steps,
        "pass1_cfg": pass1_cfg,
        "pass1_denoise": pass1_denoise,
        "pass2_steps": pass2_steps,
        "pass2_cfg": pass2_cfg,
        "pass2_denoise": pass2_denoise,
        "pass1_prompt": prompt,
        "pass2_prompt": pass2_prompt_text,
        "pose_enabled": bool(pose_image_name and pose_controlnet_name),
        "pose_strength": pose_strength if pose_image_name and pose_controlnet_name else 0.0,
        "pose_start_percent": pose_start_percent if pose_image_name and pose_controlnet_name else 0.0,
        "pose_end_percent": pose_end_percent if pose_image_name and pose_controlnet_name else 0.0,
        "depth_enabled": bool(depth_image_name and depth_controlnet_name),
        "depth_strength": depth_strength if depth_image_name and depth_controlnet_name else 0.0,
        "depth_start_percent": depth_start_percent if depth_image_name and depth_controlnet_name else 0.0,
        "depth_end_percent": depth_end_percent if depth_image_name and depth_controlnet_name else 0.0,
        "pass2_pose_enabled": False,
        "pass2_depth_enabled": False,
        "reference_enabled": bool(reference_image_name),
        "style_enabled": bool(style_image_name or style_lora_name),
        "style_reference_enabled": bool(style_image_name),
        "style_lora_enabled": bool(style_lora_name),
        "pass1_ipadapter_enabled": pass1_reference_enabled,
        "pass1_ip_adapter_preset": precise_defaults.preset if pass1_reference_enabled else None,
        "pass1_ip_adapter_weight": pass1_ip_adapter_weight,
        "pass1_ip_adapter_composition_boost": pass1_ip_adapter_composition_boost,
        "pass1_ip_adapter_start_at": precise_defaults.start_at if pass1_reference_enabled else 0.0,
        "pass1_ip_adapter_end_at": pass1_ip_adapter_end_at,
        "pass1_ip_adapter_embeds_scaling": precise_defaults.embeds_scaling if pass1_reference_enabled else "",
        "ipadapter_enabled": False,
        "ip_adapter_preset": None,
        "ip_adapter_weight": 0.0,
        "ip_adapter_composition_boost": 0.0,
        "ip_adapter_start_at": 0.0,
        "ip_adapter_end_at": 0.0,
        "ip_adapter_embeds_scaling": "",
        "style_ipadapter_enabled": False,
        "style_ip_adapter_preset": None,
        "style_ip_adapter_weight_style": 0.0,
        "style_ip_adapter_weight_composition": 0.0,
        "style_ip_adapter_start_at": 0.0,
        "style_ip_adapter_end_at": 0.0,
        "style_ip_adapter_embeds_scaling": "",
        "style_lora_name": style_lora_name,
        "style_lora_strength_model": style_lora_strength_model if style_lora_name else 0.0,
        "style_lora_strength_clip": style_lora_strength_clip if style_lora_name else 0.0,
        "v4_refine_reference_disabled": bool(reference_image_name),
        "v4_refine_style_reference_disabled": bool(style_image_name),
    }
    return workflow, metadata


def build_official_pose_depth_precise_workflow(
    *,
    prompt: str,
    negative_prompt: str,
    checkpoint: str,
    init_image_name: str,
    pose_image_name: str | None,
    depth_image_name: str,
    reference_image_name: str | None,
    style_image_name: str | None,
    actor_mask_name: str | None,
    pose_controlnet_name: str | None,
    depth_controlnet_name: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    style_lora_name: str | None,
    style_lora_strength_model: float,
    style_lora_strength_clip: float,
    seed: int,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
    precise_weight_override: float | None = None,
    precise_composition_boost_override: float | None = None,
    workflow_label: str = WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    workflow = copy.deepcopy(_load_prompt_template_from_png(OFFICIAL_POSE_2PASS_TEMPLATE))
    precise_defaults = _load_ipadapter_precise_defaults(COMMUNITY_IPADAPTER_PRECISE_TEMPLATE)

    pass1_model_ref, pass1_clip_ref, pass1_vae_ref = _apply_checkpoint_with_optional_lora(
        workflow,
        checkpoint_node_id="39",
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )
    pass2_model_ref, pass2_clip_ref, pass2_vae_ref = _apply_checkpoint_with_optional_lora(
        workflow,
        checkpoint_node_id="36",
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )

    # Keep the original official two-pass skeleton, but replace the txt2img latent
    # with the project init image so the workflow aligns to the existing scene packet.
    init_load_id = _append_prompt_node(
        workflow,
        class_type="LoadImage",
        inputs={"image": init_image_name, "upload": "image"},
    )
    init_encode_id = _append_prompt_node(
        workflow,
        class_type="VAEEncode",
        inputs={
            "pixels": [init_load_id, 0],
            "vae": pass1_vae_ref,
        },
    )

    workflow["6"]["inputs"]["text"] = prompt
    workflow["6"]["inputs"]["clip"] = pass1_clip_ref
    workflow["7"]["inputs"]["text"] = negative_prompt
    workflow["7"]["inputs"]["clip"] = pass1_clip_ref
    workflow["15"]["inputs"]["text"] = prompt
    workflow["15"]["inputs"]["clip"] = pass2_clip_ref
    workflow["35"]["inputs"]["text"] = negative_prompt
    workflow["35"]["inputs"]["clip"] = pass2_clip_ref

    workflow["3"]["inputs"]["seed"] = seed
    if steps is not None:
        workflow["3"]["inputs"]["steps"] = steps
    if cfg is not None:
        workflow["3"]["inputs"]["cfg"] = cfg
    if denoise is not None:
        workflow["3"]["inputs"]["denoise"] = denoise
    workflow["3"]["inputs"]["model"] = pass1_model_ref
    workflow["3"]["inputs"]["latent_image"] = [init_encode_id, 0]
    workflow["8"]["inputs"]["vae"] = pass1_vae_ref
    workflow["17"]["inputs"]["vae"] = pass2_vae_ref
    workflow["9"]["inputs"]["filename_prefix"] = _save_prefix_for(workflow_label, "pass1")
    workflow["18"]["inputs"]["filename_prefix"] = _save_prefix_for(workflow_label, "final")

    current_positive_ref: list[Any] = ["6", 0]
    if pose_image_name and pose_controlnet_name:
        workflow["11"]["inputs"]["control_net_name"] = pose_controlnet_name
        workflow["12"]["inputs"]["image"] = pose_image_name
        workflow["12"]["inputs"]["upload"] = "image"
        current_positive_ref = ["10", 0]

    # Depth stage is borrowed from the official depth_controlnet example and chained
    # after pose so the pass-1 structure still follows official controlnet patterns.
    depth_loader_id = _append_prompt_node(
        workflow,
        class_type="DiffControlNetLoader",
        inputs={
            "control_net_name": depth_controlnet_name,
            "model": pass1_model_ref,
        },
    )
    depth_image_load_id = _append_prompt_node(
        workflow,
        class_type="LoadImage",
        inputs={"image": depth_image_name, "upload": "image"},
    )
    depth_apply_id = _append_prompt_node(
        workflow,
        class_type="ControlNetApply",
        inputs={
            "strength": 1.0,
            "conditioning": current_positive_ref,
            "control_net": [depth_loader_id, 0],
            "image": [depth_image_load_id, 0],
        },
    )
    workflow["3"]["inputs"]["positive"] = [depth_apply_id, 0]

    final_model_ref: list[Any] = pass2_model_ref
    if reference_image_name:
        ip_loader_id = _append_prompt_node(
            workflow,
            class_type="IPAdapterUnifiedLoader",
            inputs={
                "model": pass2_model_ref,
                "preset": precise_defaults.preset,
            },
        )
        reference_load_id = _append_prompt_node(
            workflow,
            class_type="LoadImage",
            inputs={"image": reference_image_name, "upload": "image"},
        )
        precise_inputs: dict[str, Any] = {
            "model": [ip_loader_id, 0],
            "ipadapter": [ip_loader_id, 1],
            "image": [reference_load_id, 0],
            "weight": precise_weight_override if precise_weight_override is not None else precise_defaults.weight,
            "composition_boost": (
                precise_composition_boost_override
                if precise_composition_boost_override is not None
                else precise_defaults.composition_boost
            ),
            "combine_embeds": precise_defaults.combine_embeds,
            "start_at": precise_defaults.start_at,
            "end_at": precise_defaults.end_at,
            "embeds_scaling": precise_defaults.embeds_scaling,
        }
        if actor_mask_name:
            actor_mask_load_id = _append_prompt_node(
                workflow,
                class_type="LoadImageMask",
                inputs={
                    "image": actor_mask_name,
                    "channel": "red",
                },
            )
            precise_inputs["attn_mask"] = [actor_mask_load_id, 0]
        precise_node_id = _append_prompt_node(
            workflow,
            class_type="IPAdapterPreciseComposition",
            inputs=precise_inputs,
        )
        final_model_ref = [precise_node_id, 0]

    workflow["16"]["inputs"]["seed"] = seed + 101
    workflow["16"]["inputs"]["model"] = final_model_ref

    metadata = {
        "workflow_name": workflow_label,
        "source_templates": [
            str(OFFICIAL_POSE_2PASS_TEMPLATE),
            str(OFFICIAL_DEPTH_TEMPLATE),
            str(COMMUNITY_IPADAPTER_PRECISE_TEMPLATE),
        ],
        "save_prefix": _save_prefix_for(workflow_label, "final"),
        "pass1_steps": workflow["3"]["inputs"]["steps"],
        "pass1_cfg": workflow["3"]["inputs"]["cfg"],
        "pass1_denoise": workflow["3"]["inputs"]["denoise"],
        "pass2_steps": workflow["16"]["inputs"]["steps"],
        "pass2_cfg": workflow["16"]["inputs"]["cfg"],
        "pass2_denoise": workflow["16"]["inputs"]["denoise"],
        "pass1_prompt": prompt,
        "pass2_prompt": prompt,
        "ipadapter_enabled": bool(reference_image_name),
        "ip_adapter_preset": precise_defaults.preset if reference_image_name else None,
        "ip_adapter_weight": (
            precise_weight_override if precise_weight_override is not None else precise_defaults.weight
        )
        if reference_image_name
        else 0.0,
        "ip_adapter_composition_boost": (
            precise_composition_boost_override
            if precise_composition_boost_override is not None
            else precise_defaults.composition_boost
        )
        if reference_image_name
        else 0.0,
        "ip_adapter_start_at": precise_defaults.start_at if reference_image_name else 0.0,
        "ip_adapter_end_at": precise_defaults.end_at if reference_image_name else 0.0,
        "ip_adapter_embeds_scaling": precise_defaults.embeds_scaling if reference_image_name else "",
    }
    return workflow, metadata


def build_official_pose_depth_regional_workflow(
    *,
    prompt: str,
    negative_prompt: str,
    checkpoint: str,
    init_image_name: str,
    pose_image_name: str | None,
    depth_image_name: str,
    reference_image_name: str | None,
    style_image_name: str | None,
    actor_mask_name: str | None,
    pose_controlnet_name: str | None,
    depth_controlnet_name: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    style_lora_name: str | None,
    style_lora_strength_model: float,
    style_lora_strength_clip: float,
    seed: int,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    workflow = copy.deepcopy(_load_prompt_template_from_png(OFFICIAL_POSE_2PASS_TEMPLATE))
    regional_defaults = _load_ipadapter_regional_defaults(COMMUNITY_IPADAPTER_REGIONAL_TEMPLATE)

    pass1_model_ref, pass1_clip_ref, pass1_vae_ref = _apply_checkpoint_with_optional_lora(
        workflow,
        checkpoint_node_id="39",
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )
    pass2_model_ref, pass2_clip_ref, pass2_vae_ref = _apply_checkpoint_with_optional_lora(
        workflow,
        checkpoint_node_id="36",
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )

    init_load_id = _append_prompt_node(
        workflow,
        class_type="LoadImage",
        inputs={"image": init_image_name, "upload": "image"},
    )
    init_encode_id = _append_prompt_node(
        workflow,
        class_type="VAEEncode",
        inputs={"pixels": [init_load_id, 0], "vae": pass1_vae_ref},
    )

    workflow["6"]["inputs"]["text"] = prompt
    workflow["6"]["inputs"]["clip"] = pass1_clip_ref
    workflow["7"]["inputs"]["text"] = negative_prompt
    workflow["7"]["inputs"]["clip"] = pass1_clip_ref
    workflow["15"]["inputs"]["text"] = prompt
    workflow["15"]["inputs"]["clip"] = pass2_clip_ref
    workflow["35"]["inputs"]["text"] = negative_prompt
    workflow["35"]["inputs"]["clip"] = pass2_clip_ref

    workflow["3"]["inputs"]["seed"] = seed
    if steps is not None:
        workflow["3"]["inputs"]["steps"] = steps
    if cfg is not None:
        workflow["3"]["inputs"]["cfg"] = cfg
    if denoise is not None:
        workflow["3"]["inputs"]["denoise"] = denoise
    workflow["3"]["inputs"]["model"] = pass1_model_ref
    workflow["3"]["inputs"]["latent_image"] = [init_encode_id, 0]
    workflow["8"]["inputs"]["vae"] = pass1_vae_ref
    workflow["17"]["inputs"]["vae"] = pass2_vae_ref
    workflow["9"]["inputs"]["filename_prefix"] = _save_prefix_for(WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL, "pass1")
    workflow["18"]["inputs"]["filename_prefix"] = _save_prefix_for(WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL, "final")

    current_positive_ref: list[Any] = ["6", 0]
    if pose_image_name and pose_controlnet_name:
        workflow["11"]["inputs"]["control_net_name"] = pose_controlnet_name
        workflow["12"]["inputs"]["image"] = pose_image_name
        workflow["12"]["inputs"]["upload"] = "image"
        current_positive_ref = ["10", 0]

    depth_loader_id = _append_prompt_node(
        workflow,
        class_type="DiffControlNetLoader",
        inputs={
            "control_net_name": depth_controlnet_name,
            "model": pass1_model_ref,
        },
    )
    depth_image_load_id = _append_prompt_node(
        workflow,
        class_type="LoadImage",
        inputs={"image": depth_image_name, "upload": "image"},
    )
    depth_apply_id = _append_prompt_node(
        workflow,
        class_type="ControlNetApply",
        inputs={
            "strength": 1.0,
            "conditioning": current_positive_ref,
            "control_net": [depth_loader_id, 0],
            "image": [depth_image_load_id, 0],
        },
    )
    workflow["3"]["inputs"]["positive"] = [depth_apply_id, 0]

    final_model_ref: list[Any] = pass2_model_ref
    final_positive_ref: list[Any] = ["15", 0]
    final_negative_ref: list[Any] = ["35", 0]
    if reference_image_name and actor_mask_name:
        ip_loader_id = _append_prompt_node(
            workflow,
            class_type="IPAdapterUnifiedLoader",
            inputs={
                "model": pass2_model_ref,
                "preset": regional_defaults.preset,
            },
        )
        reference_load_id = _append_prompt_node(
            workflow,
            class_type="LoadImage",
            inputs={"image": reference_image_name, "upload": "image"},
        )
        actor_mask_load_id = _append_prompt_node(
            workflow,
            class_type="LoadImageMask",
            inputs={"image": actor_mask_name, "channel": "red"},
        )
        regional_id = _append_prompt_node(
            workflow,
            class_type="IPAdapterRegionalConditioning",
            inputs={
                "image": [reference_load_id, 0],
                "image_weight": regional_defaults.image_weight,
                "prompt_weight": regional_defaults.prompt_weight,
                "weight_type": regional_defaults.weight_type,
                "start_at": regional_defaults.start_at,
                "end_at": regional_defaults.end_at,
                "mask": [actor_mask_load_id, 0],
                "positive": ["15", 0],
                "negative": ["35", 0],
            },
        )
        from_params_id = _append_prompt_node(
            workflow,
            class_type="IPAdapterFromParams",
            inputs={
                "model": [ip_loader_id, 0],
                "ipadapter": [ip_loader_id, 1],
                "ipadapter_params": [regional_id, 0],
                "combine_embeds": "concat",
                "embeds_scaling": "V only",
            },
        )
        final_model_ref = [from_params_id, 0]
        final_positive_ref = [regional_id, 1]
        final_negative_ref = [regional_id, 2]

    workflow["16"]["inputs"]["seed"] = seed + 101
    workflow["16"]["inputs"]["model"] = final_model_ref
    workflow["16"]["inputs"]["positive"] = final_positive_ref
    workflow["16"]["inputs"]["negative"] = final_negative_ref

    metadata = {
        "workflow_name": WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL,
        "source_templates": [
            str(OFFICIAL_POSE_2PASS_TEMPLATE),
            str(OFFICIAL_DEPTH_TEMPLATE),
            str(COMMUNITY_IPADAPTER_REGIONAL_TEMPLATE),
        ],
        "save_prefix": _save_prefix_for(WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL, "final"),
        "pass1_steps": workflow["3"]["inputs"]["steps"],
        "pass1_cfg": workflow["3"]["inputs"]["cfg"],
        "pass1_denoise": workflow["3"]["inputs"]["denoise"],
        "pass2_steps": workflow["16"]["inputs"]["steps"],
        "pass2_cfg": workflow["16"]["inputs"]["cfg"],
        "pass2_denoise": workflow["16"]["inputs"]["denoise"],
        "ipadapter_enabled": bool(reference_image_name and actor_mask_name),
    }
    return workflow, metadata


def build_official_pose_depth_advanced_workflow(
    *,
    prompt: str,
    negative_prompt: str,
    checkpoint: str,
    init_image_name: str,
    pose_image_name: str | None,
    depth_image_name: str,
    reference_image_name: str | None,
    style_image_name: str | None,
    actor_mask_name: str | None,
    pose_controlnet_name: str | None,
    depth_controlnet_name: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    style_lora_name: str | None,
    style_lora_strength_model: float,
    style_lora_strength_clip: float,
    seed: int,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    workflow = copy.deepcopy(_load_prompt_template_from_png(OFFICIAL_POSE_2PASS_TEMPLATE))
    advanced_defaults = _load_ipadapter_advanced_defaults(COMMUNITY_IPADAPTER_ADVANCED_TEMPLATE)

    pass1_model_ref, pass1_clip_ref, pass1_vae_ref = _apply_checkpoint_with_optional_lora(
        workflow,
        checkpoint_node_id="39",
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )
    pass2_model_ref, pass2_clip_ref, pass2_vae_ref = _apply_checkpoint_with_optional_lora(
        workflow,
        checkpoint_node_id="36",
        checkpoint=checkpoint,
        lora_name=lora_name,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
    )

    init_load_id = _append_prompt_node(
        workflow,
        class_type="LoadImage",
        inputs={"image": init_image_name, "upload": "image"},
    )
    init_encode_id = _append_prompt_node(
        workflow,
        class_type="VAEEncode",
        inputs={"pixels": [init_load_id, 0], "vae": pass1_vae_ref},
    )

    workflow["6"]["inputs"]["text"] = prompt
    workflow["6"]["inputs"]["clip"] = pass1_clip_ref
    workflow["7"]["inputs"]["text"] = negative_prompt
    workflow["7"]["inputs"]["clip"] = pass1_clip_ref
    workflow["15"]["inputs"]["text"] = prompt
    workflow["15"]["inputs"]["clip"] = pass2_clip_ref
    workflow["35"]["inputs"]["text"] = negative_prompt
    workflow["35"]["inputs"]["clip"] = pass2_clip_ref

    workflow["3"]["inputs"]["seed"] = seed
    if steps is not None:
        workflow["3"]["inputs"]["steps"] = steps
    if cfg is not None:
        workflow["3"]["inputs"]["cfg"] = cfg
    if denoise is not None:
        workflow["3"]["inputs"]["denoise"] = denoise
    workflow["3"]["inputs"]["model"] = pass1_model_ref
    workflow["3"]["inputs"]["latent_image"] = [init_encode_id, 0]
    workflow["8"]["inputs"]["vae"] = pass1_vae_ref
    workflow["17"]["inputs"]["vae"] = pass2_vae_ref
    workflow["9"]["inputs"]["filename_prefix"] = _save_prefix_for(WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED, "pass1")
    workflow["18"]["inputs"]["filename_prefix"] = _save_prefix_for(WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED, "final")

    current_positive_ref: list[Any] = ["6", 0]
    if pose_image_name and pose_controlnet_name:
        workflow["11"]["inputs"]["control_net_name"] = pose_controlnet_name
        workflow["12"]["inputs"]["image"] = pose_image_name
        workflow["12"]["inputs"]["upload"] = "image"
        current_positive_ref = ["10", 0]

    depth_loader_id = _append_prompt_node(
        workflow,
        class_type="DiffControlNetLoader",
        inputs={"control_net_name": depth_controlnet_name, "model": pass1_model_ref},
    )
    depth_image_load_id = _append_prompt_node(
        workflow,
        class_type="LoadImage",
        inputs={"image": depth_image_name, "upload": "image"},
    )
    depth_apply_id = _append_prompt_node(
        workflow,
        class_type="ControlNetApply",
        inputs={
            "strength": 1.0,
            "conditioning": current_positive_ref,
            "control_net": [depth_loader_id, 0],
            "image": [depth_image_load_id, 0],
        },
    )
    workflow["3"]["inputs"]["positive"] = [depth_apply_id, 0]

    final_model_ref: list[Any] = pass2_model_ref
    if reference_image_name:
        ip_model_loader_id = _append_prompt_node(
            workflow,
            class_type="IPAdapterModelLoader",
            inputs={"ipadapter_file": "ip-adapter-plus_sdxl_vit-h.safetensors"},
        )
        clip_vision_loader_id = _append_prompt_node(
            workflow,
            class_type="CLIPVisionLoader",
            inputs={"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"},
        )
        reference_load_id = _append_prompt_node(
            workflow,
            class_type="LoadImage",
            inputs={"image": reference_image_name, "upload": "image"},
        )
        prep_id = _append_prompt_node(
            workflow,
            class_type="PrepImageForClipVision",
            inputs={
                "image": [reference_load_id, 0],
                "interpolation": advanced_defaults.interpolation,
                "crop_position": advanced_defaults.crop_position,
                "sharpening": advanced_defaults.sharpening,
            },
        )
        advanced_inputs: dict[str, Any] = {
            "model": pass2_model_ref,
            "ipadapter": [ip_model_loader_id, 0],
            "image": [prep_id, 0],
            "weight": advanced_defaults.weight,
            "weight_type": advanced_defaults.weight_type,
            "combine_embeds": advanced_defaults.combine_embeds,
            "start_at": advanced_defaults.start_at,
            "end_at": advanced_defaults.end_at,
            "embeds_scaling": advanced_defaults.embeds_scaling,
            "clip_vision": [clip_vision_loader_id, 0],
        }
        if actor_mask_name:
            actor_mask_load_id = _append_prompt_node(
                workflow,
                class_type="LoadImageMask",
                inputs={"image": actor_mask_name, "channel": "red"},
            )
            advanced_inputs["attn_mask"] = [actor_mask_load_id, 0]
        advanced_id = _append_prompt_node(
            workflow,
            class_type="IPAdapterAdvanced",
            inputs=advanced_inputs,
        )
        final_model_ref = [advanced_id, 0]

    workflow["16"]["inputs"]["seed"] = seed + 101
    workflow["16"]["inputs"]["model"] = final_model_ref

    metadata = {
        "workflow_name": WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED,
        "source_templates": [
            str(OFFICIAL_POSE_2PASS_TEMPLATE),
            str(OFFICIAL_DEPTH_TEMPLATE),
            str(COMMUNITY_IPADAPTER_ADVANCED_TEMPLATE),
        ],
        "save_prefix": _save_prefix_for(WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED, "final"),
        "pass1_steps": workflow["3"]["inputs"]["steps"],
        "pass1_cfg": workflow["3"]["inputs"]["cfg"],
        "pass1_denoise": workflow["3"]["inputs"]["denoise"],
        "pass2_steps": workflow["16"]["inputs"]["steps"],
        "pass2_cfg": workflow["16"]["inputs"]["cfg"],
        "pass2_denoise": workflow["16"]["inputs"]["denoise"],
        "ipadapter_enabled": bool(reference_image_name),
    }
    return workflow, metadata
