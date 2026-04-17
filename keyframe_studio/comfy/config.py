from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "runtime" / "comfyui.yaml"
LEGACY_CONFIG_PATH = ROOT_DIR / "configs" / "comfyui.yaml"
CHECKPOINT_EXTENSIONS = {".ckpt", ".pt", ".pth", ".safetensors", ".bin"}


@dataclass(slots=True)
class ResolvedComfyUIConfig:
    config_path: str
    base_url: str
    root_dir: str
    conda_env: str | None
    checkpoint_default: str | None
    lora_default: str | None
    lora_trigger_words_default: str
    lora_strength_model_default: float
    lora_strength_clip_default: float
    style_lora_enabled_default: bool
    style_lora_default: str | None
    style_lora_trigger_words_default: str
    style_lora_strength_model_default: float
    style_lora_strength_clip_default: float
    ip_adapter_enabled_default: bool
    ip_adapter_preset_default: str
    ip_adapter_weight_default: float
    ip_adapter_weight_type_default: str
    ip_adapter_start_at_default: float
    ip_adapter_end_at_default: float
    ip_adapter_embeds_scaling_default: str
    negative_prompt_default: str
    steps_default: int
    cfg_default: float
    denoise_default: float
    sampler_name: str
    scheduler: str
    base_prompt_default: str
    background_prompt_default: str
    ground_prompt_default: str
    depth_controlnet_default: str | None
    depth_strength_default: float
    depth_start_percent_default: float
    depth_end_percent_default: float
    pose_controlnet_default: str | None
    pose_strength_default: float
    pose_start_percent_default: float
    pose_end_percent_default: float

    def public_dict(self) -> dict[str, Any]:
        return {
            "config_path": self.config_path,
            "base_url": self.base_url,
            "root_dir": self.root_dir,
            "conda_env": self.conda_env,
            "checkpoint_default": self.checkpoint_default,
            "lora_default": self.lora_default,
            "lora_trigger_words_default": self.lora_trigger_words_default,
            "lora_strength_model_default": self.lora_strength_model_default,
            "lora_strength_clip_default": self.lora_strength_clip_default,
            "style_lora_enabled_default": self.style_lora_enabled_default,
            "style_lora_default": self.style_lora_default,
            "style_lora_trigger_words_default": self.style_lora_trigger_words_default,
            "style_lora_strength_model_default": self.style_lora_strength_model_default,
            "style_lora_strength_clip_default": self.style_lora_strength_clip_default,
            "ip_adapter_enabled_default": self.ip_adapter_enabled_default,
            "ip_adapter_preset_default": self.ip_adapter_preset_default,
            "ip_adapter_weight_default": self.ip_adapter_weight_default,
            "ip_adapter_weight_type_default": self.ip_adapter_weight_type_default,
            "ip_adapter_start_at_default": self.ip_adapter_start_at_default,
            "ip_adapter_end_at_default": self.ip_adapter_end_at_default,
            "ip_adapter_embeds_scaling_default": self.ip_adapter_embeds_scaling_default,
            "negative_prompt_default": self.negative_prompt_default,
            "steps_default": self.steps_default,
            "cfg_default": self.cfg_default,
            "denoise_default": self.denoise_default,
            "sampler_name": self.sampler_name,
            "scheduler": self.scheduler,
            "base_prompt_default": self.base_prompt_default,
            "background_prompt_default": self.background_prompt_default,
            "ground_prompt_default": self.ground_prompt_default,
            "depth_controlnet_default": self.depth_controlnet_default,
            "depth_strength_default": self.depth_strength_default,
            "depth_start_percent_default": self.depth_start_percent_default,
            "depth_end_percent_default": self.depth_end_percent_default,
            "pose_controlnet_default": self.pose_controlnet_default,
            "pose_strength_default": self.pose_strength_default,
            "pose_start_percent_default": self.pose_start_percent_default,
            "pose_end_percent_default": self.pose_end_percent_default,
        }


def resolve_comfyui_config(config_path: str | Path | None = None) -> ResolvedComfyUIConfig:
    configured_path = config_path or os.environ.get("KEYFRAME_STUDIO_COMFY_CONFIG")
    path = Path(configured_path or DEFAULT_CONFIG_PATH).expanduser().resolve()
    if not path.exists() and not configured_path and LEGACY_CONFIG_PATH.exists():
        path = LEGACY_CONFIG_PATH.resolve()
    if not path.exists():
        raise FileNotFoundError(f"ComfyUI config not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = payload.get("comfyui")
    if not isinstance(section, dict):
        raise ValueError(f"ComfyUI config missing `comfyui` section: {path}")

    root_dir = str(Path(section.get("root_dir", "")).expanduser())
    return ResolvedComfyUIConfig(
        config_path=str(path),
        base_url=str(section.get("base_url", "http://127.0.0.1:8188")).rstrip("/"),
        root_dir=root_dir,
        conda_env=section.get("conda_env"),
        checkpoint_default=section.get("checkpoint_default"),
        lora_default=section.get("lora_default"),
        lora_trigger_words_default=str(section.get("lora_trigger_words_default", "")),
        lora_strength_model_default=float(section.get("lora_strength_model_default", 1.0)),
        lora_strength_clip_default=float(section.get("lora_strength_clip_default", 1.0)),
        style_lora_enabled_default=bool(section.get("style_lora_enabled_default", False)),
        style_lora_default=section.get("style_lora_default"),
        style_lora_trigger_words_default=str(section.get("style_lora_trigger_words_default", "")),
        style_lora_strength_model_default=float(section.get("style_lora_strength_model_default", 1.0)),
        style_lora_strength_clip_default=float(section.get("style_lora_strength_clip_default", 1.0)),
        ip_adapter_enabled_default=bool(section.get("ip_adapter_enabled_default", False)),
        ip_adapter_preset_default=str(section.get("ip_adapter_preset_default", "PLUS (high strength)")),
        ip_adapter_weight_default=float(section.get("ip_adapter_weight_default", 0.75)),
        ip_adapter_weight_type_default=str(section.get("ip_adapter_weight_type_default", "ease out")),
        ip_adapter_start_at_default=float(section.get("ip_adapter_start_at_default", 0.0)),
        ip_adapter_end_at_default=float(section.get("ip_adapter_end_at_default", 0.7)),
        ip_adapter_embeds_scaling_default=str(
            section.get("ip_adapter_embeds_scaling_default", "K+mean(V) w/ C penalty")
        ),
        negative_prompt_default=str(section.get("negative_prompt_default", "")),
        steps_default=int(section.get("steps_default", 20)),
        cfg_default=float(section.get("cfg_default", 6.5)),
        denoise_default=float(section.get("denoise_default", 0.55)),
        sampler_name=str(section.get("sampler_name", "euler")),
        scheduler=str(section.get("scheduler", "normal")),
        base_prompt_default=str(section.get("base_prompt_default", "realistic full-body person, outdoor daylight")),
        background_prompt_default=str(
            section.get("background_prompt_default", "clear blue sky, distant outdoor horizon, daylight")
        ),
        ground_prompt_default=str(section.get("ground_prompt_default", "green grass field, natural lawn")),
        depth_controlnet_default=section.get("depth_controlnet_default"),
        depth_strength_default=float(section.get("depth_strength_default", 0.7)),
        depth_start_percent_default=float(section.get("depth_start_percent_default", 0.0)),
        depth_end_percent_default=float(section.get("depth_end_percent_default", 1.0)),
        pose_controlnet_default=section.get("pose_controlnet_default"),
        pose_strength_default=float(section.get("pose_strength_default", 0.9)),
        pose_start_percent_default=float(section.get("pose_start_percent_default", 0.0)),
        pose_end_percent_default=float(section.get("pose_end_percent_default", 1.0)),
    )


def _list_available_model_files(root_dir: str | Path, category: str) -> list[str]:
    model_dir = Path(root_dir).expanduser() / "models" / category
    if not model_dir.exists():
        return []
    return sorted(
        path.name
        for path in model_dir.iterdir()
        if path.is_file() and path.suffix.lower() in CHECKPOINT_EXTENSIONS and not path.name.startswith("put_")
    )


def list_available_checkpoints(root_dir: str | Path) -> list[str]:
    return _list_available_model_files(root_dir, "checkpoints")


def list_available_loras(root_dir: str | Path) -> list[str]:
    return _list_available_model_files(root_dir, "loras")
