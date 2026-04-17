from __future__ import annotations

import argparse
import base64
import json
import time
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from keyframe_studio.comfy.client import (
    _extract_output_image_refs,
    _fetch_output_image,
    _queue_prompt,
    _select_output_image_ref_by_prefix,
    _wait_for_history,
    ping_comfyui,
    render_img2img_preview,
    resolve_comfyui_config,
    upload_reference_image,
)
from keyframe_studio.pose.templates import make_pose_spec
from keyframe_studio.render.proxy import ProxyRenderer
from keyframe_studio.workspace import create_sample_project

POSE_PRESETS = [
    "standing",
    "lean_forward",
    "seated",
    "reach_forward",
    "reach_up",
    "wave",
    "crouch",
]


@dataclass
class CaseMetric:
    case_id: str
    pose_preset: str
    seed: int
    baseline_time_sec: float | None
    official_fair_time_sec: float | None
    baseline_error: str | None
    official_fair_error: str | None


def _img_to_data_url(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _path_to_data_url(path: Path) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def _b64_to_image(b64_payload: str) -> Image.Image:
    raw = base64.b64decode(b64_payload)
    return Image.open(BytesIO(raw)).convert("RGB")


def _camera_variant(index: int) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    variants = [
        ((0.0, 1.65, 5.4), (0.0, 1.28, 0.0), 36.0),
        ((0.9, 1.7, 5.2), (0.0, 1.3, 0.0), 36.0),
        ((-1.1, 1.6, 5.3), (0.0, 1.25, 0.0), 34.0),
        ((0.0, 2.1, 4.8), (0.0, 1.2, 0.0), 38.0),
    ]
    return variants[index % len(variants)]


def _run_prompt_workflow(base_url: str, workflow: dict[str, Any], save_prefix: str) -> Image.Image:
    wf = json.loads(json.dumps(workflow))
    for node in wf.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") == "SaveImage":
            inputs = node.get("inputs")
            if isinstance(inputs, dict):
                inputs["filename_prefix"] = save_prefix
    prompt_id = _queue_prompt(base_url, wf)
    history = _wait_for_history(base_url, prompt_id, timeout=300.0)
    refs = _extract_output_image_refs(history)
    target = _select_output_image_ref_by_prefix(refs, save_prefix)
    image_bytes = _fetch_output_image(base_url, target)
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def _build_official_pose2pass_fair_workflow(
    *,
    ckpt_name: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    pose_controlnet_name: str,
    depth_controlnet_name: str,
    init_image_name: str,
    reference_image_name: str,
    actor_mask_image_name: str,
    pose_image_name: str,
    depth_image_name: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    seed: int,
) -> dict[str, Any]:
    # Official pose_controlnet_2_pass inspired graph, but constrained with init/pose/depth
    # to ensure fair packet alignment for this project benchmark.
    pass1_model_source = ["2", 0] if lora_name else ["1", 0]
    pass1_clip_source = ["2", 1] if lora_name else ["1", 1]
    pass2_model_source = ["16", 0] if lora_name else ["15", 0]
    pass2_clip_source = ["16", 1] if lora_name else ["15", 1]

    wf: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "2": {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["1", 1],
                "lora_name": lora_name,
                "strength_model": lora_strength_model,
                "strength_clip": lora_strength_clip,
            },
        },
        "3": {"class_type": "LoadImage", "inputs": {"image": init_image_name, "upload": "image"}},
        "4": {"class_type": "VAEEncode", "inputs": {"pixels": ["3", 0], "vae": ["1", 2]}},
        "5": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": pose_controlnet_name}},
        "6": {"class_type": "LoadImage", "inputs": {"image": pose_image_name, "upload": "image"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": pass1_clip_source}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": pass1_clip_source}},
        "9": {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": ["7", 0],
                "negative": ["8", 0],
                "control_net": ["5", 0],
                "image": ["6", 0],
                "strength": 1.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
            },
        },
        "10": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": depth_controlnet_name}},
        "11": {"class_type": "LoadImage", "inputs": {"image": depth_image_name, "upload": "image"}},
        "12": {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": ["9", 0],
                "negative": ["9", 1],
                "control_net": ["10", 0],
                "image": ["11", 0],
                "strength": 0.6,
                "start_percent": 0.0,
                "end_percent": 0.8,
            },
        },
        "13": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": 20,
                "cfg": 7.0,
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "denoise": 0.75,
                "model": pass1_model_source,
                "positive": ["12", 0],
                "negative": ["12", 1],
                "latent_image": ["4", 0],
            },
        },
        "14": {
            "class_type": "LatentUpscale",
            "inputs": {
                "upscale_method": "nearest-exact",
                "width": width,
                "height": height,
                "crop": "disabled",
                "samples": ["13", 0],
            },
        },
        "15": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "16": {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["15", 0],
                "clip": ["15", 1],
                "lora_name": lora_name,
                "strength_model": lora_strength_model,
                "strength_clip": lora_strength_clip,
            },
        },
        "17": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": pass2_clip_source}},
        "18": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": pass2_clip_source}},
        "22": {"class_type": "LoadImage", "inputs": {"image": reference_image_name, "upload": "image"}},
        "23": {
            "class_type": "PrepImageForClipVision",
            "inputs": {
                "image": ["22", 0],
                "interpolation": "LANCZOS",
                "crop_position": "pad",
                "sharpening": 0.0,
            },
        },
        "24": {
            "class_type": "LoadImageMask",
            "inputs": {
                "image": actor_mask_image_name,
                "channel": "red",
            },
        },
        "25": {
            "class_type": "IPAdapterUnifiedLoader",
            "inputs": {
                "model": pass2_model_source,
                "preset": "PLUS (high strength)",
            },
        },
        "26": {
            "class_type": "IPAdapterAdvanced",
            "inputs": {
                "model": ["25", 0],
                "ipadapter": ["25", 1],
                "image": ["23", 0],
                "weight": 0.5,
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 0.55,
                "embeds_scaling": "V only",
                "attn_mask": ["24", 0],
            },
        },
        "19": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed + 101,
                "steps": 10,
                "cfg": 6.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 0.35,
                "model": ["26", 0],
                "positive": ["17", 0],
                "negative": ["18", 0],
                "latent_image": ["14", 0],
            },
        },
        "20": {"class_type": "VAEDecode", "inputs": {"samples": ["19", 0], "vae": ["15", 2]}},
        "21": {"class_type": "SaveImage", "inputs": {"filename_prefix": "official_pose2pass_fair", "images": ["20", 0]}},
    }

    if not lora_name:
        for node_id in ("2", "16"):
            wf.pop(node_id)

    return wf


def _render_baseline_holistic(
    *,
    prompt: str,
    preview_data_url: str,
    pose_data_url: str,
    depth_data_url: str,
    actor_mask_data_url: str,
    ground_mask_data_url: str,
    background_mask_data_url: str,
    seed: int,
) -> tuple[Image.Image | None, float | None, str | None]:
    start = time.perf_counter()
    try:
        result = render_img2img_preview(
            prompt=prompt,
            reference_image_base64=preview_data_url,
            init_image_base64=preview_data_url,
            pose_image_base64=pose_data_url,
            actor_mask_base64=actor_mask_data_url,
            ground_mask_base64=ground_mask_data_url,
            background_mask_base64=background_mask_data_url,
            depth_image_base64=depth_data_url,
            render_mode="holistic",
            seed=seed,
            save_debug_intermediates=False,
        )
        elapsed = time.perf_counter() - start
        return _b64_to_image(result["image_png_base64"]), elapsed, None
    except Exception as error:  # noqa: BLE001
        elapsed = time.perf_counter() - start
        return None, elapsed, str(error)


def _render_official_fair(
    *,
    base_url: str,
    ckpt_name: str,
    lora_name: str | None,
    lora_strength_model: float,
    lora_strength_clip: float,
    pose_controlnet_name: str,
    depth_controlnet_name: str,
    init_image_name: str,
    reference_image_name: str,
    actor_mask_image_name: str,
    pose_image_name: str,
    depth_image_name: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    seed: int,
    save_prefix: str,
) -> tuple[Image.Image | None, float | None, str | None]:
    start = time.perf_counter()
    try:
        workflow = _build_official_pose2pass_fair_workflow(
            ckpt_name=ckpt_name,
            lora_name=lora_name,
            lora_strength_model=lora_strength_model,
            lora_strength_clip=lora_strength_clip,
            pose_controlnet_name=pose_controlnet_name,
            depth_controlnet_name=depth_controlnet_name,
            init_image_name=init_image_name,
            reference_image_name=reference_image_name,
            actor_mask_image_name=actor_mask_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            seed=seed,
        )
        image = _run_prompt_workflow(base_url, workflow, save_prefix)
        elapsed = time.perf_counter() - start
        return image, elapsed, None
    except Exception as error:  # noqa: BLE001
        elapsed = time.perf_counter() - start
        return None, elapsed, str(error)


def run(output_dir: Path, prompt: str, base_seed: int) -> dict[str, object]:
    config = resolve_comfyui_config()
    if not ping_comfyui(config.base_url):
        raise RuntimeError("ComfyUI is not reachable. Please start ComfyUI first.")

    if not config.checkpoint_default:
        raise RuntimeError("checkpoint_default is not configured in configs/runtime/comfyui.yaml")
    if not config.pose_controlnet_default:
        raise RuntimeError("pose_controlnet_default is not configured in configs/runtime/comfyui.yaml")
    if not config.depth_controlnet_default:
        raise RuntimeError("depth_controlnet_default is not configured in configs/runtime/comfyui.yaml")

    output_dir.mkdir(parents=True, exist_ok=True)
    renderer = ProxyRenderer(width=1024, height=768)
    metrics: list[CaseMetric] = []

    reference_path = Path("data/reference/909071.png")
    if reference_path.exists():
        reference_data_url = _path_to_data_url(reference_path)
    else:
        reference_data_url = ""

    for idx, preset in enumerate(POSE_PRESETS):
        bundle = create_sample_project()
        bundle.keyframe.actor.pose_id = preset
        bundle.keyframe.actor.humanoid_pose = make_pose_spec(preset, source="preset")
        cam_pos, cam_look, focal = _camera_variant(idx)
        bundle.keyframe.camera.position_3d = cam_pos
        bundle.keyframe.camera.look_at_3d = cam_look
        bundle.keyframe.camera.focal_length = focal

        artifacts = renderer.render(bundle.keyframe)
        case_id = f"case_{idx + 1:02d}_{preset}"
        case_dir = output_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        artifacts.preview.save(case_dir / "proxy_preview.png")
        artifacts.pose.save(case_dir / "pose.png")
        artifacts.depth.save(case_dir / "depth.png")
        artifacts.actor_mask.save(case_dir / "actor_mask.png")
        artifacts.ground_mask.save(case_dir / "ground_mask.png")
        artifacts.background_mask.save(case_dir / "background_mask.png")

        preview_data_url = _img_to_data_url(artifacts.preview)
        pose_data_url = _img_to_data_url(artifacts.pose)
        depth_data_url = _img_to_data_url(artifacts.depth)
        actor_mask_data_url = _img_to_data_url(artifacts.actor_mask)
        ground_mask_data_url = _img_to_data_url(artifacts.ground_mask)
        background_mask_data_url = _img_to_data_url(artifacts.background_mask)

        init_image_name = upload_reference_image(config.base_url, preview_data_url)
        if reference_data_url:
            reference_image_name = upload_reference_image(config.base_url, reference_data_url)
        else:
            reference_image_name = init_image_name
        actor_mask_image_name = upload_reference_image(config.base_url, actor_mask_data_url)
        pose_image_name = upload_reference_image(config.base_url, pose_data_url)
        depth_image_name = upload_reference_image(config.base_url, depth_data_url)

        seed = base_seed + idx

        baseline_img, baseline_t, baseline_err = _render_baseline_holistic(
            prompt=prompt,
            preview_data_url=preview_data_url,
            pose_data_url=pose_data_url,
            depth_data_url=depth_data_url,
            actor_mask_data_url=actor_mask_data_url,
            ground_mask_data_url=ground_mask_data_url,
            background_mask_data_url=background_mask_data_url,
            seed=seed,
        )

        official_img, official_t, official_err = _render_official_fair(
            base_url=config.base_url,
            ckpt_name=config.checkpoint_default,
            lora_name=config.lora_default,
            lora_strength_model=config.lora_strength_model_default,
            lora_strength_clip=config.lora_strength_clip_default,
            pose_controlnet_name=config.pose_controlnet_default,
            depth_controlnet_name=config.depth_controlnet_default,
            init_image_name=init_image_name,
            reference_image_name=reference_image_name,
            actor_mask_image_name=actor_mask_image_name,
            pose_image_name=pose_image_name,
            depth_image_name=depth_image_name,
            prompt=prompt,
            negative_prompt=config.negative_prompt_default,
            width=artifacts.preview.width,
            height=artifacts.preview.height,
            seed=seed,
            save_prefix=f"official_fair_{case_id}",
        )

        if baseline_img is not None:
            baseline_img.save(case_dir / "baseline_holistic.png")
        if official_img is not None:
            official_img.save(case_dir / "official_pose2pass_fair_id.png")

        metrics.append(
            CaseMetric(
                case_id=case_id,
                pose_preset=preset,
                seed=seed,
                baseline_time_sec=baseline_t,
                official_fair_time_sec=official_t,
                baseline_error=baseline_err,
                official_fair_error=official_err,
            )
        )

    rows = [asdict(m) for m in metrics]

    def _avg(values: list[float | None]) -> float | None:
        nums = [v for v in values if v is not None]
        if not nums:
            return None
        return float(np.mean(np.asarray(nums, dtype=np.float32)))

    summary = {
        "cases": len(rows),
        "baseline_success": sum(1 for r in rows if not r["baseline_error"]),
        "official_fair_success": sum(1 for r in rows if not r["official_fair_error"]),
        "baseline_time_avg_sec": _avg([r["baseline_time_sec"] for r in rows]),
        "official_fair_time_avg_sec": _avg([r["official_fair_time_sec"] for r in rows]),
    }

    report = {"summary": summary, "cases": rows}
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Fair benchmark: baseline holistic vs official pose2pass adapted")
    parser.add_argument("--output", default="outputs/render_stage_a_official_fair")
    parser.add_argument(
        "--prompt",
        default="1girl, full body, standing, anime key visual, clean lineart, expressive eyes, school courtyard, daylight",
    )
    parser.add_argument("--seed", type=int, default=20260313)
    args = parser.parse_args()

    report = run(Path(args.output), args.prompt, args.seed)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
