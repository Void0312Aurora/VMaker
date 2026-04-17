from __future__ import annotations

import argparse
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from keyframe_studio.comfy.client import render_img2img_preview
from keyframe_studio.comfy.tags import infer_danbooru_tags, prepend_reference_tags
from keyframe_studio.comfy.workflows import (
    WORKFLOW_OFFICIAL_IMG2IMG_MINIMAL,
    WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL,
    WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
    WORKFLOW_OFFICIAL_IMG2IMG_POSE_MINIMAL,
)


def _to_data_url_path(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _file_manifest(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare official-img2img follow-up workflows on the same fixed inputs.")
    parser.add_argument("--checkpoint", default="Illustrious-XL-v1.1.safetensors")
    parser.add_argument("--init-image", default="outputs/stage_a_blender_reference/blender_packet/blender_preview.png")
    parser.add_argument("--pose-image", default="outputs/stage_a_blender_reference/proxy_packet/pose.png")
    parser.add_argument("--actor-mask", default="outputs/stage_a_blender_reference/proxy_packet/actor_mask.png")
    parser.add_argument("--ground-mask", default="outputs/stage_a_blender_reference/proxy_packet/ground_mask.png")
    parser.add_argument("--background-mask", default="outputs/stage_a_blender_reference/proxy_packet/background_mask.png")
    parser.add_argument("--depth-image", default="outputs/stage_a_blender_reference/proxy_packet/depth.png")
    parser.add_argument("--reference-image", default="data/reference/909071.png")
    parser.add_argument("--style-image", default=None, help="Optional style image. Defaults to reference image for smoke test.")
    parser.add_argument("--tag-reference-image", default=None, help="Image used to infer Danbooru-style tags. Defaults to reference image.")
    parser.add_argument("--style-lora-name", default="Blue_archive_style.safetensors")
    parser.add_argument("--style-lora-trigger-words", default="Blue archive style")
    parser.add_argument("--style-lora-strength-model", type=float, default=0.8)
    parser.add_argument("--style-lora-strength-clip", type=float, default=1.0)
    parser.add_argument("--output-dir", default="outputs/stage_a_official_img2img_followups")
    parser.add_argument("--seed", type=int, default=20260315)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--cfg", type=float, default=5.0)
    parser.add_argument("--denoise", type=float, default=0.66)
    parser.add_argument("--depth-strength", type=float, default=0.55)
    parser.add_argument("--depth-start-percent", type=float, default=0.0)
    parser.add_argument("--depth-end-percent", type=float, default=0.70)
    parser.add_argument("--pose-strength", type=float, default=0.65)
    parser.add_argument("--pose-start-percent", type=float, default=0.0)
    parser.add_argument("--pose-end-percent", type=float, default=0.75)
    parser.add_argument(
        "--prompt",
        default="1girl, full body, standing outdoors on grass, blue sky, white clouds, anime illustration, clean lineart",
    )
    parser.add_argument(
        "--character-prompt",
        default=(
            "1girl, full body, standing outdoors on grass, blue sky, white clouds, anime illustration, clean lineart, "
            "distinct blue twin-tails, halo, school uniform, expressive face, character-focused composition"
        ),
    )
    parser.add_argument(
        "--style-prompt",
        default=(
            "1girl, full body, standing outdoors on grass, blue sky, white clouds, anime illustration, clean lineart, "
            "distinct blue twin-tails, halo, school uniform, expressive face, Blue Archive style, vibrant cel shading"
        ),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    init_b64 = _to_data_url_path(Path(args.init_image))
    pose_b64 = _to_data_url_path(Path(args.pose_image))
    actor_mask_b64 = _to_data_url_path(Path(args.actor_mask))
    ground_mask_b64 = _to_data_url_path(Path(args.ground_mask))
    background_mask_b64 = _to_data_url_path(Path(args.background_mask))
    depth_b64 = _to_data_url_path(Path(args.depth_image))
    ref_b64 = _to_data_url_path(Path(args.reference_image))
    style_b64 = _to_data_url_path(Path(args.style_image or args.reference_image))
    tag_reference_image = Path(args.tag_reference_image or args.reference_image)
    reference_tags = infer_danbooru_tags(tag_reference_image)
    character_prompt = prepend_reference_tags(args.character_prompt, reference_tags)
    style_prompt = prepend_reference_tags(args.style_prompt, reference_tags)

    workflows = [
        (WORKFLOW_OFFICIAL_IMG2IMG_MINIMAL, None, args.prompt),
        (WORKFLOW_OFFICIAL_IMG2IMG_POSE_MINIMAL, None, args.prompt),
        (WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_MINIMAL, None, character_prompt),
        (WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL, style_b64, style_prompt),
    ]

    results: dict[str, dict[str, object]] = {}
    input_manifest = {
        "init_image": _file_manifest(Path(args.init_image)),
        "pose_image": _file_manifest(Path(args.pose_image)),
        "actor_mask": _file_manifest(Path(args.actor_mask)),
        "ground_mask": _file_manifest(Path(args.ground_mask)),
        "background_mask": _file_manifest(Path(args.background_mask)),
        "depth_image": _file_manifest(Path(args.depth_image)),
        "reference_image": _file_manifest(Path(args.reference_image)),
        "style_image": _file_manifest(Path(args.style_image or args.reference_image)),
        "tag_reference_image": _file_manifest(tag_reference_image),
        "checkpoint": args.checkpoint,
        "reference_tags": reference_tags,
        "prompt": args.prompt,
        "character_prompt": args.character_prompt,
        "style_prompt": args.style_prompt,
        "character_prompt_with_tags": character_prompt,
        "style_prompt_with_tags": style_prompt,
        "seed": args.seed,
        "steps": args.steps,
        "cfg": args.cfg,
        "denoise": args.denoise,
        "depth_strength": args.depth_strength,
        "depth_start_percent": args.depth_start_percent,
        "depth_end_percent": args.depth_end_percent,
        "pose_strength": args.pose_strength,
        "pose_start_percent": args.pose_start_percent,
        "pose_end_percent": args.pose_end_percent,
    }
    for workflow_name, style_ref_b64, workflow_prompt in workflows:
        result = render_img2img_preview(
            prompt=workflow_prompt,
            workflow_name=workflow_name,
            reference_image_base64=ref_b64,
            style_reference_image_base64=style_ref_b64,
            init_image_base64=init_b64,
            pose_image_base64=pose_b64,
            actor_mask_base64=actor_mask_b64,
            ground_mask_base64=ground_mask_b64,
            background_mask_base64=background_mask_b64,
            depth_image_base64=depth_b64,
            checkpoint=args.checkpoint,
            style_lora_enabled=workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL,
            style_lora_name=(
                args.style_lora_name
                if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL
                else None
            ),
            style_lora_trigger_words=(
                args.style_lora_trigger_words
                if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL
                else None
            ),
            style_lora_strength_model=(
                args.style_lora_strength_model
                if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL
                else None
            ),
            style_lora_strength_clip=(
                args.style_lora_strength_clip
                if workflow_name == WORKFLOW_OFFICIAL_IMG2IMG_POSE_CHARACTER_STYLE_MINIMAL
                else None
            ),
            depth_strength=args.depth_strength,
            depth_start_percent=args.depth_start_percent,
            depth_end_percent=args.depth_end_percent,
            pose_strength=args.pose_strength,
            pose_start_percent=args.pose_start_percent,
            pose_end_percent=args.pose_end_percent,
            steps=args.steps,
            cfg=args.cfg,
            denoise=args.denoise,
            seed=args.seed,
            save_debug_intermediates=False,
        )
        image = Image.open(BytesIO(base64.b64decode(result["image_png_base64"]))).convert("RGBA")
        label = workflow_name or "official_img2img_base"
        image.save(output_dir / f"{label}.png")
        results[label] = result

    (output_dir / "compare_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "input_manifest.json").write_text(
        json.dumps(input_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
