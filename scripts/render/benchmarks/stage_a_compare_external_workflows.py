from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from keyframe_studio.comfy.client import render_img2img_preview
from keyframe_studio.comfy.workflows import (
    WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED,
    WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE,
    WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE_LOWREF,
    WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL,
)
from keyframe_studio.render.blender import export_stage_a_blender_preview
from keyframe_studio.render.proxy import ProxyRenderer
from keyframe_studio.workspace import create_sample_project


def _to_data_url_image(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _to_data_url_path(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare borrowed external workflows on the same Stage A case.")
    parser.add_argument("--blender-bin", required=True, help="Path to Blender executable.")
    parser.add_argument("--checkpoint", default="Illustrious-XL-v1.1.safetensors")
    parser.add_argument("--reference", default="data/reference/909071.png")
    parser.add_argument("--output-dir", default="outputs/stage_a_external_compare")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = create_sample_project()
    proxy = ProxyRenderer(width=1024, height=768).render(bundle.keyframe)
    blender_outputs = export_stage_a_blender_preview(
        keyframe=bundle.keyframe,
        output_dir=output_dir / "blender_packet",
        width=1024,
        height=768,
        blender_bin=args.blender_bin,
    )

    init_b64 = _to_data_url_path(blender_outputs["preview"])
    ref_b64 = _to_data_url_path(Path(args.reference))
    pose_b64 = _to_data_url_image(proxy.pose)
    actor_mask_b64 = _to_data_url_image(proxy.actor_mask)
    ground_mask_b64 = _to_data_url_image(proxy.ground_mask)
    bg_mask_b64 = _to_data_url_image(proxy.background_mask)
    depth_b64 = _to_data_url_image(proxy.depth)

    workflows = [
        WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE,
        WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE_LOWREF,
        WORKFLOW_OFFICIAL_POSE_DEPTH_ADVANCED,
        WORKFLOW_OFFICIAL_POSE_DEPTH_REGIONAL,
    ]
    results = {}
    for index, workflow_name in enumerate(workflows):
        result = render_img2img_preview(
            prompt="1girl, full body, standing outdoors on grass, blue sky, white clouds, anime key visual, clean lineart, expressive eyes",
            workflow_name=workflow_name,
            reference_image_base64=ref_b64,
            init_image_base64=init_b64,
            pose_image_base64=pose_b64,
            actor_mask_base64=actor_mask_b64,
            ground_mask_base64=ground_mask_b64,
            background_mask_base64=bg_mask_b64,
            depth_image_base64=depth_b64,
            checkpoint=args.checkpoint,
            seed=args.seed + index * 1000,
            save_debug_intermediates=True,
        )
        image = Image.open(BytesIO(base64.b64decode(result["image_png_base64"]))).convert("RGBA")
        image.save(output_dir / f"{workflow_name}.png")
        results[workflow_name] = result

    (output_dir / "compare_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
