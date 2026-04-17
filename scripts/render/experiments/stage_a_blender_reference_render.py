from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from keyframe_studio.comfy.client import render_img2img_preview
from keyframe_studio.comfy.workflows import WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE
from keyframe_studio.render.blender import export_stage_a_blender_preview
from keyframe_studio.render.proxy import ProxyRenderer
from keyframe_studio.workspace import create_sample_project


def _to_data_url_from_image(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _to_data_url_from_path(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the initial Stage A representation scene with a Blender-generated init image and reference character."
    )
    parser.add_argument("--output-dir", default="outputs/stage_a_blender_reference", help="Output directory.")
    parser.add_argument("--blender-bin", default=None, help="Path to Blender executable or set BLENDER_BIN.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint override.")
    parser.add_argument(
        "--reference",
        default="data/reference/909071.png",
        help="Reference character image.",
    )
    parser.add_argument("--seed", type=int, default=12345, help="Base seed.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = create_sample_project()
    proxy = ProxyRenderer(width=1024, height=768).render(bundle.keyframe)
    proxy_dir = output_dir / "proxy_packet"
    proxy_dir.mkdir(parents=True, exist_ok=True)
    for name, image in {
        "preview": proxy.preview,
        "pose": proxy.pose,
        "layout": proxy.layout,
        "depth": proxy.depth,
        "actor_mask": proxy.actor_mask,
        "ground_mask": proxy.ground_mask,
        "background_mask": proxy.background_mask,
    }.items():
        image.save(proxy_dir / f"{name}.png")

    blender_dir = output_dir / "blender_packet"
    blender_outputs = export_stage_a_blender_preview(
        keyframe=bundle.keyframe,
        output_dir=blender_dir,
        width=1024,
        height=768,
        blender_bin=args.blender_bin,
    )

    result = render_img2img_preview(
        prompt="1girl, full body, standing outdoors on grass, blue sky, white clouds, anime key visual, clean lineart, expressive eyes",
        workflow_name=WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE,
        reference_image_base64=_to_data_url_from_path(Path(args.reference)),
        init_image_base64=_to_data_url_from_path(blender_outputs["preview"]),
        pose_image_base64=_to_data_url_from_image(proxy.pose),
        actor_mask_base64=_to_data_url_from_image(proxy.actor_mask),
        ground_mask_base64=_to_data_url_from_image(proxy.ground_mask),
        background_mask_base64=_to_data_url_from_image(proxy.background_mask),
        depth_image_base64=_to_data_url_from_image(proxy.depth),
        checkpoint=args.checkpoint,
        seed=args.seed,
        save_debug_intermediates=True,
    )

    final_image = Image.open(BytesIO(base64.b64decode(result["image_png_base64"]))).convert("RGBA")
    final_image.save(output_dir / "final_render.png")

    summary = {
        "reference_image": str(Path(args.reference).resolve()),
        "workflow_name": WORKFLOW_OFFICIAL_POSE_DEPTH_PRECISE,
        "proxy_dir": str(proxy_dir.resolve()),
        "blender_dir": str(blender_dir.resolve()),
        "result": result,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
