from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the SDXL depth ControlNet model for local ComfyUI.")
    parser.add_argument(
        "--repo-id",
        default="diffusers/controlnet-depth-sdxl-1.0-mid",
        help="Hugging Face repo id to download from.",
    )
    parser.add_argument(
        "--filename",
        default="diffusion_pytorch_model.safetensors",
        help="Model filename inside the repo.",
    )
    parser.add_argument(
        "--output",
        default="/home/void0312/comfy/ComfyUI/models/controlnet/controlnet-depth-sdxl-1.0-mid.safetensors",
        help="Destination path for the ControlNet weights.",
    )
    args = parser.parse_args()

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded = Path(hf_hub_download(repo_id=args.repo_id, filename=args.filename))
    shutil.copy2(downloaded, output_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
