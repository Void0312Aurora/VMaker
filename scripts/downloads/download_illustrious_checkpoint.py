from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download


MODEL_SPECS = {
    "v1.1": {
        "repo_id": "OnomaAIResearch/Illustrious-XL-v1.1",
        "filename": "Illustrious-XL-v1.1.safetensors",
    },
    "v1.0": {
        "repo_id": "OnomaAIResearch/Illustrious-XL-v1.0",
        "filename": "Illustrious-XL-v1.0.safetensors",
    },
    "v0.1": {
        "repo_id": "OnomaAIResearch/Illustrious-xl-early-release-v0",
        "filename": "Illustrious-XL-v0.1.safetensors",
    },
    "v0.1-guided": {
        "repo_id": "OnomaAIResearch/Illustrious-xl-early-release-v0",
        "filename": "Illustrious-XL-v0.1-GUIDED.safetensors",
    },
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_output(version: str) -> Path:
    config_path = _repo_root() / "configs" / "runtime" / "comfyui.yaml"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    comfyui_config = payload.get("comfyui") or {}
    root_dir = Path(str(comfyui_config.get("root_dir", "/home/void0312/comfy/ComfyUI"))).expanduser()
    filename = MODEL_SPECS[version]["filename"]
    return root_dir / "models" / "checkpoints" / filename


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download an official Illustrious XL checkpoint into the local ComfyUI checkpoints directory."
    )
    parser.add_argument(
        "--version",
        choices=sorted(MODEL_SPECS.keys()),
        default="v1.1",
        help="Official Illustrious XL release to download. Use v1.1 for the refined production checkpoint.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Override the Hugging Face repo id. Defaults to the official repo for the selected version.",
    )
    parser.add_argument(
        "--filename",
        default=None,
        help="Override the model filename inside the repo. Defaults to the official checkpoint filename.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination path. Defaults to <comfyui.root_dir>/models/checkpoints/<official filename>.",
    )
    args = parser.parse_args()

    spec = MODEL_SPECS[args.version]
    repo_id = args.repo_id or spec["repo_id"]
    filename = args.filename or spec["filename"]
    output_path = Path(args.output).expanduser().resolve() if args.output else _default_output(args.version).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    shutil.copy2(downloaded_path, output_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
