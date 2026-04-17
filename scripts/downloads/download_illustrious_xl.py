from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "runtime" / "comfyui.yaml"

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


def resolve_default_checkpoint_dir(config_path: Path) -> Path:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    section = payload.get("comfyui")
    if not isinstance(section, dict):
        raise ValueError(f"ComfyUI config missing `comfyui` section: {config_path}")
    root_dir = Path(section.get("root_dir", "")).expanduser()
    if not root_dir:
        raise ValueError(f"ComfyUI config missing `root_dir`: {config_path}")
    return root_dir / "models" / "checkpoints"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download an official Illustrious XL checkpoint into the local ComfyUI checkpoints directory."
    )
    parser.add_argument(
        "--version",
        choices=sorted(MODEL_SPECS.keys()),
        default="v1.1",
        help="Official Illustrious XL version to download. v1.1 is the recommended production checkpoint.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the ComfyUI config file used to resolve the default checkpoints directory.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Override Hugging Face repo id. Defaults to the selected official Illustrious XL repo.",
    )
    parser.add_argument(
        "--filename",
        default=None,
        help="Override filename inside the Hugging Face repo. Defaults to the selected official checkpoint filename.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination path. Defaults to <comfyui.root_dir>/models/checkpoints/<filename>.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    model_spec = MODEL_SPECS[args.version]
    repo_id = args.repo_id or model_spec["repo_id"]
    filename = args.filename or model_spec["filename"]

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        checkpoint_dir = resolve_default_checkpoint_dir(Path(args.config).expanduser().resolve())
        output_path = checkpoint_dir / filename

    output_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    shutil.copy2(downloaded, output_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
