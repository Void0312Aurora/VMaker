from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib import request as urllib_request

from keyframe_studio.comfy.config import resolve_comfyui_config

CHUNK_SIZE = 1024 * 1024 * 8


@dataclass(frozen=True)
class DownloadSpec:
    filename: str
    url: str


DOWNLOAD_SPECS = {
    "control-lora": DownloadSpec(
        filename="control-lora-openposeXL2-rank256.safetensors",
        url=(
            "https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0/"
            "resolve/main/control-lora-openposeXL2-rank256.safetensors?download=true"
        ),
    ),
    "full": DownloadSpec(
        filename="OpenPoseXL2.safetensors",
        url=(
            "https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0/"
            "resolve/main/OpenPoseXL2.safetensors?download=true"
        ),
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download an SDXL OpenPose ControlNet model into ComfyUI.")
    parser.add_argument(
        "--variant",
        choices=sorted(DOWNLOAD_SPECS),
        default="control-lora",
        help="Which OpenPose model variant to download.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output file path. Defaults to <ComfyUI>/models/controlnet/<filename>.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload even if the target file already exists.",
    )
    return parser


def _default_target(filename: str) -> Path:
    config = resolve_comfyui_config()
    return Path(config.root_dir) / "models" / "controlnet" / filename


def _print_progress(downloaded: int, total: int) -> None:
    if total > 0:
        percent = downloaded / total * 100
        message = f"\r{downloaded / (1024 ** 3):.2f} / {total / (1024 ** 3):.2f} GiB ({percent:5.1f}%)"
    else:
        message = f"\r{downloaded / (1024 ** 3):.2f} GiB"
    sys.stdout.write(message)
    sys.stdout.flush()


def download_file(url: str, target: Path, *, force: bool) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        print(f"Model already exists: {target}")
        return target

    temp_path = target.with_suffix(target.suffix + ".part")
    if temp_path.exists() and force:
        temp_path.unlink()
    if target.exists() and force:
        target.unlink()

    downloaded = temp_path.stat().st_size if temp_path.exists() else 0
    request = urllib_request.Request(url)
    if downloaded:
        request.add_header("Range", f"bytes={downloaded}-")

    with urllib_request.urlopen(request, timeout=120) as response:
        content_length = response.getheader("Content-Length")
        total = int(content_length) + downloaded if content_length else 0
        mode = "ab" if downloaded and response.status == 206 else "wb"
        if mode == "wb":
            downloaded = 0
        with temp_path.open(mode) as handle:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                _print_progress(downloaded, total)
    sys.stdout.write("\n")
    temp_path.replace(target)
    print(f"Saved model to {target}")
    return target


def main() -> int:
    args = build_parser().parse_args()
    spec = DOWNLOAD_SPECS[args.variant]
    target = Path(args.output).expanduser() if args.output else _default_target(spec.filename)
    download_file(spec.url, target, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
