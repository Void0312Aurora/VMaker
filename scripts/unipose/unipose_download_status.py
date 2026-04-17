from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Target:
    name: str
    final_path: str
    partial_patterns: tuple[str, ...]
    expected_size: int | None


TARGETS: tuple[Target, ...] = (
    Target(
        name="clip-vit model",
        final_path="cache/clip-vit-large-patch14-336/pytorch_model.bin",
        partial_patterns=(
            "cache/clip-vit-large-patch14-336/.cache/huggingface/download/pytorch_model.bin*.incomplete",
        ),
        expected_size=1_711_974_081,
    ),
    Target(
        name="unipose adapter",
        final_path="cache/unipose/adapter_model.safetensors",
        partial_patterns=(
            "cache/unipose/.cache/huggingface/download/adapter_model.safetensors*.incomplete",
        ),
        expected_size=335_605_144,
    ),
    Target(
        name="unipose non-lora",
        final_path="cache/unipose/non_lora_trainables.bin",
        partial_patterns=(
            "cache/unipose/.cache/huggingface/download/non_lora_trainables.bin*.incomplete",
        ),
        expected_size=611_666_688,
    ),
    Target(
        name="pose_vqvae",
        final_path="cache/pose_vqvae/best_MPJPE.ckpt",
        partial_patterns=(),
        expected_size=150_427_920,
    ),
    Target(
        name="tokenhmr",
        final_path="cache/tokenhmr_model.ckpt",
        partial_patterns=(
            "cache/tokenhmr_model.ckpt*.part",
        ),
        expected_size=None,
    ),
    Target(
        name="llava shard 1/4",
        final_path="cache/llava-v1.6-mistral-7b/model-00001-of-00004.safetensors",
        partial_patterns=(
            "cache/llava-v1.6-mistral-7b/.cache/huggingface/download/model-00001-of-00004*.incomplete",
        ),
        expected_size=4_943_170_624,
    ),
    Target(
        name="llava shard 2/4",
        final_path="cache/llava-v1.6-mistral-7b/model-00002-of-00004.safetensors",
        partial_patterns=(
            "cache/llava-v1.6-mistral-7b/.cache/huggingface/download/model-00002-of-00004*.incomplete",
        ),
        expected_size=4_999_819_336,
    ),
    Target(
        name="llava shard 3/4",
        final_path="cache/llava-v1.6-mistral-7b/model-00003-of-00004.safetensors",
        partial_patterns=(
            "cache/llava-v1.6-mistral-7b/.cache/huggingface/download/model-00003-of-00004*.incomplete",
        ),
        expected_size=4_927_408_360,
    ),
    Target(
        name="llava shard 4/4",
        final_path="cache/llava-v1.6-mistral-7b/model-00004-of-00004.safetensors",
        partial_patterns=(
            "cache/llava-v1.6-mistral-7b/.cache/huggingface/download/model-00004-of-00004*.incomplete",
        ),
        expected_size=262_144_128,
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="third_party/UniPose")
    parser.add_argument("--watch", type=float, default=0.0, help="Repeat status snapshots every N seconds.")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        print(f"[status] root not found: {root}", file=sys.stderr)
        return 1

    if args.watch > 0:
        try:
            while True:
                print_status(root)
                time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0

    print_status(root)
    return 0


def print_status(root: Path) -> None:
    rows = [collect_target_status(root, target) for target in TARGETS]
    total_current = sum(row.current_size for row in rows if row.expected_size is not None)
    total_expected = sum(row.expected_size for row in rows if row.expected_size is not None)
    overall_percent = (total_current / total_expected * 100.0) if total_expected else 0.0

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[status] {timestamp}")
    print(
        f"[status] overall {progress_bar(overall_percent)} "
        f"{overall_percent:6.2f}%  {format_size(total_current)} / {format_size(total_expected)}"
    )
    for row in rows:
        if row.expected_size is None:
            print(
                f"[status] {row.name:<18} {row.state:<8} {format_size(row.current_size):>10}"
            )
            continue
        percent = 100.0 if row.expected_size == 0 else row.current_size / row.expected_size * 100.0
        print(
            f"[status] {row.name:<18} {progress_bar(percent)} "
            f"{percent:6.2f}%  {format_size(row.current_size)} / {format_size(row.expected_size)}  {row.state}"
        )
    print("[status] --")
    sys.stdout.flush()


@dataclass(frozen=True, slots=True)
class TargetStatus:
    name: str
    current_size: int
    expected_size: int | None
    state: str


def collect_target_status(root: Path, target: Target) -> TargetStatus:
    final_path = root / target.final_path
    if final_path.exists():
        size = final_path.stat().st_size
        return TargetStatus(target.name, size, target.expected_size or size, "done")

    partial_size = 0
    for pattern in target.partial_patterns:
        for candidate in root.glob(pattern):
            try:
                partial_size = max(partial_size, candidate.stat().st_size)
            except FileNotFoundError:
                continue
    if partial_size > 0:
        return TargetStatus(target.name, partial_size, target.expected_size, "partial")
    return TargetStatus(target.name, 0, target.expected_size, "pending")


def progress_bar(percent: float, width: int = 24) -> str:
    bounded = max(0.0, min(100.0, percent))
    filled = int(round(width * bounded / 100.0))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def format_size(value: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    unit_index = 0
    while size >= 1024.0 and unit_index < len(units) - 1:
        size /= 1024.0
        unit_index += 1
    return f"{size:7.2f} {units[unit_index]}"


if __name__ == "__main__":
    raise SystemExit(main())
