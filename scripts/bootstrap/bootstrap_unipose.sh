#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
THIRD_PARTY_DIR="${ROOT_DIR}/third_party"
UNIPOSE_DIR="${THIRD_PARTY_DIR}/UniPose"
VENV_PYTHON="${ROOT_DIR}/.venv/bin/python"
VENV_GDOWN="${ROOT_DIR}/.venv/bin/gdown"
SKIP_LLAVA=0
LOG_FILE=""
STATUS_INTERVAL="${UNIPOSE_STATUS_INTERVAL:-15}"
STATUS_PID=""

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-llava)
      SKIP_LLAVA=1
      shift
      ;;
    --log-file)
      LOG_FILE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  exec > >(tee -a "${LOG_FILE}") 2>&1
fi

cleanup() {
  if [[ -n "${STATUS_PID}" ]]; then
    kill "${STATUS_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

mkdir -p "${THIRD_PARTY_DIR}"
if [[ ! -d "${UNIPOSE_DIR}" ]]; then
  git clone https://github.com/VIPL-VISMOD/UniPose "${UNIPOSE_DIR}"
fi

if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo ".venv is missing. Run scripts/bootstrap/bootstrap_env.sh first." >&2
  exit 1
fi

mkdir -p \
  "${UNIPOSE_DIR}/cache/unipose" \
  "${UNIPOSE_DIR}/cache/clip-vit-large-patch14-336" \
  "${UNIPOSE_DIR}/cache/llava-v1.6-mistral-7b" \
  "${UNIPOSE_DIR}/cache/pose_vqvae"

if [[ -n "${LOG_FILE}" ]]; then
  echo "[status] monitor interval: ${STATUS_INTERVAL}s"
  "${VENV_PYTHON}" "${ROOT_DIR}/scripts/unipose/unipose_download_status.py" --root "${UNIPOSE_DIR}" --watch "${STATUS_INTERVAL}" &
  STATUS_PID="$!"
fi

SKIP_LLAVA_ENV="${SKIP_LLAVA}" "${VENV_PYTHON}" - <<'PY'
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


def download_file(repo_id: str, local_dir: Path, filename: str) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[hf] {repo_id} :: {filename}", flush=True)
    try:
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))
    except Exception as error:
        if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1":
            print(
                f"[hf][warn] hf_transfer failed for {repo_id} :: {filename}: {error}",
                flush=True,
            )
            print("[hf][retry] retrying with HF_HUB_ENABLE_HF_TRANSFER=0", flush=True)
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))
        else:
            raise


downloads = {
    "openai/clip-vit-large-patch14-336": (
        Path("third_party/UniPose/cache/clip-vit-large-patch14-336"),
        [
            "config.json",
            "merges.txt",
            "preprocessor_config.json",
            "pytorch_model.bin",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    ),
    "L-yiheng/UniPose": (
        Path("third_party/UniPose/cache/unipose"),
        [
            ".gitattributes",
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
            "added_tokens.json",
            "config.json",
            "non_lora_trainables.bin",
            "special_tokens_map.json",
            "tokenizer.model",
            "tokenizer_config.json",
        ],
    ),
}

if os.environ.get("SKIP_LLAVA_ENV") != "1":
    downloads["liuhaotian/llava-v1.6-mistral-7b"] = (
        Path("third_party/UniPose/cache/llava-v1.6-mistral-7b"),
        [
            "config.json",
            "generation_config.json",
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
            "model.safetensors.index.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
        ],
    )

for repo_id, (local_dir, files) in downloads.items():
    for filename in files:
        download_file(repo_id, local_dir, filename)
PY

"${VENV_GDOWN}" --fuzzy 'https://drive.google.com/file/d/1RZfB3oD2LitzQTKhc7dDX4IB0bY8yCEt/view?usp=share_link' \
  -O "${UNIPOSE_DIR}/cache/tokenhmr_model.ckpt"
"${VENV_GDOWN}" --folder --fuzzy 'https://drive.google.com/drive/folders/1YSPZNjkIrFnSFnRDbyYh1JeW5G9fjDfw?usp=share_link' \
  -O "${UNIPOSE_DIR}/cache/pose_vqvae"

if [[ ! -f "${UNIPOSE_DIR}/cache/tokenhmr_model.ckpt" ]]; then
  echo "[warn] tokenhmr_model.ckpt is still missing. Check for partial files under ${UNIPOSE_DIR}/cache." >&2
fi
if [[ ! -f "${UNIPOSE_DIR}/cache/smpl_models/smplh/SMPLH_NEUTRAL.npz" ]]; then
  echo "[warn] SMPLH_NEUTRAL.npz is missing. Install it manually, then run:" >&2
  echo "       bash scripts/bootstrap/install_smpl_models.sh /path/to/smpl_models" >&2
fi

cat <<EOF
UniPose runtime is installed under:
  ${UNIPOSE_DIR}

Export these variables before running inference:
  export KEYFRAME_STUDIO_UNIPOSE_ROOT="${UNIPOSE_DIR}"
  export KEYFRAME_STUDIO_UNIPOSE_PYTHON="${VENV_PYTHON}"
  export KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH="${UNIPOSE_DIR}/cache/unipose"
  export KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE="${UNIPOSE_DIR}/cache/llava-v1.6-mistral-7b"
  export KEYFRAME_STUDIO_UNIPOSE_CONFIG="${UNIPOSE_DIR}/configs/inference.py"

Note:
  - SMPL/SMPLX mesh assets are not downloaded here.
  - To enable official BodyModel-based joint extraction and mesh validation, install them with:
      bash scripts/bootstrap/install_smpl_models.sh /path/to/smpl_models
EOF
