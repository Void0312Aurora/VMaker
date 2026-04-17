#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

if command -v python3.10 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.10)"
else
  PYTHON_BIN="$(command -v python3)"
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "${ROOT_DIR}[dev]"

python -m pip install \
  'numpy==1.26.4' \
  'transformers==4.37.2' \
  'peft==0.12.0' \
  'accelerate==0.21.0' \
  'tokenizers==0.15.1' \
  'sentencepiece==0.1.99' \
  'safetensors==0.4.5' \
  'huggingface-hub==0.24.7' \
  'trimesh==4.5.1' \
  'smplx==0.1.28' \
  'timm==0.6.13' \
  'einops==0.6.1' \
  'gdown==5.2.0' \
  'roma==1.5.0' \
  'yapf==0.43.0' \
  'addict==2.4.0' \
  'pytorch-lightning==2.3.3' \
  'torchmetrics==1.4.2'
python -m pip install --no-build-isolation --no-deps 'chumpy==0.70'
python -m pip install --no-deps 'git+https://github.com/haotian-liu/LLaVA.git@c121f0432da27facab705978f83c4ada465e46fd#egg=llava'

echo "Environment ready: ${VENV_DIR}"
