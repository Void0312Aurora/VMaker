#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UNIPOSE_CACHE_DIR="${ROOT_DIR}/third_party/UniPose/cache/smpl_models"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/bootstrap/install_smpl_models.sh /path/to/smpl_models_or_parent [--copy]" >&2
  exit 1
fi

SOURCE_ROOT="$(realpath "$1")"
MODE="symlink"
if [[ "${2:-}" == "--copy" ]]; then
  MODE="copy"
fi

detect_dir() {
  local base="$1"
  local kind="$2"
  if [[ -d "${base}/${kind}" ]]; then
    echo "${base}/${kind}"
    return 0
  fi
  if [[ -f "${base}/${kind^^}_NEUTRAL.npz" ]]; then
    echo "${base}"
    return 0
  fi
  return 1
}

detect_smplh_layout() {
  local base="$1"
  if [[ -d "${base}/neutral" && -f "${base}/neutral/model.npz" ]]; then
    echo "${base}"
    return 0
  fi
  if [[ -d "${base}/smplh/neutral" && -f "${base}/smplh/neutral/model.npz" ]]; then
    echo "${base}/smplh"
    return 0
  fi
  return 1
}

SMPLH_SOURCE="$(detect_smplh_layout "${SOURCE_ROOT}" || detect_dir "${SOURCE_ROOT}" "smplh" || true)"
SMPLX_SOURCE="$(detect_dir "${SOURCE_ROOT}" "smplx" || true)"

if [[ -z "${SMPLH_SOURCE}" ]]; then
  echo "Could not find SMPLH models under: ${SOURCE_ROOT}" >&2
  exit 1
fi

mkdir -p "${UNIPOSE_CACHE_DIR}"

link_or_copy_dir() {
  local src="$1"
  local dst="$2"
  rm -rf "${dst}"
  if [[ "${MODE}" == "copy" ]]; then
    cp -r "${src}" "${dst}"
  else
    ln -s "${src}" "${dst}"
  fi
}

link_or_copy_dir "${SMPLH_SOURCE}" "${UNIPOSE_CACHE_DIR}/smplh"
if [[ -n "${SMPLX_SOURCE}" ]]; then
  link_or_copy_dir "${SMPLX_SOURCE}" "${UNIPOSE_CACHE_DIR}/smplx"
fi

normalize_smplh_aliases() {
  local smplh_dir="$1"
  mkdir -p "${smplh_dir}"
  if [[ -f "${smplh_dir}/neutral/model.npz" && ! -e "${smplh_dir}/SMPLH_NEUTRAL.npz" ]]; then
    ln -s "${smplh_dir}/neutral/model.npz" "${smplh_dir}/SMPLH_NEUTRAL.npz"
  fi
  if [[ -f "${smplh_dir}/female/model.npz" && ! -e "${smplh_dir}/SMPLH_FEMALE.npz" ]]; then
    ln -s "${smplh_dir}/female/model.npz" "${smplh_dir}/SMPLH_FEMALE.npz"
  fi
  if [[ -f "${smplh_dir}/male/model.npz" && ! -e "${smplh_dir}/SMPLH_MALE.npz" ]]; then
    ln -s "${smplh_dir}/male/model.npz" "${smplh_dir}/SMPLH_MALE.npz"
  fi
}

normalize_smplh_aliases "${UNIPOSE_CACHE_DIR}/smplh"

echo "Installed SMPL assets into ${UNIPOSE_CACHE_DIR}"
echo "  - smplh: ${UNIPOSE_CACHE_DIR}/smplh"
if [[ -n "${SMPLX_SOURCE}" ]]; then
  echo "  - smplx: ${UNIPOSE_CACHE_DIR}/smplx"
else
  echo "  - smplx: not provided"
fi
