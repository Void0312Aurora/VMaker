from __future__ import annotations

import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..models import HumanoidPoseSpec, ProjectBundle, Vector3

UNIPOSE_SMPLH_JOINT_ORDER: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

UNIPOSE_TO_CANONICAL: dict[str, str] = {
    "pelvis": "hips",
    "left_hip": "leftUpperLeg",
    "right_hip": "rightUpperLeg",
    "spine1": "spine",
    "left_knee": "leftLowerLeg",
    "right_knee": "rightLowerLeg",
    "spine2": "chest",
    "left_ankle": "leftFoot",
    "right_ankle": "rightFoot",
    "spine3": "upperChest",
    "left_foot": "leftToes",
    "right_foot": "rightToes",
    "neck": "neck",
    "left_collar": "leftShoulder",
    "right_collar": "rightShoulder",
    "head": "head",
    "left_shoulder": "leftUpperArm",
    "right_shoulder": "rightUpperArm",
    "left_elbow": "leftLowerArm",
    "right_elbow": "rightLowerArm",
    "left_wrist": "leftHand",
    "right_wrist": "rightHand",
}


@dataclass(slots=True)
class UniPoseRuntimeConfig:
    root_dir: Path
    python_bin: str
    model_path: str
    model_base: str
    config_path: str
    device: str
    timeout_seconds: int
    server_url: str = "http://127.0.0.1:18765"

    @classmethod
    def from_env(cls) -> "UniPoseRuntimeConfig | None":
        root = os.getenv("KEYFRAME_STUDIO_UNIPOSE_ROOT")
        if not root:
            return None

        root_dir = Path(root).expanduser().resolve()
        python_bin = os.getenv("KEYFRAME_STUDIO_UNIPOSE_PYTHON", sys.executable)
        model_path = os.getenv("KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH", str(root_dir / "cache" / "unipose"))
        model_base = os.getenv("KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE", str(root_dir / "cache" / "llava-v1.6-mistral-7b"))
        config_path = os.getenv("KEYFRAME_STUDIO_UNIPOSE_CONFIG", str(root_dir / "configs" / "inference.py"))
        device = os.getenv("KEYFRAME_STUDIO_UNIPOSE_DEVICE", "cuda:0")
        timeout_seconds = int(os.getenv("KEYFRAME_STUDIO_UNIPOSE_TIMEOUT", "120"))
        server_port = int(os.getenv("KEYFRAME_STUDIO_UNIPOSE_SERVER_PORT", "18765"))
        server_url = os.getenv(
            "KEYFRAME_STUDIO_UNIPOSE_SERVER_URL",
            f"http://127.0.0.1:{server_port}",
        )
        return cls(
            root_dir=root_dir,
            python_bin=python_bin,
            model_path=model_path,
            model_base=model_base,
            config_path=config_path,
            device=device,
            timeout_seconds=timeout_seconds,
            server_url=server_url,
        )

    @property
    def is_ready(self) -> bool:
        return (
            self.root_dir.exists()
            and (Path(self.python_bin).exists() or shutil.which(self.python_bin) is not None)
            and Path(self.model_path).exists()
            and Path(self.model_base).exists()
            and Path(self.config_path).exists()
        )


def extract_reference_images(bundle: ProjectBundle) -> list[str]:
    """Extract reference images from bundle (currently returns empty list for single-pose mode)."""
    return []


def build_unipose_prompt(prompt: str, image_paths: list[str]) -> str:
    next_prompt = prompt.strip()
    if not next_prompt:
        next_prompt = "A person standing naturally."
    if image_paths and "<image>" not in next_prompt:
        placeholders = " ".join("<image>" for _ in image_paths)
        next_prompt = f"{next_prompt} {placeholders}".strip()
    return next_prompt


def build_unipose_refine_prompt(prompt: str, image_paths: list[str]) -> str:
    next_prompt = prompt.strip()
    if not next_prompt:
        next_prompt = "keep the person standing naturally"
    if "<pose>" not in next_prompt:
        next_prompt = f"Please refine the pose <pose> using this description: {next_prompt}."
    if image_paths and "<image>" not in next_prompt:
        placeholders = " ".join("<image>" for _ in image_paths)
        next_prompt = f"{next_prompt} {placeholders}".strip()
    return next_prompt


def normalize_unipose_body_pose(body_pose: object) -> np.ndarray:
    axis_angles = _normalize_axis_angle_pose(body_pose).copy()
    axis_angles[0] = np.zeros(3, dtype=np.float64)
    return axis_angles


def extract_unipose_root_orientation_axis_angle(body_pose: object) -> Vector3:
    axis_angles = _normalize_axis_angle_pose(body_pose)
    root = axis_angles[0]
    return (
        round(float(root[0]), 6),
        round(float(root[1]), 6),
        round(float(root[2]), 6),
    )


def extract_unipose_root_orientation_euler_degrees(body_pose: object) -> Vector3:
    axis_angles = _normalize_axis_angle_pose(body_pose)
    rotation_matrix = axis_angle_to_rotation_matrix(axis_angles[0])
    return rotation_matrix_to_euler_xyz_degrees(rotation_matrix)


def run_unipose_inference(
    *,
    prompt: str,
    config: UniPoseRuntimeConfig,
    image_paths: list[str] | None = None,
    pose_a_rotmat: np.ndarray | None = None,
    pose_b_rotmat: np.ndarray | None = None,
) -> dict[str, object]:
    """Send an inference request to the persistent UniPose server.

    The server must already be running (started by dev_launcher.py).
    If the server is still loading the model or not reachable, raises
    RuntimeError immediately — no long waits.
    """
    import urllib.error
    import urllib.request

    server_url = config.server_url.rstrip("/")

    # ── 1. Fast health check (5 s timeout) ───────────────────────────────────
    try:
        with urllib.request.urlopen(f"{server_url}/health", timeout=5) as resp:
            health = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        # Server is up but returned a non-2xx status (e.g. 503 while loading).
        # Try to read the JSON body to get the real `status` field.
        try:
            health = json.loads(exc.read())
        except Exception:
            raise RuntimeError(
                f"UniPose server returned HTTP {exc.code} {exc.reason}. "
                "Check server logs for details."
            ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"UniPose server is not reachable at {server_url}.\n"
            "Make sure the dev launcher is running with UniPose env configured.\n"
            f"Connection error: {exc.reason}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"UniPose health check failed: {exc}") from exc

    status = health.get("status")
    if status == "loading":
        raise RuntimeError(
            "UniPose server is still loading the model. "
            "This takes 2-5 minutes on first start. Please wait and retry."
        )
    if status == "error":
        raise RuntimeError(
            f"UniPose server encountered a model load error: {health.get('error', 'unknown')}"
        )
    if status != "ready":
        raise RuntimeError(f"UniPose server returned unexpected health status: {status!r}")

    # ── 2. Send inference request ─────────────────────────────────────────────
    payload: dict[str, object] = {"prompt": prompt, "images": image_paths or []}
    if pose_a_rotmat is not None:
        payload["pose_a_rotmat"] = np.asarray(pose_a_rotmat, dtype=np.float32).tolist()
    if pose_b_rotmat is not None:
        payload["pose_b_rotmat"] = np.asarray(pose_b_rotmat, dtype=np.float32).tolist()

    body = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        f"{server_url}/infer",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_seconds) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"UniPose server inference failed (HTTP {exc.code}): {error_body[:600]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"UniPose server connection lost during inference: {exc.reason}"
        ) from exc


def convert_unipose_body_pose_to_rotations(
    body_pose: object,
    *,
    normalize_root: bool = False,
) -> dict[str, Vector3]:
    axis_angles = normalize_unipose_body_pose(body_pose) if normalize_root else _normalize_axis_angle_pose(body_pose)
    rotations: dict[str, Vector3] = {}

    for joint_name, axis_angle in zip(UNIPOSE_SMPLH_JOINT_ORDER, axis_angles, strict=True):
        canonical_name = UNIPOSE_TO_CANONICAL.get(joint_name)
        if canonical_name is None:
            continue
        rotation_matrix = axis_angle_to_rotation_matrix(axis_angle)
        rotations[canonical_name] = rotation_matrix_to_euler_xyz_degrees(rotation_matrix)

    return rotations


def build_unipose_rotmat_from_pose_spec(pose: HumanoidPoseSpec) -> np.ndarray:
    matrices: list[np.ndarray] = []
    for joint_name in UNIPOSE_SMPLH_JOINT_ORDER:
        canonical_name = UNIPOSE_TO_CANONICAL.get(joint_name)
        euler = pose.joint_rotations.get(canonical_name, (0.0, 0.0, 0.0)) if canonical_name else (0.0, 0.0, 0.0)
        matrices.append(euler_xyz_degrees_to_rotation_matrix(euler))
    return np.stack(matrices, axis=0)


def _normalize_axis_angle_pose(body_pose: object) -> np.ndarray:
    array = np.asarray(body_pose, dtype=np.float64)
    if array.ndim == 1 and array.size == 66:
        array = array.reshape(22, 3)
    elif array.ndim == 2 and array.shape == (1, 66):
        array = array.reshape(22, 3)
    elif array.ndim == 2 and array.shape == (22, 3):
        pass
    elif array.ndim == 3 and array.shape[0] == 1 and array.shape[1:] == (22, 3):
        array = array[0]
    else:
        raise ValueError(f"Unsupported UniPose body pose shape: {array.shape}")
    return array


def axis_angle_to_rotation_matrix(axis_angle: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64)

    axis = axis_angle / theta
    x, y, z = axis.tolist()
    k = np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )
    identity = np.eye(3, dtype=np.float64)
    return identity + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def euler_xyz_degrees_to_rotation_matrix(euler: Vector3) -> np.ndarray:
    x, y, z = (math.radians(float(value)) for value in euler)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def rotation_matrix_to_euler_xyz_degrees(matrix: np.ndarray) -> Vector3:
    sy = matrix[0, 2]
    sy = max(-1.0, min(1.0, float(sy)))
    if abs(sy) < 0.999999:
        x = math.atan2(-matrix[1, 2], matrix[2, 2])
        y = math.asin(sy)
        z = math.atan2(-matrix[0, 1], matrix[0, 0])
    else:
        x = math.atan2(matrix[2, 1], matrix[1, 1])
        y = math.asin(sy)
        z = 0.0
    return (
        math.degrees(x),
        math.degrees(y),
        math.degrees(z),
    )


