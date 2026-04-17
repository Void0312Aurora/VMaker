from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from ..pose.kinematics import SKELETON_EDGES

ROOT_DIR = Path(__file__).resolve().parents[2]
BLENDER_SCRIPT_PATH = ROOT_DIR / "scripts" / "render" / "blender" / "blender_stage_a_preview.py"


def resolve_blender_bin(explicit: str | None = None) -> str:
    candidates = [
        explicit,
        os.environ.get("BLENDER_BIN"),
        "/usr/bin/blender",
        "/usr/local/bin/blender",
        "/snap/bin/blender",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.exists() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError(
        "Blender binary not found. Pass `blender_bin=...` or set `BLENDER_BIN`."
    )


def export_stage_a_blender_preview(
    *,
    keyframe,
    output_dir: str | Path,
    width: int = 1024,
    height: int = 768,
    blender_bin: str | None = None,
) -> dict[str, Path]:
    resolved_blender = resolve_blender_bin(blender_bin)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    pose = keyframe.actor.humanoid_pose
    if not pose.joint_positions_3d:
        raise ValueError("Keyframe humanoid pose must include joint_positions_3d for Blender export.")

    actor_origin = keyframe.actor.position_3d
    joints = {
        joint_id: [
            float(position[0] + actor_origin[0]),
            float(position[1] + actor_origin[1]),
            float(position[2] + actor_origin[2]),
        ]
        for joint_id, position in pose.joint_positions_3d.items()
    }
    payload: dict[str, Any] = {
        "camera": {
            "position": [float(v) for v in keyframe.camera.position_3d],
            "look_at": [float(v) for v in keyframe.camera.look_at_3d],
            "focal_length": float(keyframe.camera.focal_length),
        },
        "resolution": {"width": int(width), "height": int(height)},
        "joints": joints,
        "skeleton_edges": [list(edge) for edge in SKELETON_EDGES],
        "render_paths": {
            "preview": str((target_dir / "blender_preview.png").resolve()),
            "actor_mask": str((target_dir / "blender_actor_mask.png").resolve()),
        },
    }
    scene_json = target_dir / "blender_scene.json"
    scene_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    command = [
        resolved_blender,
        "--background",
        "--python",
        str(BLENDER_SCRIPT_PATH),
        "--",
        str(scene_json),
    ]
    result = subprocess.run(
        command,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Blender preview export failed.\n"
            f"Command: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    return {
        "scene_json": scene_json,
        "preview": target_dir / "blender_preview.png",
        "actor_mask": target_dir / "blender_actor_mask.png",
        "stdout_log": _write_log(target_dir / "blender_stdout.log", result.stdout),
        "stderr_log": _write_log(target_dir / "blender_stderr.log", result.stderr),
    }


def _write_log(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path
