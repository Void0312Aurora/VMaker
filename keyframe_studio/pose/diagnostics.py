from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .kinematics import populate_joint_positions
from ..models import ActorState, Vector3
from ..render.smpl_mesh import SMPLMesh, align_mesh_to_joint_targets, compute_smplh_mesh_from_pose_spec


def build_pose_alignment_report(actor: ActorState) -> dict[str, object]:
    pose = actor.humanoid_pose
    if not pose.joint_positions_3d:
        pose = populate_joint_positions(pose)

    target_joints = {name: _round_vector(vec) for name, vec in pose.joint_positions_3d.items()}
    raw_mesh = compute_smplh_mesh_from_pose_spec(pose)
    aligned_mesh = align_mesh_to_joint_targets(raw_mesh, target_joints)

    raw_joint_positions = _normalize_joint_map(raw_mesh.joints)
    aligned_joint_positions = _normalize_joint_map(aligned_mesh.joints)

    raw_joint_errors = _compute_joint_errors(target_joints, raw_joint_positions)
    aligned_joint_errors = _compute_joint_errors(target_joints, aligned_joint_positions)

    report = {
        "actor_id": actor.actor_id,
        "pose_id": actor.pose_id,
        "pose_source": pose.source,
        "pose_provider": pose.provider_name,
        "target_joint_positions": target_joints,
        "raw_mesh_joint_positions": raw_joint_positions,
        "aligned_mesh_joint_positions": aligned_joint_positions,
        "raw_joint_errors": raw_joint_errors,
        "aligned_joint_errors": aligned_joint_errors,
        "raw_error_summary": _summarize_errors(raw_joint_errors),
        "aligned_error_summary": _summarize_errors(aligned_joint_errors),
        "target_bounds": _bounds_from_joint_map(target_joints),
        "raw_mesh_bounds": _bounds_from_vertices(raw_mesh),
        "aligned_mesh_bounds": _bounds_from_vertices(aligned_mesh),
        "target_height": _height_from_joint_map(target_joints),
        "raw_mesh_height": _height_from_vertices(raw_mesh),
        "aligned_mesh_height": _height_from_vertices(aligned_mesh),
    }
    return report


def save_pose_alignment_report(report: dict[str, object], output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def _normalize_joint_map(joints: dict[str, Vector3] | None) -> dict[str, Vector3]:
    if not joints:
        return {}
    return {name: _round_vector(position) for name, position in joints.items()}


def _compute_joint_errors(
    target_joints: dict[str, Vector3],
    other_joints: dict[str, Vector3],
) -> dict[str, dict[str, object]]:
    errors: dict[str, dict[str, object]] = {}
    for name, target in target_joints.items():
        other = other_joints.get(name)
        if other is None:
            errors[name] = {"missing": True}
            continue
        delta = (
            round(other[0] - target[0], 6),
            round(other[1] - target[1], 6),
            round(other[2] - target[2], 6),
        )
        distance = round(math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2), 6)
        errors[name] = {
            "missing": False,
            "target": list(target),
            "actual": list(other),
            "delta": list(delta),
            "distance": distance,
        }
    return errors


def _summarize_errors(errors: dict[str, dict[str, object]]) -> dict[str, object]:
    distances = [float(item["distance"]) for item in errors.values() if not item.get("missing")]
    missing = [name for name, item in errors.items() if item.get("missing")]
    if not distances:
        return {"count": 0, "missing_joints": missing}
    array = np.asarray(distances, dtype=np.float64)
    worst_joint = max(
        ((name, float(item["distance"])) for name, item in errors.items() if not item.get("missing")),
        key=lambda value: value[1],
    )
    return {
        "count": int(array.size),
        "mean_distance": round(float(array.mean()), 6),
        "median_distance": round(float(np.median(array)), 6),
        "max_distance": round(float(array.max()), 6),
        "min_distance": round(float(array.min()), 6),
        "rms_distance": round(float(np.sqrt(np.mean(array ** 2))), 6),
        "missing_joints": missing,
        "worst_joint": {"name": worst_joint[0], "distance": round(worst_joint[1], 6)},
    }


def _bounds_from_joint_map(joints: dict[str, Vector3]) -> dict[str, list[float]]:
    points = np.asarray(list(joints.values()), dtype=np.float64)
    return {
        "min": [round(float(v), 6) for v in points.min(axis=0)],
        "max": [round(float(v), 6) for v in points.max(axis=0)],
    }


def _bounds_from_vertices(mesh: SMPLMesh) -> dict[str, list[float]]:
    return {
        "min": [round(float(v), 6) for v in mesh.vertices.min(axis=0)],
        "max": [round(float(v), 6) for v in mesh.vertices.max(axis=0)],
    }


def _height_from_joint_map(joints: dict[str, Vector3]) -> float:
    ys = [position[1] for position in joints.values()]
    return round(max(ys) - min(ys), 6)


def _height_from_vertices(mesh: SMPLMesh) -> float:
    return round(float(mesh.vertices[:, 1].max() - mesh.vertices[:, 1].min()), 6)


def _round_vector(vector: Vector3) -> Vector3:
    return (
        round(float(vector[0]), 6),
        round(float(vector[1]), 6),
        round(float(vector[2]), 6),
    )
