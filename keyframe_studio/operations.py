from __future__ import annotations

from typing import cast

from .models import EditOperation, ProjectBundle, Vector3
from .pose.templates import make_pose_spec


def apply_edit_operation(bundle: ProjectBundle, operation: EditOperation) -> ProjectBundle:
    next_bundle = bundle.model_copy(deep=True)
    keyframe = next_bundle.keyframe

    if operation.op_type == "move_actor":
        actor = keyframe.actor
        actor.position_3d = _apply_delta(actor.position_3d, operation.params.get("delta_3d"))
        return next_bundle

    if operation.op_type == "set_camera_angle":
        angle = operation.params.get("camera_angle")
        if isinstance(angle, str) and angle in {"eye_level", "low_angle", "high_angle"}:
            keyframe.shot.camera_angle = cast(type(keyframe.shot.camera_angle), angle)
        return next_bundle

    if operation.op_type == "set_camera_shot":
        shot_type = operation.params.get("shot_type")
        if isinstance(shot_type, str) and shot_type in {"wide", "medium", "closeup"}:
            keyframe.shot.shot_type = cast(type(keyframe.shot.shot_type), shot_type)
        return next_bundle

    if operation.op_type == "set_lighting_preset":
        preset = operation.params.get("preset")
        if isinstance(preset, str):
            keyframe.lighting.preset = preset
        return next_bundle

    if operation.op_type == "set_pose":
        pose_id = operation.params.get("pose_id")
        if isinstance(pose_id, str):
            actor = keyframe.actor
            actor.pose_id = pose_id
            actor.humanoid_pose = make_pose_spec(
                pose_id,
                source="manual",
                ik_targets=actor.humanoid_pose.ik_targets,
            )
        return next_bundle

    return next_bundle


def _apply_delta(position: Vector3, delta: object) -> Vector3:
    if not isinstance(delta, list) or len(delta) != 3:
        return position
    return (
        position[0] + float(delta[0]),
        position[1] + float(delta[1]),
        position[2] + float(delta[2]),
    )
