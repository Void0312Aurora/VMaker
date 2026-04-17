from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..models import HumanoidPoseSpec, Vector3
from .templates import JOINT_ORDER


@dataclass(frozen=True, slots=True)
class HumanoidBone:
    id: str
    parent_id: str | None
    offset: Vector3


HUMANOID_BONES: tuple[HumanoidBone, ...] = (
    HumanoidBone("hips", None, (0.0, 1.0, 0.0)),
    HumanoidBone("spine", "hips", (0.0, 0.24, 0.0)),
    HumanoidBone("chest", "spine", (0.0, 0.22, 0.0)),
    HumanoidBone("upperChest", "chest", (0.0, 0.18, 0.0)),
    HumanoidBone("neck", "upperChest", (0.0, 0.14, 0.0)),
    HumanoidBone("head", "neck", (0.0, 0.24, 0.0)),
    HumanoidBone("leftShoulder", "upperChest", (-0.15, 0.04, 0.0)),
    HumanoidBone("leftUpperArm", "leftShoulder", (-0.30, -0.04, 0.0)),
    HumanoidBone("leftLowerArm", "leftUpperArm", (-0.30, 0.0, 0.0)),
    HumanoidBone("leftHand", "leftLowerArm", (-0.18, 0.0, 0.0)),
    HumanoidBone("rightShoulder", "upperChest", (0.15, 0.04, 0.0)),
    HumanoidBone("rightUpperArm", "rightShoulder", (0.30, -0.04, 0.0)),
    HumanoidBone("rightLowerArm", "rightUpperArm", (0.30, 0.0, 0.0)),
    HumanoidBone("rightHand", "rightLowerArm", (0.18, 0.0, 0.0)),
    HumanoidBone("leftUpperLeg", "hips", (-0.12, -0.46, 0.0)),
    HumanoidBone("leftLowerLeg", "leftUpperLeg", (0.0, -0.46, 0.02)),
    HumanoidBone("leftFoot", "leftLowerLeg", (0.0, -0.08, 0.16)),
    HumanoidBone("leftToes", "leftFoot", (0.0, 0.0, 0.18)),
    HumanoidBone("rightUpperLeg", "hips", (0.12, -0.46, 0.0)),
    HumanoidBone("rightLowerLeg", "rightUpperLeg", (0.0, -0.46, -0.02)),
    HumanoidBone("rightFoot", "rightLowerLeg", (0.0, -0.08, 0.16)),
    HumanoidBone("rightToes", "rightFoot", (0.0, 0.0, 0.18)),
)

HUMANOID_BONE_MAP: dict[str, HumanoidBone] = {bone.id: bone for bone in HUMANOID_BONES}

SKELETON_EDGES: tuple[tuple[str, str], ...] = tuple(
    (bone.parent_id, bone.id) for bone in HUMANOID_BONES if bone.parent_id is not None
)


def compute_joint_positions(pose: HumanoidPoseSpec) -> dict[str, Vector3]:
    local_rotations = {
        joint_id: _rotation_matrix_xyz_degrees(pose.joint_rotations.get(joint_id, (0.0, 0.0, 0.0)))
        for joint_id in JOINT_ORDER
    }

    world_rotations: dict[str, np.ndarray] = {}
    world_positions: dict[str, np.ndarray] = {}

    for bone in HUMANOID_BONES:
        parent_rotation = world_rotations.get(bone.parent_id, np.eye(3, dtype=np.float64))
        local_rotation = local_rotations[bone.id]
        world_rotation = parent_rotation @ local_rotation
        if bone.parent_id is None:
            world_position = np.asarray(bone.offset, dtype=np.float64)
        else:
            parent_position = world_positions[bone.parent_id]
            world_position = parent_position + parent_rotation @ np.asarray(bone.offset, dtype=np.float64)
        world_rotations[bone.id] = world_rotation
        world_positions[bone.id] = world_position

    return {joint_id: _round_vector(world_positions[joint_id]) for joint_id in JOINT_ORDER}


def populate_joint_positions(pose: HumanoidPoseSpec) -> HumanoidPoseSpec:
    return pose.model_copy(update={"joint_positions_3d": compute_joint_positions(pose)})


def _rotation_matrix_xyz_degrees(rotation: Vector3) -> np.ndarray:
    x_deg, y_deg, z_deg = rotation
    x = math.radians(x_deg)
    y = math.radians(y_deg)
    z = math.radians(z_deg)

    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(x), -math.sin(x)],
            [0.0, math.sin(x), math.cos(x)],
        ],
        dtype=np.float64,
    )
    ry = np.array(
        [
            [math.cos(y), 0.0, math.sin(y)],
            [0.0, 1.0, 0.0],
            [-math.sin(y), 0.0, math.cos(y)],
        ],
        dtype=np.float64,
    )
    rz = np.array(
        [
            [math.cos(z), -math.sin(z), 0.0],
            [math.sin(z), math.cos(z), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return rx @ ry @ rz


def _round_vector(vector: np.ndarray) -> Vector3:
    return (
        round(float(vector[0]), 6),
        round(float(vector[1]), 6),
        round(float(vector[2]), 6),
    )
