from __future__ import annotations

from ..models import HumanoidPoseSpec, Vector3

JOINT_ORDER: tuple[str, ...] = (
    "hips",
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",
    "leftShoulder",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightShoulder",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "leftToes",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "rightToes",
)

POSE_ROTATIONS: dict[str, dict[str, Vector3]] = {
    "standing": {},
    "lean_forward": {
        "spine": (-14.0, 0.0, 0.0),
        "chest": (-10.0, 0.0, 0.0),
        "upperChest": (-8.0, 0.0, 0.0),
        "neck": (10.0, 0.0, 0.0),
        "head": (8.0, 0.0, 0.0),
        "leftUpperArm": (-12.0, 0.0, 14.0),
        "leftLowerArm": (-8.0, 0.0, 8.0),
        "rightUpperArm": (-24.0, 0.0, -20.0),
        "rightLowerArm": (-12.0, 0.0, -8.0),
        "leftUpperLeg": (8.0, 0.0, 4.0),
        "rightUpperLeg": (4.0, 0.0, -6.0),
        "leftLowerLeg": (6.0, 0.0, 0.0),
        "rightLowerLeg": (6.0, 0.0, 0.0),
    },
    "seated": {
        "spine": (-8.0, 0.0, 0.0),
        "chest": (6.0, 0.0, 0.0),
        "upperChest": (4.0, 0.0, 0.0),
        "leftUpperLeg": (88.0, 0.0, 0.0),
        "rightUpperLeg": (88.0, 0.0, 0.0),
        "leftLowerLeg": (-92.0, 0.0, 0.0),
        "rightLowerLeg": (-92.0, 0.0, 0.0),
        "leftFoot": (18.0, 0.0, 0.0),
        "rightFoot": (18.0, 0.0, 0.0),
    },
    "reach_forward": {
        "spine": (-6.0, 0.0, 0.0),
        "chest": (-4.0, 0.0, 0.0),
        "leftUpperArm": (-14.0, -4.0, 28.0),
        "leftLowerArm": (-12.0, 0.0, 10.0),
        "rightUpperArm": (-34.0, 8.0, -8.0),
        "rightLowerArm": (-18.0, 0.0, -6.0),
    },
    "reach_up": {
        "spine": (-4.0, 0.0, 0.0),
        "chest": (-6.0, 0.0, 0.0),
        "neck": (6.0, 0.0, 0.0),
        "head": (8.0, 0.0, 0.0),
        "leftUpperArm": (0.0, 0.0, -62.0),
        "leftLowerArm": (0.0, 0.0, -18.0),
        "rightUpperArm": (0.0, 0.0, 62.0),
        "rightLowerArm": (0.0, 0.0, 18.0),
    },
    "wave": {
        "rightUpperArm": (-102.0, 0.0, -18.0),
        "rightLowerArm": (-34.0, 0.0, -18.0),
        "leftUpperArm": (-6.0, 0.0, 8.0),
        "leftLowerArm": (-6.0, 0.0, 4.0),
        "neck": (6.0, 10.0, 0.0),
        "head": (8.0, 12.0, 0.0),
    },
    "crouch": {
        "spine": (14.0, 0.0, 0.0),
        "chest": (8.0, 0.0, 0.0),
        "leftUpperLeg": (58.0, 0.0, 0.0),
        "rightUpperLeg": (58.0, 0.0, 0.0),
        "leftLowerLeg": (-84.0, 0.0, 0.0),
        "rightLowerLeg": (-84.0, 0.0, 0.0),
        "leftFoot": (24.0, 0.0, 0.0),
        "rightFoot": (24.0, 0.0, 0.0),
        "leftUpperArm": (18.0, 0.0, 12.0),
        "rightUpperArm": (18.0, 0.0, -12.0),
    },
}

POSE_JOINT_POSITIONS: dict[str, dict[str, Vector3]] = {
    "standing": {
        "hips": (0.0, 1.0, 0.0),
        "spine": (0.0, 1.24, 0.0),
        "chest": (0.0, 1.46, 0.0),
        "upperChest": (0.0, 1.64, 0.0),
        "neck": (0.0, 1.78, 0.0),
        "head": (0.0, 2.02, 0.0),
        "leftFoot": (-0.12, 0.0, 0.18),
        "rightFoot": (0.12, 0.0, 0.14),
    },
}


def make_pose_spec(
    preset: str,
    *,
    source: str = "preset",
    provider_name: str | None = None,
    root_normalized: bool = False,
    root_orientation_3d: Vector3 = (0.0, 0.0, 0.0),
    rotations: dict[str, Vector3] | None = None,
    positions: dict[str, Vector3] | None = None,
    ik_targets: dict[str, Vector3] | None = None,
) -> HumanoidPoseSpec:
    preset_name = preset if preset in POSE_ROTATIONS else "standing"
    joint_rotations = {**POSE_ROTATIONS.get(preset_name, {}), **(rotations or {})}
    if positions is None:
        # Lazy import to break the pose_templates <-> humanoid_kinematics circular dependency.
        from .kinematics import compute_joint_positions  # noqa: PLC0415
        _tmp = HumanoidPoseSpec(joint_rotations=joint_rotations)
        positions = compute_joint_positions(_tmp)
    return HumanoidPoseSpec(
        source=source,
        provider_name=provider_name,
        preset=preset_name,
        root_normalized=root_normalized,
        root_orientation_3d=root_orientation_3d,
        joint_rotations=joint_rotations,
        joint_positions_3d=positions,
        ik_targets=ik_targets or {},
    )
