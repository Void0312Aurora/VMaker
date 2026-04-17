from __future__ import annotations

import math

from .geometry import CameraProjector
from ..models import KeyframeSpec, ValidationIssue, ValidationReport
from ..pose.penetration import build_penetration_report


class KeyframeValidator:
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height

    def validate(self, keyframe: KeyframeSpec) -> ValidationReport:
        projector = CameraProjector(
            keyframe.camera.position_3d,
            keyframe.camera.look_at_3d,
            keyframe.camera.focal_length,
        )
        issues: list[ValidationIssue] = []

        actor = keyframe.actor
        p = projector.project(actor.position_3d, self.width, self.height)

        if not p.visible:
            issues.append(
                ValidationIssue(
                    id="actor_out_of_frame",
                    type="camera",
                    level="error",
                    message="Actor is outside the current frame.",
                    suggested_fix="Move the actor or adjust the camera.",
                )
            )

        focus_dx = p.x - keyframe.focal_point_2d[0] * self.width
        focus_dy = p.y - keyframe.focal_point_2d[1] * self.height
        if math.hypot(focus_dx, focus_dy) > min(self.width, self.height) * 0.18:
            issues.append(
                ValidationIssue(
                    id="actor_off_center",
                    type="camera",
                    level="warning",
                    message="Actor is far from the intended focal point.",
                    suggested_fix="Adjust actor placement or move the focal point.",
                )
            )

        if not actor.humanoid_pose.joint_positions_3d:
            issues.append(
                ValidationIssue(
                    id="missing_joint_positions",
                    type="pose",
                    level="warning",
                    message="Pose has no computed joint positions.",
                    suggested_fix="Generate or compute joint positions for the pose.",
                )
            )

        try:
            penetration = build_penetration_report(actor)
        except Exception:
            penetration = None
        if penetration is not None:
            summary = penetration["summary"]
            collision_count = int(summary.get("collision_count", 0))
            max_overlap = float(summary.get("max_overlap", 0.0))
            worst_pair = summary.get("worst_pair")
            if collision_count > 0:
                pair_label = "unknown"
                if isinstance(worst_pair, dict) and isinstance(worst_pair.get("pair"), list):
                    pair_label = " / ".join(str(item) for item in worst_pair["pair"])
                level = "error" if max_overlap >= 0.08 else "warning"
                issues.append(
                    ValidationIssue(
                        id="pose_self_penetration",
                        type="pose",
                        level=level,
                        message=f"Approximate body self-penetration detected ({collision_count} overlaps, worst pair: {pair_label}, depth={max_overlap:.3f}).",
                        suggested_fix="Constrain arm-leg and arm-torso clearance, or rerank/refine pose candidates before presenting them.",
                    )
                )

        penalties = {"info": 2.0, "warning": 8.0, "error": 20.0}
        score = max(0.0, 100.0 - sum(penalties[item.level] for item in issues))
        return ValidationReport(score=score, issues=issues)
