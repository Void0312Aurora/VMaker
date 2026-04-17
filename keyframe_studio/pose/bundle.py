from __future__ import annotations

from ..models import (
    EnvironmentSpec,
    ProjectBundle,
    SceneSpec,
)


def normalize_pose_only_bundle(bundle: ProjectBundle) -> ProjectBundle:
    """Ensure bundle is normalized for single-actor pose generation."""
    next_bundle = bundle.model_copy(deep=True)

    next_bundle.intent.narrative_goal = "单人物 pose 关键帧。当前阶段只生成和编辑人物姿态。"
    next_bundle.scene = SceneSpec(
        id="scene_single_actor_pose",
        template="single_actor_pose_only",
        environment=EnvironmentSpec(location_type="indoor", time_of_day="day"),
        actor=next_bundle.scene.actor,
    )
    next_bundle.keyframe.scene_id = next_bundle.scene.id

    return next_bundle
