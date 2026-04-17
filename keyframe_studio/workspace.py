from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

from .models import (
    ActorState,
    CameraSpec,
    CreativeIntent,
    KeyframeSpec,
    LightingSpec,
    ProjectBundle,
    ProxyOutputs,
    SceneActor,
    SceneSpec,
    ShotSpec,
)
from .pose.templates import make_pose_spec

ModelT = TypeVar("ModelT", bound=BaseModel)


def save_model(model: BaseModel, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(model.model_dump(mode="json"), handle, sort_keys=False, allow_unicode=True)
    return target


def load_model(path: str | Path, model_cls: type[ModelT]) -> ModelT:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return model_cls.model_validate(payload)


def create_sample_project() -> ProjectBundle:
    intent = CreativeIntent(
        narrative_goal="初始场景：单人物站在空旷地面上，后续通过受控渲染变成草地与天空场景。",
        emotional_tone="calm",
        style_keywords=["single_character", "outdoor_base_scene", "controlled_rendering"],
        user_notes=["当前阶段先实现人物、地面、背景三层控制通道。"],
    )
    scene = SceneSpec(
        id="scene_single_actor",
        template="initial_outdoor_base_scene",
        environment={
            "location_type": "outdoor",
            "time_of_day": "day",
        },
        actor=SceneActor(
            id="actor_main",
            role="protagonist",
            asset_format=None,
            asset_uri=None,
        ),
    )
    keyframe = KeyframeSpec(
        id="kf_single_actor",
        scene_id=scene.id,
        shot=ShotSpec(
            shot_type="wide",
            camera_angle="eye_level",
        ),
        camera=CameraSpec(
            position_3d=(0.0, 1.65, 5.4),
            look_at_3d=(0.0, 1.28, 0.0),
            focal_length=36.0,
        ),
        actor=ActorState(
            actor_id="actor_main",
            position_3d=(0.0, 0.0, 0.0),
            rotation_3d=(0.0, 0.0, 0.0),
            pose_id="reach_up",
            humanoid_pose=make_pose_spec(
                "reach_up",
                source="preset",
            ),
        ),
        lighting=LightingSpec(preset="outdoor_daylight", key_light_direction="front"),
        proxy_outputs=ProxyOutputs(),
    )
    return ProjectBundle(intent=intent, scene=scene, keyframe=keyframe)


def save_project_bundle(bundle: ProjectBundle, output_dir: str | Path) -> dict[str, Path]:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    return {
        "intent": save_model(bundle.intent, base / "intent.yaml"),
        "scene": save_model(bundle.scene, base / "scene.yaml"),
        "keyframe": save_model(bundle.keyframe, base / "keyframe.yaml"),
        "project": save_model(bundle, base / "project.yaml"),
    }
