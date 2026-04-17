from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


Vector2 = tuple[float, float]
Vector3 = tuple[float, float, float]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class CreativeIntent(StrictModel):
    narrative_goal: str
    emotional_tone: str = "neutral"
    style_keywords: list[str] = Field(default_factory=list)
    user_notes: list[str] = Field(default_factory=list)


class SceneActor(StrictModel):
    id: str
    role: str = "protagonist"
    proxy_type: Literal["rigged_humanoid"] = "rigged_humanoid"
    rig_profile: Literal["humanoid_v1", "vrm_humanoid"] = "humanoid_v1"
    asset_format: Literal["vrm", "glb", "gltf"] | None = None
    asset_uri: str | None = None


class EnvironmentSpec(StrictModel):
    location_type: Literal["indoor", "outdoor"] = "indoor"
    time_of_day: Literal["day", "dusk", "night"] = "day"


class SceneSpec(StrictModel):
    id: str
    template: str = "single_actor_pose_studio"
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    actor: SceneActor


class ShotSpec(StrictModel):
    shot_type: Literal["wide", "medium", "closeup"] = "medium"
    camera_angle: Literal["eye_level", "low_angle", "high_angle"] = "eye_level"


class CameraSpec(StrictModel):
    position_3d: Vector3 = (0.0, 1.6, 5.0)
    look_at_3d: Vector3 = (0.0, 1.2, 0.0)
    focal_length: float = 35.0


class HumanoidPoseSpec(StrictModel):
    rig_type: Literal["humanoid_v1"] = "humanoid_v1"
    source: Literal["preset", "manual", "model", "ik"] = "preset"
    provider_name: str | None = None
    preset: str = "standing"
    root_normalized: bool = False
    root_orientation_3d: Vector3 = (0.0, 0.0, 0.0)
    joint_rotations: dict[str, Vector3] = Field(default_factory=dict)
    joint_positions_3d: dict[str, Vector3] = Field(default_factory=dict)
    ik_targets: dict[str, Vector3] = Field(default_factory=dict)


class ActorState(StrictModel):
    actor_id: str
    position_3d: Vector3 = (0.0, 0.0, 0.0)
    rotation_3d: Vector3 = (0.0, 0.0, 0.0)
    scale_3d: Vector3 = (1.0, 1.0, 1.0)
    pose_id: str = "standing"
    humanoid_pose: HumanoidPoseSpec = Field(default_factory=HumanoidPoseSpec)


class LightingSpec(StrictModel):
    preset: str = "neutral"
    key_light_direction: str = "front_left"


class ProxyOutputs(StrictModel):
    pose_map: str = "pose.png"
    layout_map: str = "layout.png"
    depth_map: str = "depth.png"
    preview_image: str = "preview.png"
    actor_mask: str = "actor_mask.png"
    ground_mask: str = "ground_mask.png"
    background_mask: str = "background_mask.png"


class KeyframeSpec(StrictModel):
    id: str
    scene_id: str
    shot: ShotSpec = Field(default_factory=ShotSpec)
    camera: CameraSpec = Field(default_factory=CameraSpec)
    actor: ActorState
    lighting: LightingSpec = Field(default_factory=LightingSpec)
    focal_point_2d: Vector2 = (0.5, 0.5)
    proxy_outputs: ProxyOutputs = Field(default_factory=ProxyOutputs)


class EditOperation(StrictModel):
    id: str
    source: Literal["user", "model"] = "user"
    op_type: str
    target_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class ValidationIssue(StrictModel):
    id: str
    type: Literal["pose", "camera", "exportability"]
    level: Literal["info", "warning", "error"]
    message: str
    suggested_fix: str = ""


class ValidationReport(StrictModel):
    score: float
    issues: list[ValidationIssue] = Field(default_factory=list)


class ProjectBundle(StrictModel):
    intent: CreativeIntent
    scene: SceneSpec
    keyframe: KeyframeSpec
