from __future__ import annotations

import base64
import copy
import io
from typing import Any

from .pose.kinematics import populate_joint_positions
from .models import ActorState, CameraSpec, LightingSpec, ProjectBundle, SceneSpec
from .pose_providers import DEFAULT_POSE_PROVIDER, get_pose_provider
from .pose.templates import make_pose_spec
from .render.proxy import ProxyRenderer

ToolOutput = dict[str, Any]


def list_agent_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "list_entities",
            "description": "List the editable entities available in the current single-actor workspace.",
            "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "get_entity_details",
            "description": "Get the detailed parameters for a single entity.",
            "input_schema": {
                "type": "object",
                "properties": {"entity_id": {"type": "string"}},
                "required": ["entity_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "update_entity",
            "description": (
                "Apply a structured patch to an entity and return the updated bundle. "
                "For the actor entity, patchable top-level fields: `position_3d` ([x,y,z]), "
                "`rotation_3d` ([x,y,z] degrees), `pose_id` (string preset name). "
                "To adjust individual joint angles, patch "
                "`humanoid_pose.joint_rotations` with a dict of boneName→[x,y,z] degrees. "
                "Bone names: hips, spine, chest, upperChest, neck, head, "
                "leftShoulder, leftUpperArm, leftLowerArm, leftHand, "
                "rightShoulder, rightUpperArm, rightLowerArm, rightHand, "
                "leftUpperLeg, leftLowerLeg, leftFoot, "
                "rightUpperLeg, rightLowerLeg, rightFoot. "
                "Prefer `set_actor_pose_preset` when switching to a named preset."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "patch": {"type": "object"},
                },
                "required": ["entity_id", "patch"],
                "additionalProperties": False,
            },
        },
        {
            "name": "set_actor_pose_preset",
            "description": (
                "Switch the actor's pose to a named preset. "
                "Available presets: standing, wave, reach_up, reach_forward, lean_forward, seated, crouch."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["standing", "wave", "reach_up", "reach_forward", "lean_forward", "seated", "crouch"],
                    },
                },
                "required": ["preset"],
                "additionalProperties": False,
            },
        },
        {
            "name": "unipose_generate_pose",
            "description": (
                "Generate a new pose for the current actor from a natural-language prompt. "
                "CRITICAL: The prompt MUST be in ENGLISH and use DETAILED, SPECIFIC body motion descriptions. "
                "Good examples: 'A person standing with arms crossed over chest, left leg slightly bent', "
                "'Someone reaching forward with right arm extended, torso leaning 15 degrees'. "
                "Bad examples: 'cool pose', '做一个动作', vague single-word prompts. "
                "When the UniPose runtime is fully configured this accepts any free-form English description. "
                "When the runtime is NOT available (check `unipose_runtime` in the system context), "
                "it falls back to keyword matching — the prompt MUST contain one of these exact "
                "English or Chinese keywords to produce a non-standing result: "
                "wave/挥手/招手, raise hand/举手/抬手/hands up, "
                "sit/seated/坐/坐下, crouch/kneel/squat/蹲/跪, "
                "reach/extend/touch/抓/拿/伸手, lean/bend/俯身/前倾/弯腰. "
                "If none of those keywords are present the pose will NOT change. "
                "In that case use `set_actor_pose_preset` instead. "
                "The tool result includes `runtime_available` (bool) and `pose_changed` (bool) — "
                "always check `pose_changed`; if False the pose was not updated."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "provider": {"type": "string"},
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        },
        {
            "name": "unipose_refine_pose",
            "description": (
                "Refine the current actor pose from a natural-language prompt. "
                "CRITICAL: The prompt MUST be in ENGLISH and use DETAILED, SPECIFIC body motion descriptions. "
                "Good examples: 'Tilt the head slightly to the right, relax the shoulders', "
                "'Bend the elbows more, bring hands closer to face'. "
                "Bad examples: 'make it better', '改一下', vague instructions without specifics. "
                "Same keyword-matching rules and `runtime_available`/`pose_changed` semantics "
                "as `unipose_generate_pose` apply when the UniPose runtime is not configured."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "provider": {"type": "string"},
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        },
        {
            "name": "capture_camera_image",
            "description": "Render a preview image from a chosen camera position without permanently modifying the bundle.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "position_3d": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "look_at_3d": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "focal_length": {"type": "number"},
                    "width": {"type": "integer", "minimum": 256},
                    "height": {"type": "integer", "minimum": 256},
                },
                "required": ["position_3d", "look_at_3d"],
                "additionalProperties": False,
            },
        },
    ]


def execute_agent_tool(tool_name: str, bundle: ProjectBundle, arguments: dict[str, Any]) -> tuple[ProjectBundle, ToolOutput]:
    if tool_name == "list_entities":
        return bundle, _list_entities(bundle)
    if tool_name == "get_entity_details":
        return bundle, _get_entity_details(bundle, arguments["entity_id"])
    if tool_name == "update_entity":
        updated = _update_entity(bundle, arguments["entity_id"], arguments["patch"])
        return updated, _get_entity_details(updated, arguments["entity_id"])
    if tool_name == "set_actor_pose_preset":
        updated = _set_actor_pose_preset(bundle, arguments["preset"])
        return updated, _get_entity_details(updated, updated.keyframe.actor.actor_id)
    if tool_name == "unipose_generate_pose":
        return _run_pose_provider(bundle, arguments["prompt"], arguments.get("provider"), mode="generate")
    if tool_name == "unipose_refine_pose":
        return _run_pose_provider(bundle, arguments["prompt"], arguments.get("provider"), mode="refine")
    if tool_name == "capture_camera_image":
        return bundle, _capture_camera_image(bundle, arguments)
    available = ", ".join(spec["name"] for spec in list_agent_tools())
    raise ValueError(f"Unknown agent tool `{tool_name}`. Available tools: {available}.")


def _list_entities(bundle: ProjectBundle) -> ToolOutput:
    actor = bundle.keyframe.actor
    return {
        "entities": [
            {"id": bundle.scene.id, "type": "scene"},
            {"id": actor.actor_id, "type": "actor"},
            {"id": "camera_main", "type": "camera"},
            {"id": "lighting_main", "type": "lighting"},
        ]
    }


def _get_entity_details(bundle: ProjectBundle, entity_id: str) -> ToolOutput:
    if entity_id == bundle.scene.id:
        return {"entity_id": entity_id, "type": "scene", "data": bundle.scene.model_dump(mode="json")}
    if entity_id == bundle.keyframe.actor.actor_id:
        return {"entity_id": entity_id, "type": "actor", "data": bundle.keyframe.actor.model_dump(mode="json")}
    if entity_id == "camera_main":
        return {"entity_id": entity_id, "type": "camera", "data": bundle.keyframe.camera.model_dump(mode="json")}
    if entity_id == "lighting_main":
        return {"entity_id": entity_id, "type": "lighting", "data": bundle.keyframe.lighting.model_dump(mode="json")}
    raise ValueError(f"Unknown entity `{entity_id}`.")


def _update_entity(bundle: ProjectBundle, entity_id: str, patch: dict[str, Any]) -> ProjectBundle:
    next_bundle = bundle.model_copy(deep=True)

    if entity_id == next_bundle.scene.id:
        merged = _deep_merge(next_bundle.scene.model_dump(mode="json"), patch)
        next_bundle.scene = SceneSpec.model_validate(merged)
        return next_bundle

    if entity_id == next_bundle.keyframe.actor.actor_id:
        merged = _deep_merge(next_bundle.keyframe.actor.model_dump(mode="json"), patch)
        next_bundle.keyframe.actor = ActorState.model_validate(merged)
        actor = next_bundle.keyframe.actor

        pose_id_patched = isinstance(patch.get("pose_id"), str)
        humanoid_pose_patch = patch.get("humanoid_pose") if isinstance(patch.get("humanoid_pose"), dict) else None
        humanoid_preset_patched = isinstance(humanoid_pose_patch.get("preset"), str) if humanoid_pose_patch else False

        if pose_id_patched and not humanoid_pose_patch:
            actor.humanoid_pose = make_pose_spec(
                actor.pose_id,
                source=actor.humanoid_pose.source,
                provider_name=actor.humanoid_pose.provider_name,
                ik_targets=actor.humanoid_pose.ik_targets,
            )
        elif humanoid_preset_patched:
            # Switch to the new preset using its default rotations.
            # Do NOT forward the old joint_rotations — they would override the new
            # preset's defaults and make the change appear to have no effect.
            # Only preserve explicit rotation overrides from the patch itself.
            explicit_rotations: dict[str, Any] | None = (
                humanoid_pose_patch.get("joint_rotations")
                if humanoid_pose_patch
                else None
            )
            actor.pose_id = actor.humanoid_pose.preset
            actor.humanoid_pose = make_pose_spec(
                actor.humanoid_pose.preset,
                source="preset",
                provider_name=None,
                rotations=explicit_rotations if isinstance(explicit_rotations, dict) else None,
                ik_targets=actor.humanoid_pose.ik_targets,
            )
        else:
            actor.humanoid_pose = populate_joint_positions(actor.humanoid_pose)
        return next_bundle

    if entity_id == "camera_main":
        merged = _deep_merge(next_bundle.keyframe.camera.model_dump(mode="json"), patch)
        next_bundle.keyframe.camera = CameraSpec.model_validate(merged)
        return next_bundle

    if entity_id == "lighting_main":
        merged = _deep_merge(next_bundle.keyframe.lighting.model_dump(mode="json"), patch)
        next_bundle.keyframe.lighting = LightingSpec.model_validate(merged)
        return next_bundle

    raise ValueError(f"Unknown entity `{entity_id}`.")


def _set_actor_pose_preset(bundle: ProjectBundle, preset: str) -> ProjectBundle:
    next_bundle = bundle.model_copy(deep=True)
    actor = next_bundle.keyframe.actor
    actor.pose_id = preset
    actor.humanoid_pose = make_pose_spec(
        preset,
        source="preset",
        provider_name=None,
        ik_targets=actor.humanoid_pose.ik_targets,
    )
    return next_bundle


def _run_pose_provider(
    bundle: ProjectBundle,
    prompt: str,
    provider_name: str | None,
    *,
    mode: str,
) -> tuple[ProjectBundle, ToolOutput]:
    provider = get_pose_provider(provider_name or DEFAULT_POSE_PROVIDER)
    result = provider.generate(bundle, prompt) if mode == "generate" else provider.refine(bundle, prompt)

    runtime_available = result.metadata.get("mode") == "runtime"
    is_stub = result.metadata.get("mode") == "stub"
    # Detect a heuristic fallback with no keyword match — preset defaults to
    # "standing" and matched_tokens is empty, meaning nothing actually changed.
    no_keyword_match = is_stub and not result.matched_tokens and result.preset == "standing"
    # Whether the resulting preset differs from the input bundle's current preset.
    original_preset = bundle.keyframe.actor.pose_id
    pose_changed = result.preset != original_preset or bool(result.matched_tokens)

    output: ToolOutput = {
        "actor_id": result.actor_id,
        "provider": result.provider,
        "preset": result.preset,
        "summary": result.summary,
        "matched_tokens": result.matched_tokens,
        "runtime_available": runtime_available,
        "pose_changed": pose_changed,
        "mode": result.metadata.get("mode"),
        "phase": result.metadata.get("phase"),
        "device": str(result.metadata["device"]) if result.metadata.get("device") else None,
        "fallback_provider": result.metadata.get("fallback_provider"),
    }
    if is_stub:
        runtime_error = result.metadata.get("runtime_error")
        if runtime_error and "still loading" in runtime_error:
            output["warning"] = "UniPose model is still loading (takes 2-5 min). Heuristic fallback used for this request — retry after loading completes."
        elif runtime_error:
            output["warning"] = f"UniPose runtime unavailable (heuristic fallback used). Reason: {runtime_error}"
        else:
            output["warning"] = "UniPose runtime is not configured. Heuristic keyword fallback was used."
    if no_keyword_match:
        output["error"] = (
            "No matching keyword found in the prompt — pose was NOT changed. "
            "Use set_actor_pose_preset to switch to a named preset, or retry "
            "unipose_generate_pose with a prompt containing one of the supported keywords: "
            "wave, raise hand, sit, crouch, reach, lean."
        )
    # Only include JSON-serialisable scalar fields — provider metadata may contain
    # numpy arrays from inference.
    return result.bundle, output


def _capture_camera_image(bundle: ProjectBundle, arguments: dict[str, Any]) -> ToolOutput:
    keyframe = copy.deepcopy(bundle.keyframe)
    keyframe.camera = CameraSpec.model_validate(
        {
            "position_3d": arguments["position_3d"],
            "look_at_3d": arguments["look_at_3d"],
            "focal_length": arguments.get("focal_length", keyframe.camera.focal_length),
        }
    )
    renderer = ProxyRenderer(
        width=int(arguments.get("width", 1024)),
        height=int(arguments.get("height", 1024)),
    )
    artifacts = renderer.render(keyframe)
    buffer = io.BytesIO()
    artifacts.preview.save(buffer, format="PNG")
    return {
        "camera": keyframe.camera.model_dump(mode="json"),
        "preview_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
