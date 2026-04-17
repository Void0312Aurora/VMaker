from __future__ import annotations

from ..pose.kinematics import populate_joint_positions
from ..models import ProjectBundle
from ..pose.templates import make_pose_spec
from .base import PoseProviderResult
from .heuristic import HeuristicPoseProvider
from .unipose_runtime import (
    UniPoseRuntimeConfig,
    build_unipose_prompt,
    build_unipose_refine_prompt,
    build_unipose_rotmat_from_pose_spec,
    convert_unipose_body_pose_to_rotations,
    extract_unipose_root_orientation_euler_degrees,
    extract_reference_images,
    run_unipose_inference,
)


class UniPoseProvider:
    name = "unipose"

    def __init__(self) -> None:
        self._fallback = HeuristicPoseProvider()

    def generate(self, bundle: ProjectBundle, prompt: str, actor_id: str | None = None) -> PoseProviderResult:
        return self._run(bundle, prompt, phase="generate")

    def refine(self, bundle: ProjectBundle, prompt: str, actor_id: str | None = None) -> PoseProviderResult:
        return self._run(bundle, prompt, phase="refine")

    def _run(self, bundle: ProjectBundle, prompt: str, *, phase: str) -> PoseProviderResult:
        config = UniPoseRuntimeConfig.from_env()
        if config is None or not config.is_ready:
            result = self._fallback.generate(bundle, prompt) if phase == "generate" else self._fallback.refine(bundle, prompt)
            result.provider = self.name
            result.bundle.keyframe.actor.humanoid_pose.provider_name = self.name
            result.summary = (
                "UniPose provider is selected as the primary architecture, "
                "but the local runtime is not configured yet; using heuristic fallback for now."
            )
            result.metadata.update({"mode": "stub", "fallback_provider": self._fallback.name, "phase": phase})
            return result

        next_bundle = bundle.model_copy(deep=True)
        actor = next_bundle.keyframe.actor
        reference_images = extract_reference_images(next_bundle)
        pose_a_rotmat = None
        if phase == "refine":
            runtime_prompt = build_unipose_refine_prompt(prompt, reference_images)
            pose_a_rotmat = build_unipose_rotmat_from_pose_spec(actor.humanoid_pose)
        else:
            runtime_prompt = build_unipose_prompt(prompt, reference_images)
        try:
            response = run_unipose_inference(
                prompt=runtime_prompt,
                config=config,
                image_paths=reference_images,
                pose_a_rotmat=pose_a_rotmat,
            )
        except RuntimeError as exc:
            # Server still loading / unreachable / inference error — degrade gracefully.
            exc_msg = str(exc)
            if "still loading" in exc_msg:
                summary = "UniPose model is still loading (2-5 min on first start); heuristic fallback used for now."
            else:
                summary = "UniPose runtime unavailable; heuristic keyword fallback used."
            result = self._fallback.generate(bundle, prompt) if phase == "generate" else self._fallback.refine(bundle, prompt)
            result.provider = self.name
            result.bundle.keyframe.actor.humanoid_pose.provider_name = self.name
            result.summary = summary
            result.metadata.update({"mode": "stub", "fallback_provider": self._fallback.name, "phase": phase, "runtime_error": exc_msg})
            return result
        body_pose_raw = response.get("body_pose_axis_angle")
        body_pose_normalized = response.get("body_pose_axis_angle_normalized", body_pose_raw)
        if body_pose_raw is None:
            raise RuntimeError("UniPose returned no `body_pose_axis_angle` result.")

        root_orientation_3d = extract_unipose_root_orientation_euler_degrees(body_pose_raw)
        joint_rotations = convert_unipose_body_pose_to_rotations(body_pose_normalized, normalize_root=False)
        actor.pose_id = "standing"
        actor.humanoid_pose = make_pose_spec(
            "standing",
            source="model",
            provider_name=self.name,
            root_normalized=True,
            root_orientation_3d=root_orientation_3d,
            rotations=joint_rotations,
        )
        actor.humanoid_pose = populate_joint_positions(actor.humanoid_pose)
        next_bundle.intent.user_notes.append(f"Pose provider `{self.name}` {phase}: {prompt}")

        model_text = response.get("text")
        used_dummy_hmr = bool(response.get("used_dummy_hmr", False))
        used_dummy_body_model = bool(response.get("used_dummy_body_model", False))
        warning_suffix = []
        if used_dummy_hmr:
            warning_suffix.append("dummy HMR")
        if used_dummy_body_model:
            warning_suffix.append("dummy BodyModel")
        summary = (
            f"UniPose {phase} completed via local runtime."
            + (f" Model text: {model_text}" if isinstance(model_text, str) and model_text else "")
            + (
                f" Degraded path: {', '.join(warning_suffix)}."
                if warning_suffix
                else ""
            )
        )
        return PoseProviderResult(
            bundle=next_bundle,
            actor_id=actor.actor_id,
            provider=self.name,
            preset="standing",
            matched_tokens=[],
            summary=summary,
            metadata={
                "mode": "runtime",
                "phase": phase,
                "device": str(response.get("device", config.device)),
                "reference_image_count": len(reference_images),
                "runtime_prompt": runtime_prompt,
                "root_normalized": True,
                "provider_root_orientation_3d": root_orientation_3d,
                "provider_root_orientation_axis_angle": response.get("root_orientation_axis_angle"),
                "used_dummy_hmr": used_dummy_hmr,
                "used_dummy_body_model": used_dummy_body_model,
                "provider_joint_positions_3d": response.get("body_joints_3d_normalized", response.get("body_joints_3d")),
                "provider_joint_positions_3d_raw": response.get("body_joints_3d_raw"),
                "provider_body_pose_axis_angle": response.get("body_pose_axis_angle"),
                "provider_body_pose_axis_angle_normalized": response.get("body_pose_axis_angle_normalized"),
                "runtime_stats": response.get("runtime_stats"),
            },
        )
