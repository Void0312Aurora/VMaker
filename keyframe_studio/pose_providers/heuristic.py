from __future__ import annotations

from ..models import ProjectBundle, Vector3
from ..pose.templates import make_pose_spec
from .base import PoseProviderResult


class HeuristicPoseProvider:
    name = "heuristic"

    PRESET_RULES: list[tuple[str, tuple[str, ...]]] = [
        ("wave", ("wave", "挥手", "招手")),
        (
            "reach_up",
            (
                "raise hand",
                "raise hands",
                "raise the hand",
                "raise the right hand",
                "raise the left hand",
                "raise arm",
                "raise the arm",
                "raise the right arm",
                "raise the left arm",
                "lift hand",
                "lift arm",
                "hands up",
                "hand up",
                "arm up",
                "举手",
                "抬手",
                "抬起右手",
                "抬起左手",
                "伸向上方",
            ),
        ),
        ("seated", ("sit", "seated", "坐", "坐下")),
        ("crouch", ("crouch", "kneel", "squat", "蹲", "跪")),
        ("reach_forward", ("reach", "extend", "touch", "抓", "拿", "伸手", "触碰")),
        ("lean_forward", ("lean", "bend", "俯身", "前倾", "弯腰")),
    ]

    def generate(self, bundle: ProjectBundle, prompt: str, actor_id: str | None = None) -> PoseProviderResult:
        next_bundle = bundle.model_copy(deep=True)
        actor = next_bundle.keyframe.actor
        preset, matched_tokens = self._infer_preset(prompt)
        ik_targets = self._infer_ik_targets(prompt, preset)

        actor.pose_id = preset
        actor.humanoid_pose = make_pose_spec(
            preset,
            source="model",
            provider_name=self.name,
            ik_targets=ik_targets,
        )
        next_bundle.intent.user_notes.append(f"Pose provider `{self.name}` seed: {prompt}")

        summary = (
            f"Provider `{self.name}` mapped prompt to preset `{preset}`"
            + (f" using tokens: {', '.join(matched_tokens)}" if matched_tokens else ".")
        )
        return PoseProviderResult(
            bundle=next_bundle,
            actor_id=actor.actor_id,
            provider=self.name,
            preset=preset,
            matched_tokens=matched_tokens,
            summary=summary,
            metadata={"mode": "heuristic"},
        )

    def refine(self, bundle: ProjectBundle, prompt: str, actor_id: str | None = None) -> PoseProviderResult:
        result = self.generate(bundle, prompt, actor_id)
        result.summary = f"Provider `{self.name}` applied heuristic refine pass from prompt: {prompt}"
        result.metadata["phase"] = "refine"
        return result

    def _infer_preset(self, prompt: str) -> tuple[str, list[str]]:
        lowered = prompt.lower()
        for preset, keywords in self.PRESET_RULES:
            matched = [token for token in keywords if token.lower() in lowered]
            if matched:
                return preset, matched
        return "standing", []

    def _infer_ik_targets(self, prompt: str, preset: str) -> dict[str, Vector3]:
        lowered = prompt.lower()
        targets: dict[str, Vector3] = {}
        if preset in {"reach_forward", "lean_forward"}:
            targets["rightHand"] = (0.92, 1.16, 0.56)
        if preset == "reach_up":
            targets["rightHand"] = (0.22, 2.12, 0.08)
            targets["leftHand"] = (-0.22, 2.08, 0.08)
        if preset == "wave":
            targets["rightHand"] = (0.34, 1.92, -0.02)
        if preset == "crouch":
            targets["leftFoot"] = (-0.26, -0.02, 0.24)
            targets["rightFoot"] = (0.26, -0.02, 0.24)
        if "left hand" in lowered or "左手" in prompt:
            targets.setdefault("leftHand", (-0.82, 1.40, 0.18))
        if "right hand" in lowered or "右手" in prompt:
            targets.setdefault("rightHand", (0.82, 1.40, 0.18))
        return targets
