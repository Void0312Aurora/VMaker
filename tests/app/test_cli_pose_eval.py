import json
from pathlib import Path

import numpy as np

from keyframe_studio.app.cli import main
from keyframe_studio.pose_providers.base import PoseProviderResult
from keyframe_studio.workspace import create_sample_project, save_project_bundle


class _FakeProvider:
    name = "unipose"

    def generate(self, bundle, prompt):
        next_bundle = bundle.model_copy(deep=True)
        actor = next_bundle.keyframe.actor
        return PoseProviderResult(
            bundle=next_bundle,
            actor_id=actor.actor_id,
            provider=self.name,
            preset=actor.pose_id,
            summary="fake runtime",
            metadata={
                "mode": "runtime",
                "phase": "generate",
                "runtime_prompt": prompt,
                "provider_joint_positions_3d": actor.humanoid_pose.joint_positions_3d,
                "provider_joint_positions_3d_raw": actor.humanoid_pose.joint_positions_3d,
                "provider_body_pose_axis_angle": [[0.0, 0.0, 0.0] for _ in range(22)],
                "provider_body_pose_axis_angle_normalized": [[0.0, 0.0, 0.0] for _ in range(22)],
            },
        )

    def refine(self, bundle, prompt):
        return self.generate(bundle, prompt)


def test_pose_eval_writes_provider_artifacts(tmp_path, monkeypatch, capsys):
    project_dir = tmp_path / "sample"
    save_project_bundle(create_sample_project(), project_dir)

    monkeypatch.setattr("keyframe_studio.app.cli.get_pose_provider", lambda name: _FakeProvider())

    output_dir = tmp_path / "pose_eval"
    exit_code = main(
        [
            "pose-eval",
            str(project_dir / "project.yaml"),
            "--provider",
            "unipose",
            "--prompt",
            "Generate pose of the description: a person standing naturally.",
            "--output",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert Path(payload["runtime_dump_path"]).exists()
    assert Path(payload["axis_angle_path"]).exists()
    assert Path(payload["axis_angle_normalized_path"]).exists()
    assert payload["provider_view_paths"]
    assert payload["provider_raw_view_paths"]
    assert Path(payload["provider_view_paths"]["front"]).exists()
    assert Path(payload["provider_raw_view_paths"]["front"]).exists()

    runtime_payload = json.loads(Path(payload["runtime_dump_path"]).read_text(encoding="utf-8"))
    assert runtime_payload["mode"] == "runtime"
    axis_angles = np.load(payload["axis_angle_path"])
    assert axis_angles.shape == (22, 3)
