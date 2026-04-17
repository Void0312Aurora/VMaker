from keyframe_studio.models import KeyframeSpec
from keyframe_studio.workspace import create_sample_project, load_model, save_project_bundle


def test_sample_project_roundtrip(tmp_path):
    bundle = create_sample_project()
    paths = save_project_bundle(bundle, tmp_path)

    assert paths["project"].exists()
    assert paths["keyframe"].exists()

    loaded = load_model(paths["keyframe"], KeyframeSpec)
    assert loaded.id == bundle.keyframe.id
    assert loaded.actor.actor_id == "actor_main"
    assert loaded.actor.humanoid_pose.preset == "reach_up"
    assert len(loaded.actor.humanoid_pose.joint_positions_3d) == 22
    project = load_model(paths["project"], type(bundle))
    assert project.scene.actor.proxy_type == "rigged_humanoid"
    assert project.scene.actor.asset_uri is None
