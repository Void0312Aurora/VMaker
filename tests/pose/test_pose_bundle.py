from keyframe_studio.pose.bundle import normalize_pose_only_bundle
from keyframe_studio.workspace import create_sample_project


def test_normalize_pose_only_bundle():
    bundle = create_sample_project()
    normalized = normalize_pose_only_bundle(bundle)
    assert normalized.scene.template == "single_actor_pose_only"
    assert normalized.keyframe.scene_id == normalized.scene.id
    assert normalized.keyframe.actor.actor_id == "actor_main"


def test_normalize_pose_only_bundle_preserves_actor():
    bundle = create_sample_project()
    bundle.keyframe.actor.pose_id = "wave"
    normalized = normalize_pose_only_bundle(bundle)
    assert normalized.keyframe.actor.pose_id == "wave"
