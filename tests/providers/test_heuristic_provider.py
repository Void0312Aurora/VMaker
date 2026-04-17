from keyframe_studio.pose_providers.heuristic import HeuristicPoseProvider
from keyframe_studio.workspace import create_sample_project


def test_heuristic_provider_matches_raise_right_hand_phrase():
    bundle = create_sample_project()
    provider = HeuristicPoseProvider()
    result = provider.generate(bundle, "raise the right hand")
    assert result.preset == "reach_up"
    assert "raise the right hand" in result.matched_tokens

