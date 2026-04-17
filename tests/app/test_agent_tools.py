import base64

from keyframe_studio.agent_tools import execute_agent_tool, list_agent_tools
from keyframe_studio.workspace import create_sample_project


def test_list_agent_tools_exposes_six_tools():
    tools = list_agent_tools()
    names = [tool["name"] for tool in tools]
    assert names == [
        "list_entities",
        "get_entity_details",
        "update_entity",
        "set_actor_pose_preset",
        "unipose_generate_pose",
        "unipose_refine_pose",
        "capture_camera_image",
    ]


def test_update_entity_updates_camera():
    bundle = create_sample_project()
    next_bundle, output = execute_agent_tool(
        "update_entity",
        bundle,
        {"entity_id": "camera_main", "patch": {"focal_length": 50.0}},
    )
    assert next_bundle.keyframe.camera.focal_length == 50.0
    assert output["data"]["focal_length"] == 50.0


def test_update_entity_pose_id_syncs_humanoid_pose():
    bundle = create_sample_project()
    next_bundle, output = execute_agent_tool(
        "update_entity",
        bundle,
        {"entity_id": "actor_main", "patch": {"pose_id": "wave"}},
    )
    assert next_bundle.keyframe.actor.pose_id == "wave"
    assert next_bundle.keyframe.actor.humanoid_pose.preset == "wave"
    assert output["data"]["humanoid_pose"]["preset"] == "wave"


def test_capture_camera_image_returns_preview_base64():
    bundle = create_sample_project()
    _, output = execute_agent_tool(
        "capture_camera_image",
        bundle,
        {
            "position_3d": [0.0, 1.8, 5.2],
            "look_at_3d": [0.0, 1.3, 0.0],
            "focal_length": 40.0,
            "width": 512,
            "height": 512,
        },
    )
    assert output["camera"]["focal_length"] == 40.0
    assert base64.b64decode(output["preview_png_base64"])
