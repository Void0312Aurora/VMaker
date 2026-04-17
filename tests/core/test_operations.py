from keyframe_studio.models import EditOperation
from keyframe_studio.operations import apply_edit_operation
from keyframe_studio.workspace import create_sample_project


def test_apply_edit_operation_moves_actor():
    bundle = create_sample_project()

    moved = apply_edit_operation(
        bundle,
        EditOperation(
            id="op_move",
            source="model",
            op_type="move_actor",
            target_id="actor_main",
            params={"delta_3d": [0.5, 0.0, 0.0]},
            rationale="shift actor",
        ),
    )
    assert moved.keyframe.actor.position_3d[0] == bundle.keyframe.actor.position_3d[0] + 0.5


def test_apply_edit_operation_sets_camera_angle():
    bundle = create_sample_project()
    updated = apply_edit_operation(
        bundle,
        EditOperation(
            id="op_camera",
            source="user",
            op_type="set_camera_angle",
            target_id="camera_main",
            params={"camera_angle": "low_angle"},
            rationale="lower camera",
        ),
    )
    assert updated.keyframe.shot.camera_angle == "low_angle"


def test_apply_edit_operation_syncs_pose_preset():
    bundle = create_sample_project()
    updated = apply_edit_operation(
        bundle,
        EditOperation(
            id="op_pose",
            source="user",
            op_type="set_pose",
            target_id="actor_main",
            params={"pose_id": "standing"},
            rationale="reset pose",
        ),
    )
    assert updated.keyframe.actor.pose_id == "standing"
    assert updated.keyframe.actor.humanoid_pose.preset == "standing"