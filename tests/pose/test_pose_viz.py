from pathlib import Path

from keyframe_studio.pose.kinematics import compute_joint_positions, populate_joint_positions
from keyframe_studio.pose.templates import make_pose_spec
from keyframe_studio.pose.viz import render_pose_views


def test_compute_joint_positions_returns_all_22_joints():
    pose = make_pose_spec("standing", source="manual", positions={})
    positions = compute_joint_positions(pose)
    assert len(positions) == 22
    assert positions["hips"] == (0.0, 1.0, 0.0)
    # Feet should be at ground level (Y=0) for the standing pose with no rotations.
    assert abs(positions["leftFoot"][1]) < 0.01
    assert positions["head"][1] > positions["neck"][1]


def test_populate_joint_positions_fills_pose_spec():
    pose = make_pose_spec(
        "standing",
        source="model",
        rotations={"leftUpperArm": (-45.0, 0.0, 0.0)},
        positions={},
    )
    populated = populate_joint_positions(pose)
    assert len(populated.joint_positions_3d) == 22
    assert populated.joint_positions_3d["leftHand"][1] < populated.joint_positions_3d["leftShoulder"][1]


def test_render_pose_views_writes_three_projection_images(tmp_path: Path):
    pose = populate_joint_positions(make_pose_spec("standing", positions={}))
    paths = render_pose_views(pose.joint_positions_3d, tmp_path)
    assert set(paths) == {"front", "side", "top"}
    for path in paths.values():
        assert path.exists()
        assert path.stat().st_size > 0
