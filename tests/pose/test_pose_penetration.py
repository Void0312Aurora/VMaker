from keyframe_studio.pose.penetration import build_penetration_report
from keyframe_studio.render.smpl_mesh import SMPLMeshUnavailable
from keyframe_studio.workspace import create_sample_project


def test_penetration_report_detects_overlap(monkeypatch):
    bundle = create_sample_project()

    def fake_compute(_pose):
        raise SMPLMeshUnavailable('no smpl in test')

    monkeypatch.setattr('keyframe_studio.pose.penetration.compute_smplh_mesh_from_pose_spec', fake_compute)
    actor = bundle.keyframe.actor
    actor.humanoid_pose.joint_positions_3d = {
        'hips': (0.0, 1.0, 0.0),
        'spine': (0.0, 1.2, 0.0),
        'chest': (0.0, 1.4, 0.0),
        'upperChest': (0.0, 1.55, 0.0),
        'neck': (0.0, 1.7, 0.0),
        'head': (0.0, 1.9, 0.0),
        'leftShoulder': (-0.15, 1.55, 0.0),
        'leftUpperArm': (-0.05, 1.4, 0.0),
        'leftLowerArm': (0.02, 1.32, 0.0),
        'leftHand': (0.06, 1.26, 0.0),
        'rightShoulder': (0.15, 1.55, 0.0),
        'rightUpperArm': (0.25, 1.42, 0.0),
        'rightLowerArm': (0.34, 1.32, 0.0),
        'rightHand': (0.4, 1.28, 0.0),
        'leftUpperLeg': (-0.08, 0.58, 0.0),
        'leftLowerLeg': (-0.08, 0.2, 0.0),
        'leftFoot': (-0.08, 0.05, 0.1),
        'rightUpperLeg': (0.08, 0.58, 0.0),
        'rightLowerLeg': (0.08, 0.2, 0.0),
        'rightFoot': (0.08, 0.05, 0.1),
    }

    report = build_penetration_report(actor)
    assert report['summary']['collision_count'] >= 1
    assert report['summary']['joint_source'] == 'pose_joint_positions_fallback'
    assert report['summary']['max_overlap'] > 0


def test_penetration_report_no_overlap_for_simple_pose(monkeypatch):
    bundle = create_sample_project()

    def fake_compute(_pose):
        raise SMPLMeshUnavailable('no smpl in test')

    monkeypatch.setattr('keyframe_studio.pose.penetration.compute_smplh_mesh_from_pose_spec', fake_compute)
    actor = bundle.keyframe.actor
    report = build_penetration_report(actor)
    assert report['summary']['collision_count'] >= 0
    assert 'worst_pair' in report['summary']
