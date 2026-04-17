from keyframe_studio.pose.diagnostics import build_pose_alignment_report
from keyframe_studio.workspace import create_sample_project
from keyframe_studio.render.smpl_mesh import SMPLMesh


def test_build_pose_alignment_report(monkeypatch):
    bundle = create_sample_project()

    def fake_compute(_pose):
        return SMPLMesh(
            vertices=__import__('numpy').array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0]]),
            faces=__import__('numpy').array([[0, 1, 2]]),
            joints={
                'hips': (0.0, 0.9, 0.0),
                'head': (0.0, 1.8, 0.0),
                'leftFoot': (-0.1, 0.0, 0.1),
            },
        )

    monkeypatch.setattr('keyframe_studio.pose.diagnostics.compute_smplh_mesh_from_pose_spec', fake_compute)
    monkeypatch.setattr('keyframe_studio.pose.diagnostics.align_mesh_to_joint_targets', lambda mesh, _: mesh)

    report = build_pose_alignment_report(bundle.keyframe.actor)
    assert 'raw_error_summary' in report
    assert 'aligned_error_summary' in report
    assert 'target_joint_positions' in report
    assert report['raw_error_summary']['count'] >= 1
    assert 'hips' in report['raw_joint_errors']
