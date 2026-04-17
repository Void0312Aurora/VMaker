from pathlib import Path

import numpy as np

from keyframe_studio.render.smpl_mesh import SMPLMesh, render_smpl_mesh_views, write_mesh_obj


def _make_dummy_mesh() -> SMPLMesh:
    vertices = np.array(
        [
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, 1.0, -0.5],
            [-0.5, 1.0, -0.5],
            [-0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 1.0, 0.5],
            [-0.5, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [0, 3, 7], [0, 7, 4],
        ],
        dtype=np.int32,
    )
    return SMPLMesh(vertices=vertices, faces=faces)


def test_render_smpl_mesh_views_writes_all_views(tmp_path):
    mesh = _make_dummy_mesh()
    paths = render_smpl_mesh_views(mesh, tmp_path)
    assert set(paths) == {"front", "side", "top"}
    for path in paths.values():
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0


def test_write_mesh_obj_writes_vertices_and_faces(tmp_path):
    mesh = _make_dummy_mesh()
    path = write_mesh_obj(mesh, tmp_path / "dummy.obj")
    lines = path.read_text(encoding="utf-8").splitlines()
    vertex_lines = [line for line in lines if line.startswith("v ")]
    face_lines = [line for line in lines if line.startswith("f ")]
    assert len(vertex_lines) == 8
    assert len(face_lines) == 12
