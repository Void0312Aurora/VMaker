from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from ..models import HumanoidPoseSpec, Vector3
from ..pose_providers.unipose_runtime import (
    UNIPOSE_SMPLH_JOINT_ORDER,
    UNIPOSE_TO_CANONICAL,
    build_unipose_rotmat_from_pose_spec,
)

VIEW_SPECS: dict[str, tuple[tuple[int, int], int]] = {
    "front": ((0, 1), 2),
    "side": ((2, 1), 0),
    "top": ((0, 2), 1),
}


@dataclass(slots=True)
class SMPLMesh:
    vertices: np.ndarray
    faces: np.ndarray
    joints: dict[str, Vector3] | None = None


class SMPLMeshUnavailable(RuntimeError):
    pass


def compute_smplh_mesh_from_pose_spec(pose: HumanoidPoseSpec) -> SMPLMesh:
    rotmats = build_unipose_rotmat_from_pose_spec(pose)
    body_pose = np.stack([cv2.Rodrigues(matrix)[0].reshape(3) for matrix in rotmats], axis=0)
    return compute_smplh_mesh_from_body_pose(body_pose)


def compute_smplh_mesh_from_body_pose(body_pose: object) -> SMPLMesh:
    root_dir = _resolve_unipose_root()
    _patch_numpy_legacy_aliases()
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    try:
        from posegpt.utils import BodyModel  # type: ignore
    except ImportError as error:
        raise SMPLMeshUnavailable("Cannot import UniPose BodyModel runtime.") from error

    smplh_path = root_dir / "cache" / "smpl_models" / "smplh" / "SMPLH_NEUTRAL.npz"
    if not smplh_path.exists():
        raise SMPLMeshUnavailable(f"SMPLH model not found at {smplh_path}.")

    pose = _normalize_body_pose(body_pose)
    pose_tensor = torch.from_numpy(pose.reshape(66)).to(torch.float64)
    root_orient = pose_tensor[:3].reshape(1, 3)
    pose_body = pose_tensor[3:66].reshape(1, 63)

    body_model = BodyModel(str(smplh_path), dtype=torch.float64)
    output = body_model.forward(pose_body=pose_body, root_orient=root_orient)
    vertices = output.v[0].detach().cpu().numpy().astype(np.float64)
    faces = np.asarray(body_model.f, dtype=np.int32)
    joints = _extract_canonical_joints(output)

    # Translate mesh and joints so that the lowest point of the feet lies at Y=0 (ground plane).
    # SMPL-H outputs are pelvis-centred so the feet extend into negative Y.
    y_min = float(vertices[:, 1].min())
    if abs(y_min) > 1e-4:
        y_shift = -y_min
        vertices = vertices.copy()
        vertices[:, 1] += y_shift
        if joints:
            joints = {
                name: (pos[0], round(pos[1] + y_shift, 6), pos[2])
                for name, pos in joints.items()
            }

    return SMPLMesh(vertices=vertices, faces=faces, joints=joints)



def _extract_canonical_joints(output: object) -> dict[str, Vector3] | None:
    joint_tensor = getattr(output, 'Jtr', None)
    if joint_tensor is None:
        return None
    joint_array = joint_tensor[0].detach().cpu().numpy().astype(np.float64)
    canonical_joints: dict[str, Vector3] = {}
    for index, smpl_name in enumerate(UNIPOSE_SMPLH_JOINT_ORDER):
        if index >= joint_array.shape[0]:
            break
        canonical_name = UNIPOSE_TO_CANONICAL.get(smpl_name)
        if canonical_name is None:
            continue
        vector = joint_array[index]
        canonical_joints[canonical_name] = (
            round(float(vector[0]), 6),
            round(float(vector[1]), 6),
            round(float(vector[2]), 6),
        )
    return canonical_joints or None



def align_mesh_to_joint_targets(mesh: SMPLMesh, target_joints: dict[str, Vector3]) -> SMPLMesh:
    if not mesh.joints:
        return mesh

    common = [name for name in target_joints.keys() if name in mesh.joints]
    if len(common) < 3:
        return mesh

    source = np.asarray([mesh.joints[name] for name in common], dtype=np.float64)
    target = np.asarray([target_joints[name] for name in common], dtype=np.float64)

    best = None
    best_error = None
    for mirror_x in (False, True):
        source_variant = source.copy()
        if mirror_x:
            source_variant[:, 0] *= -1.0
        scale, rotation, translation = _solve_similarity_transform(source_variant, target)
        aligned = (scale * (source_variant @ rotation.T)) + translation
        error = float(np.mean(np.linalg.norm(aligned - target, axis=1)))
        if best_error is None or error < best_error:
            best_error = error
            best = (mirror_x, scale, rotation, translation)

    if best is None:
        return mesh

    mirror_x, scale, rotation, translation = best
    vertices = mesh.vertices.copy()
    if mirror_x:
        vertices[:, 0] *= -1.0
    aligned_vertices = (scale * (vertices @ rotation.T)) + translation

    aligned_joints: dict[str, Vector3] | None = None
    if mesh.joints:
        joint_names = list(mesh.joints.keys())
        joint_array = np.asarray([mesh.joints[name] for name in joint_names], dtype=np.float64)
        if mirror_x:
            joint_array[:, 0] *= -1.0
        joint_array = (scale * (joint_array @ rotation.T)) + translation
        aligned_joints = {
            name: (round(float(vec[0]), 6), round(float(vec[1]), 6), round(float(vec[2]), 6))
            for name, vec in zip(joint_names, joint_array)
        }

    return SMPLMesh(vertices=aligned_vertices.astype(np.float64), faces=mesh.faces, joints=aligned_joints)


def _solve_similarity_transform(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean

    covariance = (source_centered.T @ target_centered) / max(source.shape[0], 1)
    u, singular_values, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    source_var = float(np.mean(np.sum(source_centered * source_centered, axis=1)))
    scale = float(np.sum(singular_values) / max(source_var, 1e-8))
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def write_mesh_obj(mesh: SMPLMesh, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for vertex in mesh.vertices:
            handle.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
        for face in mesh.faces:
            handle.write(f"f {int(face[0]) + 1} {int(face[1]) + 1} {int(face[2]) + 1}\n")
    return destination


def render_smpl_mesh_views(
    mesh: SMPLMesh,
    output_dir: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
) -> dict[str, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    images = render_smpl_mesh_images(mesh, width=width, height=height)
    paths: dict[str, Path] = {}
    for view_name, image in images.items():
        path = destination / f"{view_name}.png"
        image.save(path)
        paths[view_name] = path
    return paths


def render_smpl_mesh_images(
    mesh: SMPLMesh,
    *,
    width: int = 1024,
    height: int = 1024,
) -> dict[str, Image.Image]:
    return {
        view_name: _render_mesh_view(mesh, axes=axes, depth_axis=depth_axis, width=width, height=height, title=view_name.upper())
        for view_name, (axes, depth_axis) in VIEW_SPECS.items()
    }


def _render_mesh_view(
    mesh: SMPLMesh,
    *,
    axes: tuple[int, int],
    depth_axis: int,
    width: int,
    height: int,
    title: str,
) -> Image.Image:
    image = Image.new("RGB", (width, height), (248, 249, 252))
    draw = ImageDraw.Draw(image)
    margin = 96

    projected = np.stack([
        mesh.vertices[:, axes[0]],
        mesh.vertices[:, axes[1]],
    ], axis=1)
    min_x, min_y = projected.min(axis=0)
    max_x, max_y = projected.max(axis=0)
    span_x = max(max_x - min_x, 1e-5)
    span_y = max(max_y - min_y, 1e-5)
    scale = min((width - margin * 2) / span_x, (height - margin * 2) / span_y)

    normalized = np.empty_like(projected)
    normalized[:, 0] = margin + (projected[:, 0] - min_x) * scale
    normalized[:, 1] = height - margin - (projected[:, 1] - min_y) * scale

    _draw_grid(draw, width=width, height=height, margin=margin)

    depth_values = mesh.vertices[:, depth_axis]
    face_order = np.argsort(np.mean(depth_values[mesh.faces], axis=1))
    view_dir = np.zeros(3, dtype=np.float64)
    view_dir[depth_axis] = 1.0

    for face_idx in face_order:
        face = mesh.faces[face_idx]
        vertex_a = mesh.vertices[face[0]]
        vertex_b = mesh.vertices[face[1]]
        vertex_c = mesh.vertices[face[2]]
        normal = np.cross(vertex_b - vertex_a, vertex_c - vertex_a)
        norm = float(np.linalg.norm(normal))
        if norm > 1e-8:
            normal = normal / norm
        intensity = abs(float(np.dot(normal, view_dir))) if norm > 1e-8 else 0.0
        shade = int(110 + 100 * intensity)
        points = [tuple(normalized[index]) for index in face]
        draw.polygon(points, fill=(shade, shade, shade), outline=(82, 82, 82))

    draw.text((margin, 28), f"{title} MESH", fill=(20, 20, 20))
    return image


def _draw_grid(draw: ImageDraw.ImageDraw, *, width: int, height: int, margin: int) -> None:
    step = max(64, int((width - margin * 2) / 8))
    for x in range(margin, width - margin + 1, step):
        draw.line([(x, margin), (x, height - margin)], fill=(222, 226, 233), width=1)
    for y in range(margin, height - margin + 1, step):
        draw.line([(margin, y), (width - margin, y)], fill=(222, 226, 233), width=1)
    draw.rectangle((margin, margin, width - margin, height - margin), outline=(180, 186, 196), width=2)


def _normalize_body_pose(body_pose: object) -> np.ndarray:
    array = np.asarray(body_pose, dtype=np.float64)
    if array.ndim == 3 and array.shape[0] == 1 and array.shape[1:] == (22, 3):
        array = array[0]
    if array.ndim == 2 and array.shape == (1, 66):
        array = array.reshape(22, 3)
    if array.ndim == 1 and array.size == 66:
        array = array.reshape(22, 3)
    if array.ndim != 2 or array.shape != (22, 3):
        raise ValueError(f"Unsupported body pose shape: {array.shape}")
    return array


def _patch_numpy_legacy_aliases() -> None:
    legacy_aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in legacy_aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def _resolve_unipose_root() -> Path:
    configured = os.getenv("KEYFRAME_STUDIO_UNIPOSE_ROOT")
    if configured:
        path = Path(configured).expanduser().resolve()
        if path.exists():
            return path

    candidate = Path(__file__).resolve().parents[2] / "third_party" / "UniPose"
    if candidate.exists():
        return candidate
    raise SMPLMeshUnavailable("Cannot locate third_party/UniPose for SMPLH mesh rendering.")
