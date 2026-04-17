from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .kinematics import SKELETON_EDGES
from ..models import Vector2, Vector3


VIEW_SPECS: dict[str, tuple[int, int]] = {
    "front": (0, 1),
    "side": (2, 1),
    "top": (0, 2),
}


def render_pose_views(
    joint_positions: dict[str, Vector3],
    output_dir: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
) -> dict[str, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for view_name, axes in VIEW_SPECS.items():
        path = destination / f"{view_name}.png"
        image = _render_view(joint_positions, axes=axes, width=width, height=height, title=view_name.upper())
        image.save(path)
        paths[view_name] = path
    return paths


def _render_view(
    joint_positions: dict[str, Vector3],
    *,
    axes: tuple[int, int],
    width: int,
    height: int,
    title: str,
) -> Image.Image:
    image = Image.new("RGB", (width, height), (248, 249, 252))
    draw = ImageDraw.Draw(image)
    margin = 96

    points_2d = {joint_id: _project(position, axes=axes) for joint_id, position in joint_positions.items()}
    min_x = min(point[0] for point in points_2d.values())
    max_x = max(point[0] for point in points_2d.values())
    min_y = min(point[1] for point in points_2d.values())
    max_y = max(point[1] for point in points_2d.values())

    span_x = max(max_x - min_x, 1e-5)
    span_y = max(max_y - min_y, 1e-5)
    scale = min((width - margin * 2) / span_x, (height - margin * 2) / span_y)

    normalized = {
        joint_id: (
            margin + (point[0] - min_x) * scale,
            height - margin - (point[1] - min_y) * scale,
        )
        for joint_id, point in points_2d.items()
    }

    _draw_grid(draw, width=width, height=height, margin=margin)

    for start, end in SKELETON_EDGES:
        start_point = normalized.get(start)
        end_point = normalized.get(end)
        if start_point is None or end_point is None:
            continue
        draw.line([start_point, end_point], fill=(35, 44, 68), width=10)

    for joint_id, point in normalized.items():
        radius = 8 if joint_id in {"head", "hips", "leftHand", "rightHand", "leftFoot", "rightFoot"} else 6
        draw.ellipse(
            [point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius],
            fill=(63, 131, 248),
            outline=(10, 20, 30),
            width=2,
        )

    draw.text((margin, 28), f"{title} VIEW", fill=(20, 20, 20))
    return image


def _draw_grid(draw: ImageDraw.ImageDraw, *, width: int, height: int, margin: int) -> None:
    step = max(64, int((width - margin * 2) / 8))
    for x in range(margin, width - margin + 1, step):
        draw.line([(x, margin), (x, height - margin)], fill=(222, 226, 233), width=1)
    for y in range(margin, height - margin + 1, step):
        draw.line([(margin, y), (width - margin, y)], fill=(222, 226, 233), width=1)
    draw.rectangle((margin, margin, width - margin, height - margin), outline=(180, 186, 196), width=2)


def _project(position: Vector3, *, axes: tuple[int, int]) -> Vector2:
    x_axis, y_axis = axes
    values = [float(position[0]), float(position[1]), float(position[2])]
    return (values[x_axis], values[y_axis])
