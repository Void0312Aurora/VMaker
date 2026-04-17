from __future__ import annotations

import math
from dataclasses import dataclass

from ..models import Vector3


@dataclass(frozen=True)
class ProjectedPoint:
    x: float
    y: float
    depth: float
    visible: bool


def _sub(a: Vector3, b: Vector3) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(a, a))


def _normalize(a: tuple[float, float, float]) -> tuple[float, float, float]:
    length = max(_norm(a), 1e-6)
    return (a[0] / length, a[1] / length, a[2] / length)


class CameraProjector:
    def __init__(self, camera_position: Vector3, look_at: Vector3, focal_length: float) -> None:
        self.camera_position = camera_position
        self.look_at = look_at
        self.focal_length = focal_length
        forward = _normalize(_sub(look_at, camera_position))
        up_guess = (0.0, 1.0, 0.0)
        if abs(_dot(forward, up_guess)) > 0.98:
            up_guess = (0.0, 0.0, 1.0)
        right = _normalize(_cross(forward, up_guess))
        up = _normalize(_cross(right, forward))
        self.forward = forward
        self.right = right
        self.up = up

    def project(self, point: Vector3, width: int, height: int) -> ProjectedPoint:
        relative = _sub(point, self.camera_position)
        x_cam = _dot(relative, self.right)
        y_cam = _dot(relative, self.up)
        z_cam = _dot(relative, self.forward)
        if z_cam <= 0.05:
            return ProjectedPoint(0.0, 0.0, z_cam, False)
        focal_px = max(self.focal_length, 1.0) * 12.0
        screen_x = width / 2 + (x_cam / z_cam) * focal_px
        screen_y = height / 2 - (y_cam / z_cam) * focal_px
        visible = 0 <= screen_x <= width and 0 <= screen_y <= height
        return ProjectedPoint(screen_x, screen_y, z_cam, visible)
