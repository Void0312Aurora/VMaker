from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from .geometry import CameraProjector
from ..pose.kinematics import SKELETON_EDGES
from ..models import KeyframeSpec

# OpenPose-compatible colours for the pose map.
# Background is black (0,0,0); each body part uses a distinct hue so that
# ControlNet (control-lora-openposeXL2-rank256) can distinguish limb regions.
_POSE_EDGE_COLORS: dict[tuple[str, str], tuple[int, int, int]] = {
    # Spine / torso – orange/yellow family
    ("hips",       "spine"):             (255, 170,   0),
    ("spine",      "chest"):             (255, 200,   0),
    ("chest",      "upperChest"):        (255, 230,   0),
    ("upperChest", "neck"):             (200, 255,   0),
    ("neck",       "head"):             (150, 255,   0),
    # Right arm – green family
    ("upperChest",    "rightShoulder"):    (  0, 255,   0),
    ("rightShoulder", "rightUpperArm"):   (  0, 210,  50),
    ("rightUpperArm", "rightLowerArm"):   (  0, 165,   0),
    ("rightLowerArm", "rightHand"):       (  0, 110,   0),
    # Left arm – cyan/blue family
    ("upperChest",   "leftShoulder"):     (  0, 100, 255),
    ("leftShoulder", "leftUpperArm"):     (  0, 155, 255),
    ("leftUpperArm", "leftLowerArm"):     (  0, 210, 255),
    ("leftLowerArm", "leftHand"):         (  0, 255, 255),
    # Right leg – red family
    ("hips",           "rightUpperLeg"):   (255,   0,   0),
    ("rightUpperLeg",  "rightLowerLeg"):   (210,   0,  50),
    ("rightLowerLeg",  "rightFoot"):       (165,   0,   0),
    ("rightFoot",      "rightToes"):       (120,   0,   0),
    # Left leg – magenta family
    ("hips",          "leftUpperLeg"):    (255,   0, 255),
    ("leftUpperLeg",  "leftLowerLeg"):    (210,   0, 210),
    ("leftLowerLeg",  "leftFoot"):        (170,   0, 170),
    ("leftFoot",      "leftToes"):        (130,   0, 130),
}

# Colours for the simplified (non-rigged) actor skeleton.
# Order matches the limb_lines list in _draw_actor.
_SIMPLE_LIMB_COLORS: tuple[tuple[int, int, int], ...] = (
    (150, 255,   0),  # head  → neck  (neck)
    (255, 200,   0),  # neck  → hip   (spine)
    (  0, 210, 255),  # neck  → left_hand  (left arm)
    (  0, 210,  50),  # neck  → right_hand (right arm)
    (210,   0, 210),  # hip   → left_foot  (left leg)
    (210,   0,  50),  # hip   → right_foot (right leg)
)


@dataclass
class RenderArtifacts:
    preview: Image.Image
    pose: Image.Image
    layout: Image.Image
    depth: Image.Image
    actor_mask: Image.Image
    ground_mask: Image.Image
    background_mask: Image.Image

    def as_png_bytes(self) -> dict[str, bytes]:
        payload: dict[str, bytes] = {}
        for name, image in {
            "preview": self.preview,
            "pose": self.pose,
            "layout": self.layout,
            "depth": self.depth,
            "actor_mask": self.actor_mask,
            "ground_mask": self.ground_mask,
            "background_mask": self.background_mask,
        }.items():
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            payload[name] = buffer.getvalue()
        return payload


class ProxyRenderer:
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.font = ImageFont.load_default()

    def render(self, keyframe: KeyframeSpec) -> RenderArtifacts:
        projector = CameraProjector(
            keyframe.camera.position_3d,
            keyframe.camera.look_at_3d,
            keyframe.camera.focal_length,
        )
        preview = Image.new("RGB", (self.width, self.height), self._background_color(keyframe))
        pose = Image.new("RGB", (self.width, self.height), (0, 0, 0))
        layout = Image.new("RGB", (self.width, self.height), (250, 248, 245))
        depth = Image.new("L", (self.width, self.height), 0)
        actor_mask = Image.new("L", (self.width, self.height), 0)
        ground_mask = Image.new("L", (self.width, self.height), 0)
        background_mask = Image.new("L", (self.width, self.height), 255)
        preview_draw = ImageDraw.Draw(preview)
        pose_draw = ImageDraw.Draw(pose)
        layout_draw = ImageDraw.Draw(layout)
        depth_draw = ImageDraw.Draw(depth)
        actor_mask_draw = ImageDraw.Draw(actor_mask)
        ground_mask_draw = ImageDraw.Draw(ground_mask)

        ground_polygon = self._draw_environment(projector, keyframe, preview_draw, layout_draw, depth_draw)
        if ground_polygon:
            ground_mask_draw.polygon(ground_polygon, fill=255)
            ImageDraw.Draw(background_mask).polygon(ground_polygon, fill=0)

        actor = keyframe.actor
        # Use hips world position for the visibility check when rigged joints are available
        if actor.humanoid_pose.joint_positions_3d:
            hips_raw = actor.humanoid_pose.joint_positions_3d.get("hips", (0.0, 1.0, 0.0))
            o = actor.position_3d
            check_pos = (hips_raw[0] + o[0], hips_raw[1] + o[1], hips_raw[2] + o[2])
        else:
            check_pos = actor.position_3d
        projected = projector.project(check_pos, self.width, self.height)
        if projected.visible:
            self._draw_actor(projector, preview_draw, pose_draw, layout_draw, depth_draw, actor_mask_draw, actor, projected)

        background_mask = ImageChops.subtract(background_mask, actor_mask)

        return RenderArtifacts(
            preview=preview,
            pose=pose,
            layout=layout,
            depth=depth.convert("RGB"),
            actor_mask=actor_mask.convert("RGB"),
            ground_mask=ground_mask.convert("RGB"),
            background_mask=background_mask.convert("RGB"),
        )

    def write(self, keyframe: KeyframeSpec, output_dir: str | Path) -> dict[str, Path]:
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        artifacts = self.render(keyframe)
        outputs = {
            "preview": target / keyframe.proxy_outputs.preview_image,
            "pose": target / keyframe.proxy_outputs.pose_map,
            "layout": target / keyframe.proxy_outputs.layout_map,
            "depth": target / keyframe.proxy_outputs.depth_map,
            "actor_mask": target / keyframe.proxy_outputs.actor_mask,
            "ground_mask": target / keyframe.proxy_outputs.ground_mask,
            "background_mask": target / keyframe.proxy_outputs.background_mask,
        }
        artifacts.preview.save(outputs["preview"])
        artifacts.pose.save(outputs["pose"])
        artifacts.layout.save(outputs["layout"])
        artifacts.depth.save(outputs["depth"])
        artifacts.actor_mask.save(outputs["actor_mask"])
        artifacts.ground_mask.save(outputs["ground_mask"])
        artifacts.background_mask.save(outputs["background_mask"])
        return outputs

    def _background_color(self, keyframe: KeyframeSpec) -> tuple[int, int, int]:
        preset = keyframe.lighting.preset.lower()
        if "outdoor" in preset or "daylight" in preset:
            return (82, 124, 176)
        if "night" in preset or "moody" in preset:
            return (28, 34, 43)
        if "warm" in preset:
            return (249, 233, 209)
        return (231, 236, 241)

    def _draw_environment(
        self,
        projector: CameraProjector,
        keyframe: KeyframeSpec,
        preview_draw: ImageDraw.ImageDraw,
        layout_draw: ImageDraw.ImageDraw,
        depth_draw: ImageDraw.ImageDraw,
    ) -> list[tuple[float, float]]:
        if keyframe.lighting.preset.lower().startswith("outdoor"):
            self._draw_outdoor_gradient(preview_draw)
            polygon = self._project_ground_polygon(projector)
            if polygon:
                preview_draw.polygon(polygon, fill=(74, 92, 108))
                layout_draw.polygon(polygon, fill=(231, 236, 241), outline=(173, 182, 194))
                self._draw_ground_depth(depth_draw, polygon)
                return polygon
        return []

    def _draw_outdoor_gradient(self, preview_draw: ImageDraw.ImageDraw) -> None:
        top = (18, 44, 78)
        bottom = (86, 118, 153)
        for y in range(self.height):
            t = y / max(self.height - 1, 1)
            color = tuple(
                int(top[channel] * (1.0 - t) + bottom[channel] * t)
                for channel in range(3)
            )
            preview_draw.line([(0, y), (self.width, y)], fill=color)

    def _project_ground_polygon(self, projector: CameraProjector) -> list[tuple[float, float]]:
        far_left = projector.project((-16.0, 0.0, -18.0), self.width, self.height)
        far_right = projector.project((16.0, 0.0, -18.0), self.width, self.height)
        horizon_y = min(far_left.y, far_right.y)
        return [
            (0.0, float(self.height)),
            (float(self.width), float(self.height)),
            (far_right.x, horizon_y),
            (far_left.x, horizon_y),
        ]

    def _draw_ground_depth(self, depth_draw: ImageDraw.ImageDraw, polygon: list[tuple[float, float]]) -> None:
        horizon_y = int(max(0.0, min(point[1] for point in polygon)))
        for y in range(horizon_y, self.height):
            t = (y - horizon_y) / max(self.height - horizon_y, 1)
            # Near (bottom of frame, t=1) should be bright; far (horizon, t=0) should be dark.
            depth_value = int(80 + 148 * t)
            depth_draw.line([(0, y), (self.width, y)], fill=depth_value)

    def _draw_actor(
        self,
        projector: CameraProjector,
        preview_draw: ImageDraw.ImageDraw,
        pose_draw: ImageDraw.ImageDraw,
        layout_draw: ImageDraw.ImageDraw,
        depth_draw: ImageDraw.ImageDraw,
        actor_mask_draw: ImageDraw.ImageDraw,
        actor,
        projected,
    ) -> None:
        if actor.humanoid_pose.joint_positions_3d:
            self._draw_rigged_actor(projector, preview_draw, pose_draw, layout_draw, depth_draw, actor_mask_draw, actor)
            return

        scale = max(48.0, 260 / max(projected.depth, 0.2))
        joints = self._scaled_pose(actor.pose_id, projected.x, projected.y, scale)
        head = joints["head"]
        neck = joints["neck"]
        hip = joints["hip"]
        left_hand = joints["left_hand"]
        right_hand = joints["right_hand"]
        left_foot = joints["left_foot"]
        right_foot = joints["right_foot"]
        limb_lines = [
            (head, neck),
            (neck, hip),
            (neck, left_hand),
            (neck, right_hand),
            (hip, left_foot),
            (hip, right_foot),
        ]
        for (start, end), color in zip(limb_lines, _SIMPLE_LIMB_COLORS):
            preview_draw.line([start, end], fill=(245, 245, 245), width=5)
            pose_draw.line([start, end], fill=color, width=5)
            actor_mask_draw.line([start, end], fill=255, width=18)
        radius = scale * 0.12
        preview_draw.ellipse(
            (head[0] - radius, head[1] - radius, head[0] + radius, head[1] + radius),
            outline=(245, 245, 245),
            width=4,
        )
        pose_draw.ellipse(
            (head[0] - radius, head[1] - radius, head[0] + radius, head[1] + radius),
            outline=(255, 255, 0),
            width=4,
        )
        actor_mask_draw.ellipse(
            (head[0] - radius * 1.45, head[1] - radius * 1.45, head[0] + radius * 1.45, head[1] + radius * 1.45),
            fill=255,
        )
        layout_box = (
            projected.x - scale * 0.34,
            projected.y - scale * 0.9,
            projected.x + scale * 0.34,
            projected.y + scale * 0.45,
        )
        layout_draw.rectangle(layout_box, outline=(63, 131, 248), width=3)
        layout_draw.text((layout_box[0] + 6, layout_box[1] + 6), actor.actor_id, fill=(30, 30, 30), font=self.font)
        depth_value = int(max(0, min(255, 255 - projected.depth * 18)))
        depth_draw.rectangle(layout_box, fill=depth_value, outline=depth_value)

    def _draw_rigged_actor(
        self,
        projector: CameraProjector,
        preview_draw: ImageDraw.ImageDraw,
        pose_draw: ImageDraw.ImageDraw,
        layout_draw: ImageDraw.ImageDraw,
        depth_draw: ImageDraw.ImageDraw,
        actor_mask_draw: ImageDraw.ImageDraw,
        actor,
    ) -> None:
        # Project each joint through the camera with the actor's world offset applied.
        # This correctly handles perspective and avoids the 2D-approximation Y-flip bug.
        offset = actor.position_3d
        points: dict[str, tuple[float, float]] = {}
        joint_depths: list[float] = []
        for joint_id, pos in actor.humanoid_pose.joint_positions_3d.items():
            world_pos = (pos[0] + offset[0], pos[1] + offset[1], pos[2] + offset[2])
            proj = projector.project(world_pos, self.width, self.height)
            if proj.visible:
                points[joint_id] = (proj.x, proj.y)
                joint_depths.append(proj.depth)
        for start, end in SKELETON_EDGES:
            start_point = points.get(start)
            end_point = points.get(end)
            if start_point is None or end_point is None:
                continue
            preview_draw.line([start_point, end_point], fill=(236, 238, 242), width=18)
            pose_draw.line([start_point, end_point], fill=_POSE_EDGE_COLORS.get((start, end), (255, 255, 255)), width=5)
            actor_mask_draw.line([start_point, end_point], fill=255, width=28)
        mean_depth = sum(joint_depths) / len(joint_depths) if joint_depths else 5.0
        depth_value = int(max(0, min(255, 255 - mean_depth * 18)))
        for start, end in SKELETON_EDGES:
            start_point = points.get(start)
            end_point = points.get(end)
            if start_point is None or end_point is None:
                continue
            depth_draw.line([start_point, end_point], fill=depth_value, width=20)
        torso = [
            points.get("leftShoulder"),
            points.get("rightShoulder"),
            points.get("rightUpperLeg"),
            points.get("leftUpperLeg"),
        ]
        if all(point is not None for point in torso):
            torso_points = [point for point in torso if point is not None]
            preview_draw.polygon(torso_points, fill=(236, 238, 242))
            actor_mask_draw.polygon(torso_points, fill=255)
            depth_draw.polygon(torso_points, fill=depth_value)
        for joint_id, point in points.items():
            radius = 14 if joint_id == "head" else 8
            preview_draw.ellipse(
                (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
                fill=(236, 238, 242),
            )
            pose_draw.ellipse(
                (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
                fill=(255, 255, 0),
            )
            actor_mask_draw.ellipse(
                (point[0] - radius * 1.8, point[1] - radius * 1.8, point[0] + radius * 1.8, point[1] + radius * 1.8),
                fill=255,
            )
            depth_draw.ellipse(
                (point[0] - radius * 1.3, point[1] - radius * 1.3, point[0] + radius * 1.3, point[1] + radius * 1.3),
                fill=depth_value,
            )
        xs = [p[0] for p in points.values()]
        ys = [p[1] for p in points.values()]
        if not xs or not ys:
            return
        layout_box = (min(xs) - 10, min(ys) - 10, max(xs) + 10, max(ys) + 10)
        layout_draw.rectangle(layout_box, outline=(63, 131, 248), width=3)
        layout_draw.text((layout_box[0] + 6, layout_box[1] + 6), actor.actor_id, fill=(30, 30, 30), font=self.font)

    def _scaled_pose(self, pose_id: str, x: float, y: float, scale: float) -> dict[str, tuple[float, float]]:
        pose = POSE_LIBRARY.get(pose_id, POSE_LIBRARY["standing"])
        return {name: (x + point[0] * scale, y + point[1] * scale) for name, point in pose.items()}




POSE_LIBRARY = {
    "standing": {
        "head": (0.0, -0.95),
        "neck": (0.0, -0.55),
        "hip": (0.0, 0.1),
        "left_hand": (-0.4, -0.15),
        "right_hand": (0.4, -0.15),
        "left_foot": (-0.22, 1.0),
        "right_foot": (0.22, 1.0),
    },
    "lean_forward": {
        "head": (0.12, -0.95),
        "neck": (0.08, -0.55),
        "hip": (0.0, 0.1),
        "left_hand": (-0.3, 0.0),
        "right_hand": (0.5, -0.05),
        "left_foot": (-0.25, 1.0),
        "right_foot": (0.18, 1.0),
    },
    "seated": {
        "head": (0.0, -0.9),
        "neck": (0.0, -0.5),
        "hip": (0.0, 0.15),
        "left_hand": (-0.3, -0.1),
        "right_hand": (0.35, -0.1),
        "left_foot": (-0.4, 0.75),
        "right_foot": (0.2, 0.75),
    },
}
