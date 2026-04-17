from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Expected scene json path after `--`.")
    scene_json_path = Path(argv[argv.index("--") + 1]).resolve()
    payload = json.loads(scene_json_path.read_text(encoding="utf-8"))
    render_paths = payload["render_paths"]

    _reset_scene()
    camera = _create_camera(payload["camera"])
    actor_objects = _create_actor(payload["joints"], payload["skeleton_edges"])
    environment_objects = _create_environment()
    _configure_render(payload["resolution"], camera)

    preview_path = Path(render_paths["preview"])
    actor_mask_path = Path(render_paths["actor_mask"])
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    actor_mask_path.parent.mkdir(parents=True, exist_ok=True)

    _render_preview(preview_path)
    _render_actor_mask(actor_mask_path, actor_objects, environment_objects)


def _reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):
        bpy.data.meshes.remove(block)
    for block in list(bpy.data.materials):
        bpy.data.materials.remove(block)
    world = bpy.data.worlds.new("StageAWorld")
    bpy.context.scene.world = world


def _configure_render(resolution: dict[str, int], camera) -> None:
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = int(resolution["width"])
    scene.render.resolution_y = int(resolution["height"])
    scene.render.resolution_percentage = 100
    scene.eevee.taa_render_samples = 32
    scene.render.film_transparent = False


def _create_camera(camera_payload: dict[str, list[float] | float]):
    bpy.ops.object.camera_add(location=tuple(camera_payload["position"]))
    camera = bpy.context.object
    target = Vector(camera_payload["look_at"])
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = float(camera_payload["focal_length"])
    return camera


def _create_environment() -> list:
    world = bpy.context.scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.49, 0.71, 0.95, 1.0)
    bg.inputs[1].default_value = 1.0

    objects = []

    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.object
    ground.name = "Ground"
    ground.data.materials.append(_make_principled_material("GroundMat", (0.33, 0.63, 0.26, 1.0), 0.95))
    objects.append(ground)

    bpy.ops.object.light_add(type="SUN", location=(4.0, 8.0, 6.0))
    sun = bpy.context.object
    sun.data.energy = 2.2
    sun.rotation_euler = (math.radians(35.0), math.radians(0.0), math.radians(30.0))
    objects.append(sun)

    cloud_positions = [(-5.5, 7.5, -10.0), (2.0, 8.0, -11.0), (7.0, 6.8, -9.5)]
    for index, position in enumerate(cloud_positions, start=1):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.2, location=position)
        cloud = bpy.context.object
        cloud.name = f"Cloud{index}"
        cloud.scale = (2.6, 1.1, 1.2)
        cloud.data.materials.append(_make_principled_material(f"CloudMat{index}", (1.0, 1.0, 1.0, 1.0), 1.0))
        objects.append(cloud)

    return objects


def _create_actor(joints: dict[str, list[float]], edges: list[list[str]]) -> list:
    objects = []
    actor_material = _make_principled_material("ActorMat", (0.94, 0.94, 0.97, 1.0), 1.0)

    for joint_id, position in joints.items():
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.055, location=tuple(position))
        joint = bpy.context.object
        joint.name = f"Joint_{joint_id}"
        joint.data.materials.append(actor_material)
        objects.append(joint)

    for parent_id, child_id in edges:
        if parent_id not in joints or child_id not in joints:
            continue
        start = Vector(joints[parent_id])
        end = Vector(joints[child_id])
        delta = end - start
        length = delta.length
        if length <= 1e-6:
            continue
        bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=length, location=(start + end) / 2.0)
        bone = bpy.context.object
        bone.name = f"Bone_{parent_id}_{child_id}"
        bone.data.materials.append(actor_material)
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = delta.to_track_quat("Z", "Y")
        objects.append(bone)

    return objects


def _render_preview(output_path: Path) -> None:
    bpy.context.scene.render.filepath = str(output_path)
    bpy.ops.render.render(write_still=True)


def _render_actor_mask(output_path: Path, actor_objects: list, environment_objects: list) -> None:
    world = bpy.context.scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
    bg.inputs[1].default_value = 1.0

    emission_white = _make_emission_material("ActorMaskMat", (1.0, 1.0, 1.0, 1.0))
    for obj in actor_objects:
        if getattr(obj.data, "materials", None):
            obj.data.materials.clear()
            obj.data.materials.append(emission_white)

    for obj in environment_objects:
        obj.hide_render = True

    bpy.context.scene.render.filepath = str(output_path)
    bpy.ops.render.render(write_still=True)


def _make_principled_material(name: str, color: tuple[float, float, float, float], roughness: float):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    principled = material.node_tree.nodes["Principled BSDF"]
    principled.inputs["Base Color"].default_value = color
    principled.inputs["Roughness"].default_value = roughness
    return material


def _make_emission_material(name: str, color: tuple[float, float, float, float]):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    output = nodes.new(type="ShaderNodeOutputMaterial")
    emission = nodes.new(type="ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = 1.0
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


if __name__ == "__main__":
    main()
