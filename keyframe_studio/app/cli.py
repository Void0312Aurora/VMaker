from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import uvicorn

from ..pose.kinematics import populate_joint_positions
from ..models import KeyframeSpec, ProjectBundle
from ..pose.bundle import normalize_pose_only_bundle
from ..pose.diagnostics import build_pose_alignment_report, save_pose_alignment_report
from ..pose.penetration import build_penetration_report, save_penetration_report
from ..pose_providers import DEFAULT_POSE_PROVIDER, get_pose_provider, list_pose_providers
from ..pose.viz import render_pose_views
from ..render.proxy import ProxyRenderer
from ..render.smpl_mesh import (
    SMPLMeshUnavailable,
    compute_smplh_mesh_from_body_pose,
    compute_smplh_mesh_from_pose_spec,
    render_smpl_mesh_views,
    write_mesh_obj,
)
from ..render.validator import KeyframeValidator
from ..workspace import create_sample_project, load_model, save_project_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="keyframe-studio")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser("sample", help="Create a sample keyframe project")
    sample.add_argument("--output", default="examples/sample_project")

    render = subparsers.add_parser("render", help="Render proxy outputs from a keyframe YAML")
    render.add_argument("spec")
    render.add_argument("--output", default="outputs/keyframe_render")
    render.add_argument("--width", type=int, default=1280)
    render.add_argument("--height", type=int, default=720)

    validate = subparsers.add_parser("validate", help="Validate a keyframe YAML")
    validate.add_argument("spec")
    validate.add_argument("--width", type=int, default=1280)
    validate.add_argument("--height", type=int, default=720)

    pose = subparsers.add_parser("pose", help="Generate or refine a pose with the configured provider")
    pose.add_argument("spec")
    pose.add_argument("--prompt", required=True)
    pose.add_argument("--provider", default=DEFAULT_POSE_PROVIDER)
    pose.add_argument("--mode", choices=["generate", "refine"], default="generate")

    pose_eval = subparsers.add_parser("pose-eval", help="Run pose generation/refinement and export visual outputs")
    pose_eval.add_argument("spec")
    pose_eval.add_argument("--prompt", required=True)
    pose_eval.add_argument("--provider", default=DEFAULT_POSE_PROVIDER)
    pose_eval.add_argument("--mode", choices=["generate", "refine"], default="generate")
    pose_eval.add_argument("--output", default="outputs/pose_eval")
    pose_eval.add_argument("--width", type=int, default=1280)
    pose_eval.add_argument("--height", type=int, default=720)

    diagnose = subparsers.add_parser("pose-diagnose", help="Compare editor skeleton joints against raw/aligned SMPL mesh joints")
    diagnose.add_argument("spec")
    diagnose.add_argument("--output", default="outputs/pose_diagnose/report.json")

    penetration = subparsers.add_parser("pose-penetration-diagnose", help="Estimate self-penetration from SMPL joints using capsule overlap")
    penetration.add_argument("spec")
    penetration.add_argument("--output", default="outputs/pose_penetration/report.json")

    providers = subparsers.add_parser("pose-providers", help="List available pose providers")

    serve = subparsers.add_parser("serve", help="Run the API server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="Enable backend auto-reload for development")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "sample":
        bundle = create_sample_project()
        paths = save_project_bundle(bundle, args.output)
        print(json.dumps({key: str(value) for key, value in paths.items()}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "render":
        keyframe = _load_keyframe(args.spec)
        renderer = ProxyRenderer(width=args.width, height=args.height)
        paths = renderer.write(keyframe, args.output)
        print(json.dumps({key: str(value) for key, value in paths.items()}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "validate":
        keyframe = _load_keyframe(args.spec)
        report = KeyframeValidator(width=args.width, height=args.height).validate(keyframe)
        print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if args.command == "pose":
        bundle = normalize_pose_only_bundle(_load_bundle(args.spec))
        provider = get_pose_provider(args.provider)
        result = provider.generate(bundle, args.prompt) if args.mode == "generate" else provider.refine(bundle, args.prompt)
        print(json.dumps({
            "actor_id": result.actor_id,
            "provider": result.provider,
            "preset": result.preset,
            "matched_tokens": result.matched_tokens,
            "summary": result.summary,
            "metadata": result.metadata,
            "bundle": result.bundle.model_dump(mode="json"),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "pose-eval":
        bundle = normalize_pose_only_bundle(_load_bundle(args.spec))
        provider = get_pose_provider(args.provider)
        result = provider.generate(bundle, args.prompt) if args.mode == "generate" else provider.refine(bundle, args.prompt)
        actor = result.bundle.keyframe.actor
        if not actor.humanoid_pose.joint_positions_3d:
            actor.humanoid_pose = populate_joint_positions(actor.humanoid_pose)

        output_dir = Path(args.output)
        project_paths = save_project_bundle(result.bundle, output_dir)
        proxy_paths = ProxyRenderer(width=args.width, height=args.height).write(result.bundle.keyframe, output_dir)
        view_paths = render_pose_views(actor.humanoid_pose.joint_positions_3d, output_dir / "views")
        mesh_view_paths: dict[str, str] = {}
        mesh_obj_path = None
        provider_view_paths: dict[str, str] = {}
        provider_raw_view_paths: dict[str, str] = {}
        provider_mesh_view_paths: dict[str, str] = {}
        provider_mesh_raw_view_paths: dict[str, str] = {}
        provider_mesh_obj_path = None
        provider_mesh_raw_obj_path = None

        try:
            actor_mesh = compute_smplh_mesh_from_pose_spec(actor.humanoid_pose)
            mesh_obj_path = write_mesh_obj(actor_mesh, output_dir / "actor_mesh.obj")
            mesh_view_paths = {
                key: str(value)
                for key, value in render_smpl_mesh_views(actor_mesh, output_dir / "views_mesh").items()
            }
        except (SMPLMeshUnavailable, FileNotFoundError, ImportError, ValueError) as error:
            result.metadata["mesh_preview_error"] = str(error)

        provider_joint_positions = result.metadata.get("provider_joint_positions_3d")
        if isinstance(provider_joint_positions, dict) and provider_joint_positions:
            provider_view_paths = {
                key: str(value)
                for key, value in render_pose_views(provider_joint_positions, output_dir / "views_provider").items()
            }
        provider_joint_positions_raw = result.metadata.get("provider_joint_positions_3d_raw")
        if isinstance(provider_joint_positions_raw, dict) and provider_joint_positions_raw:
            provider_raw_view_paths = {
                key: str(value)
                for key, value in render_pose_views(provider_joint_positions_raw, output_dir / "views_provider_raw").items()
            }

        provider_body_pose = result.metadata.get("provider_body_pose_axis_angle_normalized")
        if provider_body_pose is not None:
            try:
                provider_mesh = compute_smplh_mesh_from_body_pose(provider_body_pose)
                provider_mesh_obj_path = write_mesh_obj(provider_mesh, output_dir / "provider_mesh.obj")
                provider_mesh_view_paths = {
                    key: str(value)
                    for key, value in render_smpl_mesh_views(provider_mesh, output_dir / "views_provider_mesh").items()
                }
            except (SMPLMeshUnavailable, FileNotFoundError, ImportError, ValueError) as error:
                result.metadata["provider_mesh_error"] = str(error)

        provider_body_pose_raw = result.metadata.get("provider_body_pose_axis_angle")
        if provider_body_pose_raw is not None:
            try:
                provider_mesh_raw = compute_smplh_mesh_from_body_pose(provider_body_pose_raw)
                provider_mesh_raw_obj_path = write_mesh_obj(provider_mesh_raw, output_dir / "provider_mesh_raw.obj")
                provider_mesh_raw_view_paths = {
                    key: str(value)
                    for key, value in render_smpl_mesh_views(provider_mesh_raw, output_dir / "views_provider_mesh_raw").items()
                }
            except (SMPLMeshUnavailable, FileNotFoundError, ImportError, ValueError) as error:
                result.metadata["provider_mesh_raw_error"] = str(error)

        runtime_dump_path = output_dir / "provider_runtime.json"
        runtime_dump_path.write_text(json.dumps(result.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        axis_angle_path = None
        body_pose_axis_angle = result.metadata.get("provider_body_pose_axis_angle")
        if body_pose_axis_angle is not None:
            axis_angle_path = output_dir / "provider_body_pose_axis_angle.npy"
            np.save(axis_angle_path, np.asarray(body_pose_axis_angle, dtype=np.float32))
        axis_angle_normalized_path = None
        body_pose_axis_angle_normalized = result.metadata.get("provider_body_pose_axis_angle_normalized")
        if body_pose_axis_angle_normalized is not None:
            axis_angle_normalized_path = output_dir / "provider_body_pose_axis_angle_normalized.npy"
            np.save(axis_angle_normalized_path, np.asarray(body_pose_axis_angle_normalized, dtype=np.float32))
        payload = {
            "actor_id": result.actor_id,
            "provider": result.provider,
            "summary": result.summary,
            "metadata": result.metadata,
            "project_paths": {key: str(value) for key, value in project_paths.items()},
            "proxy_paths": {key: str(value) for key, value in proxy_paths.items()},
            "view_paths": {key: str(value) for key, value in view_paths.items()},
            "mesh_view_paths": mesh_view_paths,
            "mesh_obj_path": str(mesh_obj_path) if mesh_obj_path is not None else None,
            "provider_view_paths": provider_view_paths,
            "provider_raw_view_paths": provider_raw_view_paths,
            "provider_mesh_view_paths": provider_mesh_view_paths,
            "provider_mesh_raw_view_paths": provider_mesh_raw_view_paths,
            "provider_mesh_obj_path": str(provider_mesh_obj_path) if provider_mesh_obj_path is not None else None,
            "provider_mesh_raw_obj_path": str(provider_mesh_raw_obj_path) if provider_mesh_raw_obj_path is not None else None,
            "runtime_dump_path": str(runtime_dump_path),
            "axis_angle_path": str(axis_angle_path) if axis_angle_path is not None else None,
            "axis_angle_normalized_path": str(axis_angle_normalized_path) if axis_angle_normalized_path is not None else None,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0


    if args.command == "pose-diagnose":
        bundle = normalize_pose_only_bundle(_load_bundle(args.spec))
        report = build_pose_alignment_report(bundle.keyframe.actor)
        output_path = save_pose_alignment_report(report, args.output)
        print(json.dumps({
            "output": str(output_path),
            "raw_error_summary": report["raw_error_summary"],
            "aligned_error_summary": report["aligned_error_summary"],
            "target_height": report["target_height"],
            "raw_mesh_height": report["raw_mesh_height"],
            "aligned_mesh_height": report["aligned_mesh_height"],
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "pose-penetration-diagnose":
        bundle = normalize_pose_only_bundle(_load_bundle(args.spec))
        report = build_penetration_report(bundle.keyframe.actor)
        output_path = save_penetration_report(report, args.output)
        print(json.dumps({
            "output": str(output_path),
            "summary": report["summary"],
            "top_collisions": report["collisions"][:5],
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "pose-providers":
        print(json.dumps({
            "default": DEFAULT_POSE_PROVIDER,
            "providers": list_pose_providers(),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        uvicorn.run(
            "keyframe_studio.app.api:create_app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            factory=True,
        )
        return 0

    parser.print_help()
    return 1


def _load_bundle(path: str) -> ProjectBundle:
    source = Path(path)
    if source.name == "project.yaml":
        return load_model(source, ProjectBundle)
    keyframe = load_model(source, KeyframeSpec)
    sample = create_sample_project()
    sample.keyframe = keyframe
    return sample


def _load_keyframe(path: str) -> KeyframeSpec:
    source = Path(path)
    if source.name == "project.yaml":
        bundle = load_model(source, ProjectBundle)
        return bundle.keyframe
    return load_model(source, KeyframeSpec)


if __name__ == "__main__":
    sys.exit(main())
