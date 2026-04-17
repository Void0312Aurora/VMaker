#!/usr/bin/env python3
"""UniPose inference server.

Loads the model into CPU RAM at startup and stages it into GPU VRAM only
when an inference request arrives. This avoids permanent VRAM residency while
keeping a CPU-side cache in RAM for faster GPU materialization than disk reloads.
Serves JSON inference requests over a local HTTP socket.

Started automatically by app.dev_launcher when UniPose env is configured.

GET  /health  → {"status": "loading"|"ready"|"error"}
POST /infer   → same payload as unipose_infer.py, or {"error": "..."}
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from keyframe_studio.pose_providers.unipose_runtime import (  # noqa: E402
    extract_unipose_root_orientation_axis_angle,
    normalize_unipose_body_pose,
)

# ── global model state ────────────────────────────────────────────────────────
_state: dict[str, object] = {
    "ready": False,
    "error": None,
    "gpu_residency_mode": "on_demand",
    "cpu_cache_enabled": True,
    "gpu_loaded": False,
}
_model_cpu = None
_gpu_model = None
_image_processor = None
_hmr_image_processor = None
_device: str = "cuda:0"
_torch_dtype: torch.dtype = torch.bfloat16
_root_dir: str = ""
_infer_fn = None  # callable(req: dict) -> dict, set after model loads
_inference_lock = threading.Lock()


def _patch_numpy_legacy() -> None:
    for name, val in {
        "bool": bool, "int": int, "float": float, "complex": complex,
        "object": object, "unicode": str, "str": str,
    }.items():
        if not hasattr(np, name):
            setattr(np, name, val)


def _load_model_thread(args: argparse.Namespace) -> None:
    """Runs in a daemon thread; loads model and sets _state["ready"] = True."""
    global _model_cpu, _gpu_model, _image_processor, _hmr_image_processor
    global _device, _torch_dtype, _root_dir, _infer_fn
    try:
        root = os.path.abspath(args.unipose_root)
        os.chdir(root)
        if root not in sys.path:
            sys.path.insert(0, root)
        scripts_dir = str(REPO_ROOT / "scripts" / "unipose")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        _patch_numpy_legacy()
        _root_dir = root

        import time as _time
        def _ts(label: str) -> None:
            print(f"[unipose-server][{_time.strftime('%H:%M:%S')}] {label}", flush=True)

        _ts("imports starting…")
        # Lazy imports that depend on UniPose cwd / sys.path
        from inference import hmr_transform, load_pretrained_model  # type: ignore
        _ts("inference imported")
        from llava import conversation as conversation_lib  # type: ignore
        _ts("llava imported")
        from posegpt.models.posegpt import PoseGPTModel  # type: ignore
        _ts("posegpt imported")
        import posegpt.models.pose_vqvae as pose_vqvae_module  # type: ignore
        _ts("pose_vqvae imported")
        from posegpt.utils import Config  # type: ignore
        _ts("Config imported")
        from unipose_infer import (  # type: ignore
            _configure_dummy_hmr_if_needed,
            _configure_dummy_smplh_if_needed,
            _compute_body_joints_from_body_pose,
            _load_image_tensor,
        )
        _ts("unipose_infer imported")

        if args.device.startswith("cuda:") and torch.cuda.is_available():
            local_rank = int(args.device.split(":")[1])
            _device = f"cuda:{local_rank}"
            _torch_dtype = torch.bfloat16
        else:
            _device = "cpu"
            _torch_dtype = torch.float32

        _configure_dummy_hmr_if_needed(PoseGPTModel, root_dir=root, image_paths=[])
        _configure_dummy_smplh_if_needed(pose_vqvae_module, root_dir=root)
        conversation_lib.default_conversation = conversation_lib.conv_templates["mistral_instruct"]
        config = Config.fromfile(args.config)
        _ts("config loaded, calling load_pretrained_model…")

        print(f"[unipose-server] Loading model from {args.model_path} into CPU RAM …", flush=True)
        model, image_processor = load_pretrained_model(
            config,
            args.model_path,
            args.model_base,
            torch_dtype=_torch_dtype,
            device_map="cpu",
        )
        _model_cpu = model.eval().to("cpu")
        if isinstance(_device, str) and _device.startswith("cuda") and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
        _image_processor = image_processor
        _hmr_image_processor = hmr_transform(n_px=256)
        _state["gpu_residency_mode"] = args.gpu_residency
        _state["cpu_cache_enabled"] = bool(args.cpu_cache)

        def _synchronize_if_needed() -> None:
            if isinstance(_device, str) and _device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()

        def _acquire_runtime_model() -> tuple[object, float, bool]:
            global _gpu_model, _model_cpu
            if _device == "cpu":
                return _model_cpu, 0.0, True

            cache_hit = _gpu_model is not None and args.gpu_residency == "persistent"
            started = time.perf_counter()
            if cache_hit:
                runtime_model = _gpu_model
            else:
                if _model_cpu is None:
                    raise RuntimeError("CPU-cached UniPose model is missing.")
                runtime_model = _model_cpu.to(_device)
                runtime_model.eval()
                if args.gpu_residency == "persistent":
                    _gpu_model = runtime_model
            _state["gpu_loaded"] = True
            _synchronize_if_needed()
            return runtime_model, time.perf_counter() - started, cache_hit

        def _release_runtime_model(runtime_model: object) -> float:
            global _gpu_model, _model_cpu
            if _device == "cpu":
                return 0.0
            if args.gpu_residency == "persistent":
                _gpu_model = runtime_model
                _state["gpu_loaded"] = True
                return 0.0
            started = time.perf_counter()
            _model_cpu = runtime_model.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.synchronize()
            _state["gpu_loaded"] = False
            return time.perf_counter() - started

        # Build the per-request inference closure (captures module-level references)
        def _run_inference(req: dict) -> dict:
            from PIL import Image  # type: ignore

            request_started = time.perf_counter()
            prompt: str = req.get("prompt") or "A person standing."
            image_paths: list[str] = req.get("images") or []
            pose_a_raw = req.get("pose_a_rotmat")
            pose_b_raw = req.get("pose_b_rotmat")

            runtime_model, gpu_materialize_seconds, gpu_cache_hit = _acquire_runtime_model()

            batch_started = time.perf_counter()
            image_a = torch.zeros((3, 336, 336))
            image_b = torch.zeros((3, 336, 336))
            hmr_a = torch.zeros((3, 256, 256))
            hmr_b = torch.zeros((3, 256, 256))
            if image_paths:
                image_a = _load_image_tensor(image_paths[0], _image_processor)
                hmr_a = _hmr_image_processor(Image.open(image_paths[0]))
            if len(image_paths) > 1:
                image_b = _load_image_tensor(image_paths[1], _image_processor)
                hmr_b = _hmr_image_processor(Image.open(image_paths[1]))

            body_pose_a = (
                torch.tensor(pose_a_raw, dtype=torch.float32)
                if pose_a_raw is not None
                else torch.zeros((22, 3, 3))
            )
            body_pose_b = (
                torch.tensor(pose_b_raw, dtype=torch.float32)
                if pose_b_raw is not None
                else torch.zeros((22, 3, 3))
            )
            batch = dict(
                body_poseA_rotmat=body_pose_a.to(_torch_dtype).to(_device).unsqueeze(0),
                body_poseB_rotmat=body_pose_b.to(_torch_dtype).to(_device).unsqueeze(0),
                images=torch.stack([image_a, image_b]).to(_torch_dtype).to(_device),
                hmr_images=torch.stack([hmr_a, hmr_b]).to(_torch_dtype).to(_device),
                tasks=[{"input": prompt}],
                caption=[""],
            )
            _synchronize_if_needed()
            batch_prepare_seconds = time.perf_counter() - batch_started

            infer_started = time.perf_counter()
            with torch.no_grad():
                output = runtime_model.evaluate(**batch)
            _synchronize_if_needed()
            inference_seconds = time.perf_counter() - infer_started

            text = output.get("text")
            body_pose = output.get("body_pose")
            if body_pose is not None:
                body_pose = body_pose.to(torch.float32).cpu().numpy()

            normalized_body_pose = None
            root_orientation = None
            body_joints_3d = None
            if body_pose is not None:
                normalized_body_pose = normalize_unipose_body_pose(body_pose)
                root_orientation = extract_unipose_root_orientation_axis_angle(body_pose)
                try:
                    body_joints_3d = _compute_body_joints_from_body_pose(
                        body_pose=normalized_body_pose, root_dir=_root_dir
                    )
                except Exception:
                    body_joints_3d = None

            del batch, body_pose_a, body_pose_b, image_a, image_b, hmr_a, hmr_b
            del output
            gpu_release_seconds = _release_runtime_model(runtime_model)
            total_seconds = time.perf_counter() - request_started

            return {
                "text": text[0] if text else None,
                "body_pose_axis_angle": body_pose.tolist() if body_pose is not None else None,
                "body_pose_axis_angle_normalized": (
                    normalized_body_pose.tolist() if normalized_body_pose is not None else None
                ),
                "body_joints_3d": body_joints_3d,
                "body_joints_3d_normalized": body_joints_3d,
                "root_orientation_axis_angle": root_orientation,
                "prompt": prompt,
                "images": image_paths,
                "device": _device,
                "used_dummy_hmr": not bool(image_paths),
                "used_dummy_body_model": body_joints_3d is None,
                "runtime_stats": {
                    "gpu_residency_mode": args.gpu_residency,
                    "cpu_cache_enabled": bool(args.cpu_cache),
                    "gpu_cache_hit": gpu_cache_hit,
                    "gpu_materialize_seconds": round(gpu_materialize_seconds, 4),
                    "batch_prepare_seconds": round(batch_prepare_seconds, 4),
                    "inference_seconds": round(inference_seconds, 4),
                    "gpu_release_seconds": round(gpu_release_seconds, 4),
                    "total_seconds": round(total_seconds, 4),
                },
            }

        _infer_fn = _run_inference
        _state["ready"] = True
        print(
            f"[unipose-server] CPU cache ready. Residency={args.gpu_residency}. Serving requests.",
            flush=True,
        )

    except Exception as exc:
        import traceback
        msg = traceback.format_exc()
        _state["error"] = msg
        print(f"[unipose-server] Model load FAILED:\n{msg}", flush=True)


# ── HTTP handler ──────────────────────────────────────────────────────────────
class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        pass  # suppress access log

    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._json(404, {"error": "not found"})
            return
        err = _state.get("error")
        if err:
            self._json(503, {"status": "error", "error": str(err)[:600]})
        elif _state["ready"]:
            self._json(200, {
                "status": "ready",
                "gpu_residency_mode": _state.get("gpu_residency_mode"),
                "cpu_cache_enabled": _state.get("cpu_cache_enabled"),
                "gpu_loaded": _state.get("gpu_loaded"),
            })
        else:
            self._json(503, {"status": "loading"})

    def do_POST(self) -> None:
        if self.path != "/infer":
            self._json(404, {"error": "not found"})
            return
        err = _state.get("error")
        if err:
            self._json(503, {"error": f"Model failed to load: {str(err)[:300]}"})
            return
        if not _state["ready"]:
            self._json(503, {"error": "Model is still loading. Please retry in a moment."})
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON body"})
            return
        with _inference_lock:
            try:
                result = _infer_fn(req)  # type: ignore[misc]
                self._json(200, result)
            except Exception as exc:
                import traceback
                self._json(500, {"error": str(exc), "traceback": traceback.format_exc()[-800:]})


def main() -> None:
    parser = argparse.ArgumentParser(description="UniPose persistent inference server")
    parser.add_argument("--unipose-root", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--gpu-residency",
        choices=("persistent", "on_demand"),
        default=os.getenv("KEYFRAME_STUDIO_UNIPOSE_GPU_RESIDENCY", "on_demand"),
    )
    parser.add_argument("--cpu-cache", dest="cpu_cache", action="store_true")
    parser.add_argument("--no-cpu-cache", dest="cpu_cache", action="store_false")
    parser.set_defaults(cpu_cache=os.getenv("KEYFRAME_STUDIO_UNIPOSE_CPU_CACHE", "1") != "0")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()

    threading.Thread(target=_load_model_thread, args=(args,), daemon=True).start()

    server = HTTPServer(("127.0.0.1", args.port), _Handler)
    print(
        f"[unipose-server] Listening on http://127.0.0.1:{args.port}"
        f" — model loading in background (residency={args.gpu_residency}, cpu_cache={args.cpu_cache})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
