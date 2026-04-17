# Keyframe Studio

A fresh project for user-driven keyframe design with structured scene specs, proxy rendering, validation, and VLM-ready edit operations.

## Scope

This project does not continue the old VMaker text-to-video pipeline. It focuses on a new first version:

- single-actor pose keyframe design
- UniPose-first pose generation plus FK / IK fallback refinement
- structured humanoid pose state and VRM preview binding
- lightweight proxy rendering for preview and export
- validation for visibility, focus, and camera framing

## Quick start

```bash
bash scripts/bootstrap/bootstrap_env.sh
source .venv/bin/activate
```

Generate a sample project:

```bash
keyframe-studio sample --output examples/sample_project
```

The repository keeps only the lightweight example scaffold; the YAML bundle is generated on demand into `examples/sample_project`.

Render a preview:

```bash
keyframe-studio render examples/sample_project/keyframe.yaml --output examples/sample_project/render
```

Validate a keyframe:

```bash
keyframe-studio validate examples/sample_project/keyframe.yaml
```

Run pose generation and export proxy images plus three-view pose images:

```bash
keyframe-studio pose-eval examples/sample_project/project.yaml \
  --provider unipose \
  --prompt "Generate pose of the description: a person waving the right hand." \
  --output outputs/pose_eval
```

Run the API:

```bash
keyframe-studio serve --host 127.0.0.1 --port 8000
```

Run both backend and frontend together:

```bash
python scripts/dev/dev_up.py
```

This launcher performs preflight checks, waits for `/health`, prefixes service logs, writes logs to `outputs/dev_logs`, and shuts down both services if either one fails.
Use `Ctrl+C` to stop both services together. Add `--skip-frontend-install` if `apps/studio/node_modules` is already present.
Add `--backend-reload` to enable backend hot reload during development.
The launcher now also prints whether `UniPose` is running in real `runtime` mode or will fall back to `heuristic`, and writes that status to `outputs/dev_logs/unipose_runtime_status.json`.
Add `--require-unipose-runtime` if you want startup to fail instead of silently accepting fallback.


## Frontend Studio

The first web workbench lives in `apps/studio`.

```bash
python scripts/dev/dev_up.py
```

This launches the editor at `http://127.0.0.1:5173`.
The current workbench focuses on a single actor, UniPose-first pose generation, FK/IK fallback refinement, VRM preview, and undo/redo history.
For local character assets, place `.vrm` files under `apps/studio/public/assets/actors` and bind them from the actor Inspector using a URI like `/assets/actors/your-avatar.vrm`.

## VLM Chat

The floating VLM chat panel reads its runtime settings from `configs/runtime/vlm_chat.yaml` by default.
Set `OPENAI_API_KEY` to provide the API key, `OPENAI_BASE_URL` to override the endpoint, or `KEYFRAME_STUDIO_VLM_CONFIG` to point at a different YAML file.
Set `KEYFRAME_STUDIO_COMFY_CONFIG` if you want to override the default ComfyUI config at `configs/runtime/comfyui.yaml`.
Legacy `Archive/.../default.yaml` is only used as a fallback if no new runtime config is present.

## UniPose Runtime

The app now supports a real local `UniPose` runtime bridge.

Bootstrap the external checkout, cache layout, and weights under `third_party/UniPose`:

```bash
bash scripts/bootstrap/bootstrap_unipose.sh
```

If you want to defer the large `LLaVA` download:

```bash
bash scripts/bootstrap/bootstrap_unipose.sh --skip-llava
```

To inspect the current download progress at any time:

```bash
.venv/bin/python scripts/unipose/unipose_download_status.py --root third_party/UniPose
```

To watch live progress in the terminal:

```bash
.venv/bin/python scripts/unipose/unipose_download_status.py --root third_party/UniPose --watch 5
```

Then export:

```bash
export KEYFRAME_STUDIO_UNIPOSE_ROOT="$PWD/third_party/UniPose"
export KEYFRAME_STUDIO_UNIPOSE_PYTHON="$PWD/.venv/bin/python"
export KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH="$KEYFRAME_STUDIO_UNIPOSE_ROOT/cache/unipose"
export KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE="$KEYFRAME_STUDIO_UNIPOSE_ROOT/cache/llava-v1.6-mistral-7b"
export KEYFRAME_STUDIO_UNIPOSE_CONFIG="$KEYFRAME_STUDIO_UNIPOSE_ROOT/configs/inference.py"
```

If these variables are not configured, the `unipose` provider falls back to the built-in heuristic adapter.
For official `BodyModel`-based validation, install SMPL assets manually after registering and downloading them from the official source:

```bash
bash scripts/bootstrap/install_smpl_models.sh /path/to/smpl_models
```

`pose-eval` now exports:
- `views/`: current canonical-rig projection
- `views_provider/`: direct provider joints from official `BodyModel` when `SMPLH_NEUTRAL.npz` is installed
- `provider_runtime.json`: raw runtime metadata and warnings
- `provider_body_pose_axis_angle.npy`: raw `UniPose` axis-angle output
