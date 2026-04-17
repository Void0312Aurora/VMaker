# Studio Frontend

This app is the first web workbench for `Keyframe Studio`.

## Stack

- React
- TypeScript
- Vite
- Zustand
- three.js / react-three-fiber / drei

The UI is intentionally minimal in this first pass and focuses on the `P2` workbench goals from `docs/workflow.md`:

- editable 3D viewport
- single-actor asset binding
- FK / IK inspector
- UniPose-first pose model panel
- validation and proxy preview panel
Current first-pass capabilities:

- single-actor 3D pose editing
- UniPose-first pose generation via backend provider layer
- FK bone overrides and IK target handles
- optional VRM preview binding
- local undo/redo history in the workbench


## Run

One-command local startup:

```bash
python ../../scripts/dev_up.py
```

Use `Ctrl+C` to stop both services together. Add `--skip-frontend-install` to skip dependency checks when `node_modules` already exists.
Add `--backend-reload` if you want Python backend changes to auto-restart.
Add `--require-unipose-runtime` if you want the launcher to fail fast when backend `UniPose` env/config is incomplete.

Manual split startup is still available:

```bash
keyframe-studio serve --host 127.0.0.1 --port 8000
cd apps/studio
npm install
npm run dev
```

The dev server defaults to `http://127.0.0.1:5173` and talks to the backend at `http://127.0.0.1:8000`.

Use `VITE_API_BASE_URL` if you need a different backend URL.

## Real UniPose Runtime

The frontend already targets the `unipose` provider by default.

To switch that provider from stub fallback to the real local runtime:

```bash
bash ../../scripts/bootstrap_unipose.sh
```

If you want to skip the large `LLaVA` download initially:

```bash
bash ../../scripts/bootstrap_unipose.sh --skip-llava
```

Then configure the backend process with:

```bash
export KEYFRAME_STUDIO_UNIPOSE_ROOT="$PWD/../../third_party/UniPose"
export KEYFRAME_STUDIO_UNIPOSE_PYTHON="$PWD/../../.venv-kfs/bin/python"
export KEYFRAME_STUDIO_UNIPOSE_MODEL_PATH="$KEYFRAME_STUDIO_UNIPOSE_ROOT/cache/unipose"
export KEYFRAME_STUDIO_UNIPOSE_MODEL_BASE="$KEYFRAME_STUDIO_UNIPOSE_ROOT/cache/llava-v1.6-mistral-7b"
export KEYFRAME_STUDIO_UNIPOSE_CONFIG="$KEYFRAME_STUDIO_UNIPOSE_ROOT/configs/inference.py"
```

If those variables are missing, backend requests still route to the `unipose` provider name, but execution falls back to the heuristic adapter.

## Local VRM Assets

Put local `.vrm` files under `apps/studio/public/assets/actors/`.

Example binding in the Inspector:

- `Asset Format`: `vrm`
- `Asset URI`: `/assets/actors/hero.vrm`
