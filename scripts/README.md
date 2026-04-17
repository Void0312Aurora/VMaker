# Scripts

Operational and research scripts live here.

## Current layout

- `bootstrap/`
  - Environment setup and external model installation helpers.
- `dev/`
  - Local development launch helpers.
- `downloads/`
  - Model and asset download utilities.
- `gamekee/`
  - GameKee sample ingestion and dataset preparation.
- `render/`
  - Stage A rendering experiments, Blender helpers, and benchmark drivers.
  - `blender/`: Blender-side helper entrypoints.
  - `benchmarks/`: comparable evaluation and workflow benchmark drivers.
  - `experiments/`: one-off or exploratory render packets.
- `unipose/`
  - UniPose runtime bridge, download inspection, and server helpers.

## Cleanup direction

- Keep reusable operational scripts.
- Prefer archiving one-off experiment drivers instead of growing more files under `render/`.
- When a script becomes productized, move its logic into `keyframe_studio/` and keep the script as a thin wrapper.
