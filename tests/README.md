# Tests

The test suite is now grouped by responsibility:

- `app/`
  - App and interaction surfaces.
- `comfy/`
  - Comfy workflow assembly and prompt/tag helpers.
- `pose/`
  - Pose diagnostics, pose math, and pose visualization behavior.
- `render/`
  - Pose, rendering, and geometry behavior.
- `providers/`
  - Pose provider integrations.
- `core/`
  - Workspace and edit-operation behavior.
- `data/`
  - Dataset persistence and import behavior.
- `app/`, `core/`
  - CLI, launcher, and project scaffolding.

Pytest discovery still works from the top-level `tests/` root.
