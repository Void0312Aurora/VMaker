# Render Scripts

Stage A rendering scripts are grouped by execution role:

- `blender/`
  - Blender-side helper scripts invoked by Python tooling.
- `benchmarks/`
  - Repeatable comparison and benchmark drivers.
- `experiments/`
  - Exploratory end-to-end render packets and smoke tests.

If an experiment becomes a stable evaluation path, promote it into
`benchmarks/`. If it becomes product logic, move it into `keyframe_studio/`.
