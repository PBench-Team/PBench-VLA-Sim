# Task Workspace (`tasks/`)

[English](README.md) | [中文](README.zh-CN.md)

`tasks/` maintains the SO101 simulation assets, environment definitions, success criteria, scripted expert collectors, and frozen real2sim drive replay pipelines; dataset generation and closed-loop PBench evaluation share the exact same scene implementations.

## Directory Layout

```text
tasks/
├── assets/         # Robot and scene assets (robotstudio_so101, desk, tic_tac_toe, microwave, toaster)
├── collection/     # Unified 4-task dataset generation CLI (python -m tasks.collection collect)
├── common/         # Task-agnostic shared layer (arm, cadence, eef_pose, placement, recorder, real2sim_export, scene_base)
├── desk01/         # D1–D5 sequential tabletop pick-and-sort (422 episodes, scripted expert)
├── tic_tac_toe/    # Stateful board cell placement (150 episodes, scripted expert)
├── microwave/      # Long-horizon microwave manipulation (324 episodes, frozen real2sim drive replay)
└── toaster/        # Toaster assembly and switch manipulation (430 episodes, frozen real2sim drive replay)
```

## Core Invariants

1. **Single Source of Scenes**: Dataset generation and PBench closed-loop evaluation share each task directory's environment builder, English instructions, and success predicates.
2. **Unified Initial & Return-Home Protocol**: Every episode starts from `common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` and returns to the same pose with collision checking after completion without resetting scene objects.
3. **Shared-Layer Boundary**: `common/` never imports `tasks.assets.*` or task-specific modules; task-specific parameters remain isolated inside their own directories.
4. **Unified Dataset Contract**: All tasks output 30 Hz radian-space LeRobot v2.1 + GR00T `modality.json` datasets (three 480×640 cameras, `observation.pos_state`/`pos_action`, and `observation.eef_state`/`eef_action`).

For dataset generation commands, see [Data Generation](../docs/01-data-generation.md) ([中文](../docs/zh-CN/01-data-generation.md)).
