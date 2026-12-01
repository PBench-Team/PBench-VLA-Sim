# 01 · Data Generation

[English](01-data-generation.md) | [中文](zh-CN/01-data-generation.md)

All four benchmark task families generate datasets in **LeRobot v2.1 + GR00T `modality.json`** format at **30 Hz** using MuJoCo radians.

## Task Sources

| Task (`--task`) | Source | Episodes | Instructions | Definition |
| --- | --- | ---: | ---: | --- |
| `desk01` | Scripted expert | 422 | 9 | [`tasks/desk01_v2/README.md`](../tasks/desk01_v2/README.md) |
| `tic_tac_toe` | Scripted expert | 150 | 18 | [`tasks/tic_tac_toe/README.md`](../tasks/tic_tac_toe/README.md) |
| `microwave` | Bundled frozen real2sim drives | 324 | 11 | [`tasks/microwave/README.md`](../tasks/microwave/README.md) |
| `toaster_v2` | Bundled frozen real2sim drives | 430 | 10 | [`tasks/toaster_v2/README.md`](../tasks/toaster_v2/README.md) |
| **Total** | | **1,326** | **48** | |

> **Note on real2sim tasks**: `microwave` and `toaster_v2` originate from real-robot trajectories adapted into simulation. While the raw real-robot conversion pipeline is not part of this repository, the finalized 30 Hz joint-target drive packs (`tasks/microwave/data/real2sim_drives/` and `tasks/toaster_v2/data/real2sim_drives/`) are bundled so every episode reproduces deterministically in MuJoCo (`lib_qpos` bit-exact verification + production `success.py` check + 3-camera rendering).

## Unified Collection Command

Generate all four datasets on a Linux machine with an EGL-capable NVIDIA GPU:

```bash
MUJOCO_GL=egl uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --workers 8 \
  --egl-device 0
```

Common options:

| Flag | Meaning | Default |
| --- | --- | --- |
| `--output-dir PATH` | Destination root containing `<task>/` subdirectories | Required |
| `--task NAME` | Repeatable (`desk01`, `tic_tac_toe`, `microwave`, `toaster_v2`) | All four |
| `--workers N` | Per-task worker count (`desk01` caps at 9, `tic_tac_toe` at 4) | `8` |
| `--egl-device ID` | GPU index for headless EGL rendering | Unset |
| `--work-dir PATH` | Temporary shard directory | `<output-dir>/.work` |
| `--no-preview` | Skip concatenated preview videos (`desk01`, `microwave`, `toaster_v2`) | Off |
| `--keep-work` | Keep temporary shards after successful merge | Off |
| `--dry-run` | Print resolved plan without running simulation | Off |

### Output & `.work` Lifecycle

- Shards are written into `<work-dir>/<task>/` (`<output-dir>/.work/<task>/` by default).
- Merged datasets are published to `<output-dir>/<task>/` only after all shards and integrity checks pass, and `<output-dir>/collection_summary.json` records `automatic_checks_passed: true`.
- Temporary shards are automatically deleted after a successful publish unless `--keep-work` is passed. If any shard or episode check fails, the failed dataset is not published and `.work/` is preserved for inspection.

## Per-Task Debug & Subset Commands

```bash
# Single DESK01 sub-task (writes to <output-dir>/<scene>/task<index>_lerobot_v21)
MUJOCO_GL=egl uv run --no-sync python -m tasks.desk01_v2 collect \
  --output-dir ./tmp/desk01_debug --scene D4 --task 0

# First 15 tic-tac-toe episodes
MUJOCO_GL=egl uv run --no-sync python -m tasks.tic_tac_toe collect \
  --limit 15 --output-dir ./tmp/tic_sample15

# Subset of microwave or toaster_v2 frozen real2sim drives
uv run --no-sync python -m tasks.microwave.real2sim \
  --output-dir ./tmp/microwave_smoke --clips ep000 --workers 1 --egl-device 0 --no-preview

uv run --no-sync python -m tasks.toaster_v2.real2sim \
  --output-dir ./tmp/toaster_smoke --clips ep000000 --workers 1 --egl-device 0 --no-preview
```

## Dataset Schema (`sim_so101`, 30 Hz)

Each dataset follows LeRobot v2.1 (`data/chunk-000/`, `videos/chunk-000/`, `meta/`) with GR00T `modality.json`:

- **Cameras** (`480×640`, H.264): `observation.images.wrist`, `observation.images.left_rear`, `observation.images.right_rear`.
- **State / Action alignment**: `pre_step_observation_with_pending_control` (observation captured before applying the tick's target action).
- **Joint keys** (6-DOF, radians): `observation.pos_state`, `pos_action` in order `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`.
- **EEF keys** (7-DOF, robot base frame): `observation.eef_state`, `eef_action` as `[x, y, z (m), roll, pitch, yaw (unwrapped rad), gripper (rad)]`.
- **Audit metadata**: `meta/trials.jsonl`, `meta/expert_traces/`, `meta/collection_manifest.json`, `meta/video_checksums.jsonl`.

## Open-Loop Action Replay Check

Verify archived `pos_action` or `observation.pos_state` trajectories in MuJoCo:

```bash
PYTHONPATH=. uv run --no-sync python tools/replay_dataset_actions.py desk01 \
  --dataset-root ./datasets/so101_sim/desk01 \
  --output-dir ./tmp/desk01_replay \
  --workers 4
```

Supported dataset positional names: `desk01`, `tic_tac_toe`, `microwave`, `toaster_v2`. Pass `--allow-partial` when verifying a subset dataset (such as one produced by `--clips`, `--scene`/`--task`, or collection `--limit`).
