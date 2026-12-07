# Tic-Tac-Toe Cell Placement Task

[English](README.md) | [中文](README.zh-CN.md)

SO101 grasps the single active black or white cube outside the board and places it into the empty board cell specified by the language prompt. The board is placed at either the rear-left or rear-right of the table with pre-populated board pieces restored from a game-state catalog, while prompts name one of the nine concrete cell positions directly.

## Task Contract

| Field | Specification |
| --- | --- |
| Goal | Place the active colored cube into the target cell named in the prompt |
| Board pose | Fixed at named rear-left `(-0.100, 0.300 m)` or rear-right `(0.100, 0.300 m)`, yaw `0`, matching real-robot trials (`layout_version=tic_tac_toe_layout_v3_open_zone`) |
| On-board pieces | Restored from `state_id`; each piece uniformly jittered by `±10 mm` around its cell center, yaw `0` |
| Off-board piece | Exactly one active cube per episode |
| Active cube side | Black defaults to left sampling zone and white to right; 10% probability per episode of crossing to the opposite side |
| Sampling zone | `20 mm` clearance from left/right table edges, `60 mm` from near edge, `±25 mm` centerline buffer; `10 mm` from board near edge on same side, or up to `y = 0.235 m` with `10 mm` lateral board clearance on opposite side |
| Active cube yaw | Uniformly sampled in `[-π/4, π/4)` per episode (deterministic per seed) |
| Board pose quota | 150 episodes total: 100 rear-left, 50 rear-right |
| Prompt template | `Place the <color> cube in the <concrete position> cell.` |
| Success semantics | Pre-placed pieces remain in their cells; full footprint of active cube lies inside the target empty cell with `0.5 mm` margin |
| Assets | Gray board from `tasks/assets/tic_tac_toe`; pieces reuse `desk/raw/cube.stl` placed hole-face-down |
| Sampling mode | `stateful_board_color_sided` |

## State Catalog & Split Manifest

`catalog.py` generates color + concrete cell prompts covering `2 colors × 9 cells = 18` instructions. Historical board-state metadata drives pre-placed on-board pieces and split tracking without appearing in prompt text.

The authoritative split manifest is `data/v1_split_seed42.json`; production collection takes the first 150 entries of `production_300`. Board pose is derived deterministically from `layout_seed`.

## Commands

```bash
# Validate board-state catalog and print statistics
uv run --no-sync python -m tasks.tic_tac_toe catalog

# Full 150-episode 4-shard parallel collection (published to <output-dir>/tic_tac_toe)
MUJOCO_GL=egl uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --task tic_tac_toe \
  --workers 4 \
  --egl-device 0

# Single-shard smoke sample of the first 15 frozen episodes
MUJOCO_GL=egl uv run --no-sync python -m tasks.tic_tac_toe collect \
  --limit 15 \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --output-dir ./tmp/tic_sample15
```

The unified collector runs four shards in parallel, verifies shard integrity, merges into `<output-dir>/tic_tac_toe/`, and cleans up `.work/` (preserving `.work/tic_tac_toe/` without publishing if any shard fails). The scripted expert generates up to 6 static grasp/place orientation candidates per episode and validates candidates via headless physics qualification before recording. Grasps near the robot base use a low approach, lift outward after grasp acquisition, and rotate at safe clearance; planning, qualification, and recorded execution share the exact same trajectory pipeline.

Each episode samples a motion style keyed by `(state_id, layout_seed)` (`TTT_MOTION_STYLE_SPEC` in `expert/style.py`, `human_timing_geometry_v5` via `tasks/common/motion_style.py`): start/end dwell, segment durations and speed caps, random pauses (3.5 cm hover above piece, pre-close, pre-lift, pre-place hover, pre-retreat), tilted descent and placement entry, carry/release heights (matched to real-robot encoder-FK height statistics), and jaw release opening. Descent and placement split at 3.5 cm / 2.5 cm above target for slow final alignment, pre-closing the jaw over the final 20% of descent and releasing at 70% of the placement window with a 5 mm lift. Lift, yaw rotation, and carry blend along a collision-checked quadratic Bezier arc (falling back to lift-rotate-translate-lower when obstructed or near the base), compensating measured piece-to-jaw grasp offset rotated into the target placement orientation. Return-to-home chains after retreat and closes the jaw at 50–60% of the return path. Geometry degrades across `sampled → half_tilt → vertical → timing_only` if infeasible, and manifests log `motion_style_version` plus per-episode `motion_style`.

## Dataset & Evaluation Metrics

- Dataset contract: LeRobot v2.1, `robot_type=sim_so101`, 30 Hz, joint radians, 3 cameras.
- Collection manifest records full `scene_config`, `scene_config_sha256`, split hash, active sampling zone, and piece yaw.
- `placement_success` indicates stable placement inside any cell; `task_success` requires placement inside the prompt's target cell while preserving existing board state.
- `sampling_mode` is fixed to `stateful_board_color_sided`.
