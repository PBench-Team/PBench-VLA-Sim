# DESK01 v2

[English](README.md) | [中文](README.zh-CN.md)

DESK01 v2 is the sequential tabletop pick-and-sort benchmark task family. Production collection spans scenes D1–D5 across 9 tasks, matching per-task quotas from the real-robot `desk01_v21` dataset (`collection_plan.REAL_DATASET_QUOTA`) for a total of 422 episodes.

## Authoritative Configuration

- `data/scenes.json`: D1–D5 assets, targets, and instruction semantics; its SHA-256 hash binds both dataset collection and closed-loop evaluation.
- `layout.py`: Named box slots, continuous random block placement, collision clearance, and D4's restricted `y <= 0.180 m` sampling band. Boxes remain fixed at named poses (matching real-robot trials without jitter); the initial robot exclusion zone reserves only the closed-gripper home footprint, allowing blocks directly in front of the arm (`layout_version=desk01_v2_layout_v3_front_band`). Cubes rest hole-face-down (visual mesh rotated −90° about X; collision box unchanged; cuboids and L-blocks already have hole faces oriented downward).
- Each cuboid independently stands upright with 40% probability per layout; when upright it is planned as a `30×30×50 mm` tall block using cube-style top dual-axis grasping and upright insertion, while the remaining 60% use flat grasping.
- `data/collection_plan.json`: Per-segment layout, sampling mode, seed, attempt cap, and success quota.

All D1–D5 tasks grasp only blocks assigned a target box, executing strictly left-to-right by initial center `(x, block_id)`. D4's two box layouts use a 20→30 split, as do D5's mid-right / mid-left box layouts; the two tasks whose total quotas differ from 50 scale proportionally: D4 `task2` uses 8→13 (21 episodes) and D5 `task1` uses 20→31 (51 episodes). Failed attempts do not advance segment quotas.

## Execution & Data Contract

- Starts from `tasks/common/scene_base.py::ROBOT_INITIAL_QPOS_RAD`; each object's retreat endpoint becomes the start of the next object, and after all objects finish the arm returns to the shared initial pose with collision checking without resetting blocks.
- Uses the shared STS3215 compliant servo and v8 series-compliance parameters without per-task gain overrides. The scripted expert enables `Arm(gravity_feedforward=True)`: commands pre-bias static gravity torque (including grasped object mass) across both servo droop and `*_flex` series compliance, plus velocity damping/friction during motion so true link poses track planned poses (`< 1 mm` TCP error), fading out within 10° of home. Planning and collision checking operate on rigid configurations (compliance angles zeroed). Recorded `observation.pos_state` reflects servo (encoder) angles and `pos_action` reflects commanded targets, matching real-robot follower/leader semantics. Grasp closure squeezes an extra 10% past contact, matching the real-robot median leader-below-follower offset.
- **Motion style**: Each episode samples a parameter set via `desk_motion_style(layout_seed)` (`DESK_MOTION_STYLE_SPEC` in `expert/style.py`, executed via `tasks/common/motion_style.py`, `human_timing_geometry_v5`, independent of layout RNG and shared across planning, fallback retries, and recording): start/end dwell, segment durations and speed caps, tilted descent along the jaw plane, lift tilt, carry height, tilted box entry and release height, and jaw opening (release opening adds a sampled delta above grasp command and opens at least 8° wider than actual jaw angle). Random per-object pauses (`object_pauses(spec, style, index)`) cover hover at 3.5 cm above the block, pre-close, pre-lift, pre-place hover, and pre-retreat.
  - Descent and lowering split 3.5 cm above the target: the upper portion merges into approach/carry and the lower 3.5 cm performs slow alignment (skipped when joint-space turn cosine `< 0.7`, placing hover before the unsplit segment). Over the final 20% of descent the jaw pre-closes (from wide open to 1/4 above block clearance) so the jaw is still closing as the arm settles and transitions seamlessly into grasp closure. Release executes as a sub-motion with a 5 mm lift at the end of lowering, followed by retreat.
  - When direct departure from home hits self-collision, near-straight shoulder/elbow lead-lag waypoints are tried before falling back to the 15.5 cm safe waypoint. Lift and carry follow a quadratic Bezier height arc after an initial 1.5 cm tilted lift toward the target (falling back to 1.5/3.5/6 cm vertical lift), checked with the grasped block attached (allowing initial table penetration depth without deepening, and 0.5 mm penetration during box entry), falling back to vertical-lift / cruise-translate / lower if infeasible.
  - Adjacent segments overlap via `Arm.move_chain` (next segment starts at 70% of the prior duration) and blend interior waypoints with `≤ 0.1 rad` tangent arcs verified online against per-segment collision rules; sharp joint reversals (`> ~100°`) decelerate to zero before reversing. Payload compensation fades linearly to zero during release (`hold_payload(None, fade_frames)`). The final object's retreat chains directly into return-to-home, closing the jaw rapidly at 50–60% of the return trajectory. When geometry is infeasible, fallback degrades across tilt tiers (`sampled → vertical descent + tilted entry → half tilt → vertical → legacy default`) after exhausting grasp candidates at each tier. Both `layout_version` and `motion_style_version` (plus per-episode `motion_style`) are recorded in the manifest.
- **Two-tier planning**: Tier 1 requires grasp-axis horizontality `≥ 0.96` and `≥ 2 mm` jaw-to-box-wall clearance (fingertip spheres may graze side faces only; contact normals `> 45°` from horizontal count as top hits). Only if an object has no Tier 1 solution does planning relax to `0.90` / `0.5 mm` (`planning_tier=relaxed`).
- **Acquisition & retention**: Each jaw side (pad + fingertip sphere aligned with grasp axis) must achieve `≥ 3 N` net contact force with `≤ 5 mm` jaw penetration; losing contact for 2 consecutive 30 Hz control ticks (~60 ms) prior to release counts as a drop.
- Only episodes passing full task semantics, return-to-home, Parquet, trace, 3-camera video, and optional preview checksum audits are published into LeRobot v2.1. Every attempt is logged in `meta/trials.jsonl`.
- Manifests record `task=desk01_v2`, `scene_catalog_sha256`, `object_order=left_to_right`, `cuboid_upright_probability=0.40`, and per-episode `layout_id` / `block_orientations`; D4/D5 segments merge automatically with full post-merge verification.

## Collection Commands

```bash
# Full 9 sub-tasks (422 episodes), published to <output-dir>/desk01
MUJOCO_GL=egl uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --task desk01 \
  --workers 8 \
  --egl-device 0

# Debug a single sub-task (writes to <output-dir>/D4/task0_lerobot_v21)
MUJOCO_GL=egl uv run --no-sync python -m tasks.desk01_v2 collect \
  --output-dir ./tmp/desk01_single_task \
  --scene D4 --task 0
```

Single-task debug mode requires both `--scene` and `--task`, and runs single-threaded without `--work-dir` or `--keep-work`.

## Code Layout

Dependency direction is strictly `collection → expert → environment/layout`. `expert` never imports collection orchestration, recorders, or dataset writers; `collection` invokes expert interfaces without implementing grasp or motion policies.

```text
desk01_v2/
  data/             Scene definitions and collection plan
  expert/           Left-to-right grasp generation, planning, execution, quality gates, and fallbacks
  collection/       Scene setup, shard orchestration, recording, stats, and segment merging
  catalog.py        Scene loading and English prompts
  layout.py         Named box slots, random block sampling, and geometric gates
  environment.py    MuJoCo environment and task evaluation
  validation.py     Initial-state physics settle validation
  success.py        Box placement metrics
  cli.py            Production collection entry point
```
