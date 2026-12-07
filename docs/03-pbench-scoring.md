# 03 · PBench v1 Scoring Specification

[English](03-pbench-scoring.md) | [中文](zh-CN/03-pbench-scoring.md)

Concise specification reference for **PBench v1** scoring, multi-prompt chaining, gates, penalties, and milestone definitions (authoritative executable rules live in `so101_sim_robot.pbench.{rules,scoring,scenes,runner}`; extended design rationale and per-field diagnostics are detailed in [zh-CN/03-pbench-scoring.md](zh-CN/03-pbench-scoring.md)). See [02-pbench-evaluation.md](02-pbench-evaluation.md) for CLI execution.

## 1. Score Structure

- **Trial**: One `(task_id, round)` pair, maximum score **1.0** (equal weight per cell).
- **Round**: 9 tasks (`1-1` .. `3-3`), maximum **9.0**.
- **Full suite**: 3 rounds = 27 trials, maximum **27.0**.
- Milestone weights within each trial sum to **1.0**.

## 2. Lifecycle

1. **Trial start**: Build scene (`X-1` orange, `X-2` gray, `X-3` white table), verify `timestep == 0.001`, settle `250` physics steps, check initial joint home tolerance (`0.04 rad`), capture `initial_state`, start 3-camera MP4 recording.
2. **Prompt start**: If the previous prompt failed its gate or home check, mark remaining prompts `skipped`. Otherwise evaluate the prompt's **gate** (`milestone_latched` or `state_check`); on failure, mark `termination = "gate_failed"` and end the trial while keeping prior scores. Reset worker prompt session and lock `grasp` baseline height.
3. **Policy control frames**: Step physics (`33/34/33 ms` cycle at `30 Hz`), record video, read state (without advancing physics), update `grasp` / `first_frame` (120 ms continuous debounce = 4 frames at 30 Hz), update penalty latches, and track `HomeTracker`.
   - Termination (whichever first): `policy_returned_home` (left home, then all 6 joints stay inside tolerance for 1 s) or `timeout` (per-prompt rule limit: `120 s` or `180 s`, overridable via `--max-duration-s`).
4. **Prompt wrap-up**: Freeze policy events and penalties → if not `policy_returned_home`, run collision-checked `auto_home` (`open_retreat_plan_v1`) → settle 1 s (30 frames at 30 Hz) → evaluate terminal nodes (`place`, `mechanism`, `remain_on_desk`; runner cannot create a new `first_frame`, but runner disturbances can invalidate a terminal state) → re-verify home tolerance.

## 3. Generic Criteria & Penalties

- **`grasp`**: Target object contacts both `gripper` and `moving_jaw_so101_v1` and COM rises ≥ `0.005 m` above its baseline height when entering the scoring window (latched after 120 ms).
- **`place`** (hard-depends on matching `grasp`; evaluated at post-home/settle terminal state):
  - `1-1` (board): full piece footprint inside target cell (`0.5 mm` margin), touching board, released from robot.
  - `1-2` / `1-3` (boxes): COM over opening, overlap ratio ≥ `0.5`, supported by box, off table, released.
  - `2-x` (toaster slots/boxes): floor upward support ≥ 20% of slice weight (contact within 10 mm of floor), released.
  - `3-x` (microwave drawer): COM over drawer opening, overlap ratio ≥ `0.90`, supported by drawer, off table, released.
- **`mechanism`**: Evaluated at terminal state after post-home settle (returns 0 as `preconditioned` if already satisfied on prompt frame 1):
  - Toaster slider (`down` ≤ min + 1 mm, `up` ≥ max − 1 mm); rocker (`black` ≤ `0.01 rad`, `white` ≥ `0.15 rad`).
  - Microwave door (`open` ≥ 70°, `closed` ≤ 5°); drawer (`open` ≥ `0.070 m`, `closed` ≤ `0.010 m`); knob (`left` ≤ −80°, `right` ≥ −10°).
- **`touched`**: Direct robot–object contact on any policy control frame (runner phases excluded).

| Penalty ID | Trigger (Policy Control Frames) | Affected Nodes | Factor |
| --- | --- | --- | --- |
| `blue_cube_touched` | Robot contacts `blue_cube` in `1-3` | `blue_cube_remains` | `×0` |
| `not_policy_home` | `1-3` ends without `policy_returned_home` | `blue_cube_remains` | `×0` |
| `toaster_order` | First-satisfied milestone order in switch prompt deviates from canonical sequence (`grasp → place → slider_down → black_button` or `white_button → slider_up → grasp → place`) | Deviating suffix nodes (`C[k:]`) | `×0.5` |
| `toaster_foreign_bread` | Unrelated slice contacted continuously ≥ 1.0 s or leaves starting container/slot | All `grasp` & `place` in prompt | `×0.5` |
| `microwave_early_tiramisu` | Robot contacts `tiramisu` during prompt 1 (`open`/`pull_drawer`) | `tiramisu_grasp`, `tiramisu_place` | `×0.5` |

Multiple `×0.5` penalties multiply (at most two `×0.5` penalties can apply to the same node, yielding a `0.25` minimum).

## 4. Per-Task Breakdown

- **`1-1` (`tic_tac_toe`, 1 prompt, `120 s`)**: Round 1 black → far center (cell 1); Round 2 white → near right (cell 8); Round 3 black → middle left (cell 3). `piece_grasp` (0.5) + `piece_place` (0.5).
- **`1-2` (`desk01-1`, 1 prompt, `180 s`)**: `red_cuboid`, `red_l_block` → `medium_red`; `blue_cuboid`, `green_cuboid` → `small_yellow`. 8 nodes × `0.125` (order-free).
- **`1-3` (`desk01-2`, 1 prompt, `120 s`)**: `red_cube` → `small_red` (`0.15` + `0.15`), `yellow_cube` → `small_blue` (`0.15` + `0.15`), `blue_cube_remains` (`0.4`, terminal-only: latches after post-home settle and awards `0.4` iff the prompt ends with `policy_returned_home` and the robot never directly touches `blue_cube`).
- **`2-1` (`toaster-1`, 2 prompts, `180 s` each, 8 × `0.125`)**: Prompt 1 (`front_to_right_grasp/place`, `slider_down`, `black_button`) → gate (`slider_down` & `black_button`) → Prompt 2 (`white_button`, `slider_up`, `left_to_rear_grasp/place`).
- **`2-2` (`toaster-2`, 2 prompts, `180 s` each, 8 × `0.125`)**: Prompt 1 (`left_to_rear_grasp/place`, `right_to_front_grasp/place`, order-free) → gate (`state_check`: ≥ 1 slice in front box) → Prompt 2 (`front_to_right_grasp/place`, `slider_down`, `black_button`).
- **`2-3` (`toaster-3`, 1 prompt, `180 s`, 4 × `0.25`)**: `rear_to_left_grasp/place`, `slider_down`, `black_button`.
- **`3-1` / `3-2` (`microwave-1/2`, 3 prompts, `180 s` each, 10 × `0.1`)**: Prompt 1 (`door_open_1`, `drawer_open_1`) → gate → Prompt 2 (`tiramisu_grasp`, `tiramisu_place` [trial-wide window], `drawer_close`, `door_close`, `knob_right`) → gate (`drawer_close`, `door_close`, `knob_right`) → Prompt 3 (`knob_left`, `door_open_2`, `drawer_open_2`).
- **`3-3` (`microwave-3`, 2 prompts, `120 s` / `180 s`)**: Door starts open. Prompt 1 (`drawer_open` `0.2`, `120 s`) → gate → Prompt 2 (`tiramisu_grasp` `0.1`, `tiramisu_place` `0.1`, `drawer_close` `0.2`, `door_close` `0.2`, `knob_right` `0.2`, `180 s`).
