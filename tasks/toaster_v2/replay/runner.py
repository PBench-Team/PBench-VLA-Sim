"""Execute a retargeted real clip in the simulator and score it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping

import mujoco
import numpy as np

from tasks.common.arm import JOINTS, SUBSTEPS
from tasks.toaster_v2.catalog import TaskSpec, get_task
from tasks.toaster_v2.replay.clips import RealClip, clip_for
from tasks.toaster_v2.replay.correction import (
    MAX_CORRECTION_PASSES,
    ReplayTrace,
    StepCorrection,
    arm_collisions,
    bystander_contacts,
    carry_drops,
    grasp_disturbances,
    local_corrections,
    lock_mechanism_frames,
    mechanism_bias_knots,
    mechanism_drives,
    resolve_phases,
    seat_impacts,
)
from tasks.toaster_v2.replay.retarget import grasp_slice_offsets, retarget_clip
from tasks.toaster_v2.success import capture_task_state, evaluate_task

if TYPE_CHECKING:
    from tasks.toaster_v2.environment import ToasterEnv

SETTLE_FRAMES = 25
FINAL_SETTLE_FRAMES = 60
MAX_JOINT_DELTA_PER_FRAME_RAD = 0.02


@dataclass
class ReplayResult:
    success: bool
    task_id: str
    layout_id: int
    episode: int
    failure_reason: str | None
    control_frames: int
    diagnostics: dict[str, Any]
    evaluation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "task_id": self.task_id,
            "layout_id": self.layout_id,
            "episode": self.episode,
            "failure_reason": self.failure_reason,
            "control_frames": self.control_frames,
            "diagnostics": self.diagnostics,
            "evaluation": self.evaluation,
        }


def _ramp(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Smooth joint-space bridge, paced by the slowest joint."""

    span = float(np.max(np.abs(end - start)))
    frames = max(int(np.ceil(span / MAX_JOINT_DELTA_PER_FRAME_RAD)), 1)
    blend = np.linspace(0.0, 1.0, frames + 1)[1:]
    blend = blend * blend * (3.0 - 2.0 * blend)
    return start + blend[:, None] * (end - start)


def build_targets(
    clip: RealClip,
    env: "ToasterEnv",
    corrections: Mapping[int, np.ndarray] | None = None,
    spec: TaskSpec | None = None,
    grip_squeeze_rad: float = 0.0,
    seeds: Mapping[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, float], int]:
    """Home -> real clip -> home, at the simulator's control rate.

    The third value is where the clip's own first frame lands in the returned
    targets, which is what maps an anchor frame onto a recorded control frame.
    """

    slice_offsets = (
        grasp_slice_offsets(clip, spec, env.scene, env.instance)
        if spec is not None
        else None
    )
    targets, diagnostics = retarget_clip(
        clip,
        env.scene,
        env.model,
        env.data,
        corrections,
        slice_offsets,
        grip_squeeze_rad=grip_squeeze_rad,
        seeds=seeds,
    )
    home = np.asarray(env.initial_qpos(), dtype=float)
    lead = _ramp(home, targets[0])
    return (
        np.vstack([lead, targets, _ramp(targets[-1], home)]),
        diagnostics,
        int(len(lead)),
    )


@dataclass
class _Pass:
    evaluation: dict[str, Any]
    diagnostics: dict[str, float]
    trace: ReplayTrace
    control_frames: int


def _run_pass(
    env: "ToasterEnv",
    spec: TaskSpec,
    clip: RealClip,
    corrections: Mapping[int, StepCorrection],
    recorder: Any | None,
    seed: Mapping[int, np.ndarray] | None = None,
    grip_squeeze_rad: float = 0.0,
) -> _Pass:
    """Drive one full replay from the home pose and score its final state.

    ``seed`` is the clip's own mechanism calibration, already placed on frames.
    It rides along with the measured corrections but is not one of them: it is
    not earned by a failure and is never traded away by the keep-best.
    """

    model, data = env.model, env.data
    actuators = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS]
    )
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    qpos_adr = np.array([model.jnt_qposadr[j] for j in joints])
    control_range = model.actuator_ctrlrange[actuators]

    # Reset before solving, not after: the retarget reads this same MjData, so
    # a pass that started from the leftovers of the last one would aim
    # somewhere slightly different.
    env.reset()
    tight: dict[int, np.ndarray] = {}
    wide: dict[int, np.ndarray] = {}
    for entry in corrections.values():
        dest = wide if entry.kind == "bread_transfer" else tight
        pairs = [(entry.frame, entry.shift_m)]
        if entry.secondary_frame is not None and entry.secondary_shift_m is not None:
            pairs.append((entry.secondary_frame, entry.secondary_shift_m))
        for frame, shift in pairs:
            dest[frame] = dest.get(frame, np.zeros(3)) + np.asarray(shift, dtype=float)
    full = dict(seed or {})
    for frame, shift in wide.items():
        full[frame] = full.get(frame, np.zeros(3)) + shift
    targets, diagnostics, lead = build_targets(
        clip, env, tight, spec, grip_squeeze_rad=grip_squeeze_rad, seeds=full
    )
    diagnostics = dict(diagnostics)
    diagnostics["grip_squeeze_rad"] = float(grip_squeeze_rad)
    targets = np.clip(targets, control_range[:, 0], control_range[:, 1])
    trace = ReplayTrace(model, clip, lead)

    env.reset()
    data.qpos[qpos_adr] = env.initial_qpos()
    data.qvel[:] = 0.0
    data.ctrl[actuators] = env.initial_qpos()
    mujoco.mj_forward(model, data)

    def advance() -> None:
        if recorder is not None and hasattr(recorder, "before_step"):
            recorder.before_step(data)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
        if recorder is not None:
            recorder.capture(data)

    if recorder is not None and hasattr(recorder, "set_stage"):
        recorder.set_stage("replay", target=None, step_index=None)
    for _ in range(SETTLE_FRAMES):
        advance()
    # Read the starting scene once its contacts have settled: a slice is located
    # by the seat force holding it up, which is meaningless mid-bounce.
    initial_state = capture_task_state(env)
    for target in targets:
        data.ctrl[actuators] = target
        advance()
        trace.sample(data)
    for _ in range(FINAL_SETTLE_FRAMES):
        advance()

    evaluation = evaluate_task(
        env,
        spec,
        initial_state=initial_state,
        completed_steps=spec.steps,
        robot_home_qpos_rad=env.initial_qpos(),
    )
    return _Pass(evaluation, diagnostics, trace, int(len(targets)))


def _result(
    env: "ToasterEnv",
    spec: TaskSpec,
    layout_id: int,
    clip: RealClip,
    outcome: _Pass,
    rounds: int,
    applied: list[dict[str, Any]],
) -> ReplayResult:
    evaluation = outcome.evaluation
    diagnostics: dict[str, Any] = {
        key: round(value, 3) for key, value in outcome.diagnostics.items()
    }
    diagnostics["correction_rounds"] = rounds
    diagnostics["local_corrections"] = applied
    diagnostics["mechanism_drive"] = mechanism_drives(
        env.model, env.data, spec, clip, outcome.trace
    )
    diagnostics["seat_impact"] = seat_impacts(
        env.model, env.data, spec, clip, outcome.trace
    )
    diagnostics["grasp_disturbance"] = grasp_disturbances(spec, clip, outcome.trace)
    diagnostics["bystander_contact"] = bystander_contacts(spec, clip, outcome.trace)
    diagnostics["carry_drop"] = carry_drops(spec, clip, outcome.trace)
    diagnostics["arm_collision"] = arm_collisions(outcome.trace)
    diagnostics["mechanism_bias_mm"] = {
        step: np.round(np.asarray(shift) * 1000.0, 2).tolist()
        for step, shift in clip.mechanism_bias_m.items()
    }
    diagnostics["grip_squeeze_rad"] = round(
        float(outcome.diagnostics.get("grip_squeeze_rad", 0.0)), 3
    )
    return ReplayResult(
        success=bool(evaluation["success"]),
        task_id=spec.task_id,
        layout_id=layout_id,
        episode=clip.episode,
        failure_reason=evaluation["failure_reason"],
        control_frames=outcome.control_frames,
        diagnostics=diagnostics,
        evaluation=evaluation,
    )


def _same(
    left: Mapping[int, StepCorrection], right: Mapping[int, StepCorrection]
) -> bool:
    return set(left) == set(right) and all(
        left[step].frame == right[step].frame
        and np.allclose(left[step].shift_m, right[step].shift_m, atol=1e-9)
        and left[step].secondary_frame == right[step].secondary_frame
        and (
            (left[step].secondary_shift_m is None and right[step].secondary_shift_m is None)
            or (
                left[step].secondary_shift_m is not None
                and right[step].secondary_shift_m is not None
                and np.allclose(
                    left[step].secondary_shift_m,
                    right[step].secondary_shift_m,
                    atol=1e-9,
                )
            )
        )
        for step in left
    )


def replay_task(
    env: "ToasterEnv",
    spec: TaskSpec | str,
    *,
    clip: RealClip | None = None,
    recorder: Any | None = None,
    refine: bool = True,
) -> ReplayResult:
    """Replay the reference real trajectory for one task and evaluate the result.

    With ``refine`` the replay runs unrecorded first and every step that missed
    gets a correction knot of its own, measured from what the simulator did; the
    scored pass then carries those knots.  The measurement needs the physics to
    have run, so each probe costs a replay - they render nothing, which is the
    expensive half, and a task that works open-loop pays one extra pass and
    reproduces itself exactly.  ``refine=False`` skips the corrections; the
    clip's own mechanism calibration still applies, and locating the steps it
    lands on costs that clip one probe pass.
    """

    spec = get_task(spec) if isinstance(spec, str) else spec
    from tasks.toaster_v2.layout import layout_id_for_scene

    layout_id = layout_id_for_scene(env.scene)
    clip = clip or clip_for(layout_id, spec.task_id)

    def measure(pass_: _Pass, held: Mapping[int, StepCorrection]):
        phases = resolve_phases(clip, spec, pass_.trace)
        if locked_phases is not None:
            phases = lock_mechanism_frames(phases, locked_phases)
        return local_corrections(
            spec,
            env.scene,
            env.model,
            env.data,
            phases=phases,
            trace=pass_.trace,
            step_results=pass_.evaluation["step_results"],
            corrections=held,
            clip=clip,
        )

    def keep_best(
        pass_: _Pass,
        held: Mapping[int, StepCorrection],
        residuals: Mapping[int, float],
        best: dict[int, tuple[tuple[int, float], StepCorrection | None]],
    ) -> None:
        """Remember, for each step on its own, the correction that got furthest."""

        for index, row in enumerate(pass_.evaluation["step_results"]):
            score = (int(bool(row["success"])), -residuals.get(index, 0.0))
            if index not in best or score > best[index][0]:
                best[index] = (score, held.get(index))

    corrections: dict[int, StepCorrection] = {}
    best: dict[int, tuple[tuple[int, float], StepCorrection | None]] = {}
    rounds = 0

    def run(
        held: Mapping[int, StepCorrection], recorder: Any | None = None
    ) -> _Pass:
        return _run_pass(env, spec, clip, held, recorder, seed=seed)

    # One unrecorded pass locates the mechanism steps, which is the only way to
    # know where the clip's own mechanism calibration belongs.  A clip that
    # carries none skips this entirely and the trajectory is untouched.
    seed: dict[int, np.ndarray] = {}
    locked_phases = None
    if clip.mechanism_bias_m:
        probe = _run_pass(env, spec, clip, {}, None)
        locked_phases = resolve_phases(clip, spec, probe.trace)
        seed = mechanism_bias_knots(spec, clip, locked_phases)

    outcome = run(corrections, recorder=None if refine else recorder)
    if not refine:
        return _result(env, spec, layout_id, clip, outcome, rounds, [])
    proposal, _, residuals = measure(outcome, corrections)
    keep_best(outcome, corrections, residuals, best)
    while (
        not outcome.evaluation["success"]
        and rounds < MAX_CORRECTION_PASSES
        and not _same(proposal, corrections)
    ):
        corrections = proposal
        rounds += 1
        outcome = run(corrections)
        proposal, _, residuals = measure(outcome, corrections)
        keep_best(outcome, corrections, residuals, best)
    # Each step keeps the correction that suited it best, so a round that helped
    # one step and hurt another only ever contributes the half that helped.
    chosen = {
        index: entry for index, (_, entry) in best.items() if entry is not None
    }
    if not _same(chosen, corrections):
        corrections = chosen
        outcome = run(corrections)
    applied = [entry.to_dict() for entry in corrections.values()]
    if recorder is not None:
        outcome = run(corrections, recorder=recorder)
    return _result(env, spec, layout_id, clip, outcome, rounds, applied)


__all__ = ["ReplayResult", "build_targets", "replay_task"]
