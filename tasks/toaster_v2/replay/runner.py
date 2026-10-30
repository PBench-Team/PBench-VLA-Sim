"""Execute a retargeted real clip in the simulator and score it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import mujoco
import numpy as np

from tasks.common.arm import JOINTS
from tasks.common.cadence import BASE_CONTROL_HZ, frames, physics_steps
from tasks.toaster_v2.catalog import (
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    TaskSpec,
    get_task,
)
from tasks.toaster_v2.replay.clips import RealClip, clip_for
from tasks.toaster_v2.replay.compose import joint_ramp
from tasks.toaster_v2.replay.correction import (
    MAX_CORRECTION_PASSES,
    PINCHED_SLICE_RADIUS_M,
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
    slot_empty_grasp_windows,
    slot_late_z_corrections,
    transfer_anchor_pairs,
)
from tasks.toaster_v2.replay.retarget import (
    CARRY_SQUEEZE_RAD,
    grasp_slice_offsets,
    retarget_clip,
)
from tasks.toaster_v2.success import capture_task_state, evaluate_task

if TYPE_CHECKING:
    from tasks.toaster_v2.environment import ToasterEnv

SETTLE_FRAMES = frames(0.5)
# Home ramps run on control ticks: 1 rad/s on the slowest joint.
HOME_RAMP_DELTA_PER_TICK_RAD = 1.0 / BASE_CONTROL_HZ
FINAL_SETTLE_FRAMES = frames(1.2)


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


def build_targets(
    clip: RealClip,
    env: "ToasterEnv",
    corrections: Mapping[int, np.ndarray] | None = None,
    spec: TaskSpec | None = None,
    grip_squeeze_rad: float = 0.0,
    seeds: Mapping[int, np.ndarray] | None = None,
    grip_approach_open: Sequence[tuple[int, int, float]] | None = None,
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
        grip_approach_open=grip_approach_open,
    )
    home = np.asarray(env.initial_qpos(), dtype=float)
    lead = joint_ramp(home, targets[0], HOME_RAMP_DELTA_PER_TICK_RAD)
    return (
        np.vstack(
            [lead, targets, joint_ramp(targets[-1], home, HOME_RAMP_DELTA_PER_TICK_RAD)]
        ),
        diagnostics,
        int(len(lead)),
    )


@dataclass
class _Pass:
    evaluation: dict[str, Any]
    diagnostics: dict[str, Any]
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
    grip_approach_open: Sequence[tuple[int, int, float]] | None = None,
    widen_mechanisms: bool = False,
    action_hold_control_ticks: int = 1,
) -> _Pass:
    """Drive one full replay from the home pose and score its final state.

    ``seed`` is the clip's own mechanism calibration, already placed on frames.
    It rides along with the measured corrections but is not one of them: it is
    not earned by a failure and is never traded away by the keep-best.
    """

    if action_hold_control_ticks < 1:
        raise ValueError("action_hold_control_ticks must be positive")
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
    wide, tight = _bucket_corrections(
        corrections, widen_mechanisms=widen_mechanisms
    )
    full = dict(seed or {})
    for frame, shift in wide.items():
        full[frame] = full.get(frame, np.zeros(3)) + shift
    targets, diagnostics, lead = build_targets(
        clip,
        env,
        tight,
        spec,
        grip_squeeze_rad=grip_squeeze_rad,
        seeds=full,
        grip_approach_open=grip_approach_open,
    )
    diagnostics = dict(diagnostics)
    diagnostics["grip_squeeze_rad"] = float(grip_squeeze_rad)
    diagnostics["slot_approach_open"] = [
        {"start_frame": int(start), "grasp_frame": int(grasp), "open_rad": float(extra)}
        for start, grasp, extra in (grip_approach_open or ())
    ]
    targets = np.clip(targets, control_range[:, 0], control_range[:, 1])
    trace = ReplayTrace(model, clip, lead)

    env.reset()
    data.qpos[qpos_adr] = env.initial_qpos()
    data.qvel[:] = 0.0
    data.ctrl[actuators] = env.initial_qpos()
    mujoco.mj_forward(model, data)

    control_tick_index = 0

    def advance() -> None:
        nonlocal control_tick_index
        if recorder is not None and hasattr(recorder, "before_step"):
            recorder.before_step(data)
        for _ in range(physics_steps(control_tick_index)):
            mujoco.mj_step(model, data)
        if recorder is not None:
            recorder.capture(data)
        control_tick_index += 1

    if recorder is not None and hasattr(recorder, "set_stage"):
        recorder.set_stage("replay", target=None, step_index=None)
    for _ in range(SETTLE_FRAMES):
        advance()
    for _ in range((-control_tick_index) % action_hold_control_ticks):
        advance()
    # Read the starting scene once its contacts have settled: a slice is located
    # by the seat force holding it up, which is meaningless mid-bounce.
    initial_state = capture_task_state(env)
    for index, target in enumerate(targets):
        if index % action_hold_control_ticks == 0:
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
        key: round(value, 3) if isinstance(value, (int, float)) else value
        for key, value in outcome.diagnostics.items()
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
    diagnostics["slot_approach_open"] = list(
        outcome.diagnostics.get("slot_approach_open") or []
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


def _wide_correction(kind: str, *, widen_mechanisms: bool = False) -> bool:
    """Whether a measured knot keeps the full 25+25 plateau.

    Bread always does.  Mechanism knots stay on the tight 8+12 bump by
    default so a white press dies before the slider stroke.  An isolated
    press or slider that still misses after that bump can retry on the
    wide hold; that is the ``widen_mechanisms`` flag, not the default.
    """

    if kind == "bread_transfer":
        return True
    return bool(widen_mechanisms)


def _schedule_pairs(
    entry: StepCorrection, *, widen_mechanisms: bool = False
) -> tuple[list[tuple[int, np.ndarray]], list[tuple[int, np.ndarray]]]:
    """Split one correction into ``(wide_pairs, tight_pairs)``.

    ``late_z`` keeps slot XY on the wide bread plateau and dives height
    only on the tight 8+12 bump.  The release knot of a dual correction
    stays whole and wide: it is a placement, not an empty-grasp dive.
    """

    secondary: list[tuple[int, np.ndarray]] = []
    if entry.secondary_frame is not None and entry.secondary_shift_m is not None:
        secondary.append((entry.secondary_frame, np.asarray(entry.secondary_shift_m)))
    if entry.late_z and entry.kind == "bread_transfer":
        shift = np.asarray(entry.shift_m, dtype=float)
        xy = np.array([shift[0], shift[1], 0.0])
        z = np.array([0.0, 0.0, shift[2]])
        wide: list[tuple[int, np.ndarray]] = []
        tight: list[tuple[int, np.ndarray]] = []
        if np.any(xy):
            wide.append((entry.frame, xy))
        if np.any(z):
            tight.append((entry.frame, z))
        wide.extend(secondary)
        return wide, tight
    pairs = [(entry.frame, np.asarray(entry.shift_m, dtype=float)), *secondary]
    if _wide_correction(entry.kind, widen_mechanisms=widen_mechanisms):
        return pairs, []
    return [], pairs


def _bucket_corrections(
    corrections: Mapping[int, StepCorrection],
    *,
    widen_mechanisms: bool = False,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per-frame wide and tight knobs one correction set puts on the warp."""

    wide: dict[int, np.ndarray] = {}
    tight: dict[int, np.ndarray] = {}
    for entry in corrections.values():
        wide_pairs, tight_pairs = _schedule_pairs(
            entry, widen_mechanisms=widen_mechanisms
        )
        for frame, shift in wide_pairs:
            wide[frame] = wide.get(frame, np.zeros(3)) + np.asarray(shift, dtype=float)
        for frame, shift in tight_pairs:
            tight[frame] = tight.get(frame, np.zeros(3)) + np.asarray(
                shift, dtype=float
            )
    return wide, tight


def _isolated_mechanism(spec: TaskSpec) -> bool:
    """True when the clip has a press or a slider, not both."""

    press = any(isinstance(step, PressSwitch) for step in spec.steps)
    slider = any(isinstance(step, MoveSlider) for step in spec.steps)
    return press != slider


def _successful_steps(pass_: _Pass) -> int:
    return sum(int(bool(row["success"])) for row in pass_.evaluation["step_results"])


def _pinched_carry_drop(spec: TaskSpec, clip: RealClip, pass_: _Pass) -> bool:
    """True when a failed transfer pinched the slice, then lost it mid-carry."""

    drops = carry_drops(spec, clip, pass_.trace)
    if not drops:
        return False
    pairs = transfer_anchor_pairs(clip)
    transfer = 0
    for index, step in enumerate(spec.steps):
        if not isinstance(step, BreadTransfer):
            continue
        grasp, _release = pairs[transfer]
        transfer += 1
        if pass_.evaluation["step_results"][index]["success"]:
            continue
        drop = drops.get(f"{step.bread}->{step.target}")
        if drop is None:
            continue
        grasp_frame = clip.anchors[grasp].frame
        bread = pass_.trace.bread_center_at(step.bread, grasp_frame)
        tool = pass_.trace.tool_at(grasp_frame)
        if float(np.linalg.norm(bread - tool)) <= PINCHED_SLICE_RADIUS_M:
            return True
    return False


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
        and left[step].late_z == right[step].late_z
        for step in left
    )


def replay_task(
    env: "ToasterEnv",
    spec: TaskSpec | str,
    *,
    clip: RealClip | None = None,
    recorder: Any | None = None,
    refine: bool = True,
    action_hold_control_ticks: int = 1,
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
    rounds = 0
    squeeze = 0.0
    approach_open: tuple[tuple[int, int, float], ...] = ()
    widen_mech = False

    def run(
        held: Mapping[int, StepCorrection], recorder: Any | None = None
    ) -> _Pass:
        return _run_pass(
            env,
            spec,
            clip,
            held,
            recorder,
            seed=seed,
            grip_squeeze_rad=squeeze,
            grip_approach_open=approach_open,
            widen_mechanisms=widen_mech,
            action_hold_control_ticks=action_hold_control_ticks,
        )

    # One unrecorded pass locates the mechanism steps, which is the only way to
    # know where the clip's own mechanism calibration belongs.  A clip that
    # carries none skips this entirely and the trajectory is untouched.
    seed: dict[int, np.ndarray] = {}
    locked_phases = None
    if clip.mechanism_bias_m:
        probe = _run_pass(
            env,
            spec,
            clip,
            {},
            None,
            action_hold_control_ticks=action_hold_control_ticks,
        )
        locked_phases = resolve_phases(clip, spec, probe.trace)
        seed = mechanism_bias_knots(spec, clip, locked_phases)

    def spatial_refine(start: _Pass) -> tuple[_Pass, dict[int, StepCorrection]]:
        """Measure and apply local knots from one uncorrected (or squeezed) pass."""

        held: dict[int, StepCorrection] = {}
        remembered: dict[int, tuple[tuple[int, float], StepCorrection | None]] = {}
        pass_ = start
        proposal, _, residuals = measure(pass_, held)
        keep_best(pass_, held, residuals, remembered)
        used = 0
        while (
            not pass_.evaluation["success"]
            and used < MAX_CORRECTION_PASSES
            and not _same(proposal, held)
        ):
            held = proposal
            used += 1
            pass_ = run(held)
            proposal, _, residuals = measure(pass_, held)
            keep_best(pass_, held, residuals, remembered)
        chosen = {
            index: entry for index, (_, entry) in remembered.items() if entry is not None
        }
        if not _same(chosen, held):
            held = chosen
            pass_ = run(held)
        return pass_, held, used

    outcome = run(corrections, recorder=None if refine else recorder)
    if not refine:
        return _result(env, spec, layout_id, clip, outcome, rounds, [])
    # A mid-carry drop is a squeeze problem, not a spatial one: the pads already
    # closed on the slice.  Slot misses that never pinched also trip carry_drop
    # at 60 mm; extra close there slaps the approach.  Only squeeze a real pick.
    if _pinched_carry_drop(spec, clip, outcome):
        squeeze = CARRY_SQUEEZE_RAD
        outcome = run(corrections)
    base = outcome
    outcome, corrections, rounds = spatial_refine(base)
    # Extra opening is applied after the spatial knots freeze, and only on
    # slot picks that are still empty.  Measuring the follow on an opened
    # approach pulled layout0 task4 ep063 from 27 mm down to 48 mm and lost
    # the second slice; if the extra open does not add a successful step it
    # is thrown away, same as a bad correction round.
    if not outcome.evaluation["success"]:
        opens = slot_empty_grasp_windows(
            spec, clip, outcome.trace, outcome.evaluation["step_results"]
        )
        if opens:
            before = _successful_steps(outcome)
            approach_open = opens
            opened = run(corrections)
            if opened.evaluation["success"] or _successful_steps(opened) > before:
                outcome = opened
            else:
                approach_open = ()
    # Isolated press/slider that still miss: re-measure the knots on the
    # wide plateau.  Replaying the tight vector stretched out is not the
    # same (layout0 task0 ep010 stayed at 0.134 that way).  Clips that
    # already latched on the short bump never enter this retry.
    if not outcome.evaluation["success"] and _isolated_mechanism(spec):
        before = _successful_steps(outcome)
        saved = outcome, dict(corrections)
        widen_mech = True
        outcome, corrections, rounds = spatial_refine(base)
        if not (outcome.evaluation["success"] or _successful_steps(outcome) > before):
            widen_mech = False
            outcome, corrections = saved
    # Slot empty-grasps still missing after the wide 3D plateau: hold XY
    # from 0.8 s out and dive only on the tight bump.  Replaying the same
    # vector with late z is not a cap raise and not the reverted early-dive.
    # Extra-open that was thrown away alone is tried again with the dive;
    # if the pair does not add a successful step both are dropped.
    if not outcome.evaluation["success"]:
        late = slot_late_z_corrections(spec, corrections)
        if late is not None:
            before = _successful_steps(outcome)
            saved = outcome, dict(corrections), approach_open
            corrections = late
            if not approach_open:
                opens = slot_empty_grasp_windows(
                    spec, clip, outcome.trace, outcome.evaluation["step_results"]
                )
                if opens:
                    approach_open = opens
            retried = run(corrections)
            if retried.evaluation["success"] or _successful_steps(retried) > before:
                outcome = retried
            else:
                outcome, corrections, approach_open = saved
    applied = [entry.to_dict() for entry in corrections.values()]
    if recorder is not None:
        outcome = run(corrections, recorder=recorder)
    return _result(env, spec, layout_id, clip, outcome, rounds, applied)


__all__ = [
    "ReplayResult",
    "_bucket_corrections",
    "_wide_correction",
    "build_targets",
    "replay_task",
]
