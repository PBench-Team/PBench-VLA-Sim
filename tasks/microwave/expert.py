"""Scripted S2 experts for the seven microwave atoms."""

from __future__ import annotations

from typing import Any, Callable

import mujoco
import numpy as np

from tasks.common.arm import Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.microwave.catalog import MicrowaveTaskSpec
from tasks.microwave.strategy import (
    DoorCloseStrategy,
    DoorOpenStrategy,
    DrawerPullStrategy,
    DrawerPushStrategy,
    KnobStrategy,
    PlaceTiramisuStrategy,
    strategy_for_task,
)
from tasks.microwave.success import JOINT_BY_TASK, evaluate_task, joint_position

SETTLE_FRAMES = 20
APPROACH = np.array([0.0, 1.0, 0.0])
PINCH_X = np.array([1.0, 0.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
FIXED_JAW_REFERENCE_GEOM = "fixed_jaw_box4"
FINGER_FORWARD_LOCAL = np.array([0.0, 0.0, 1.0])
GRIPPER_CLOSURE_LOCAL = np.array([-1.0, 0.0, 0.0])
GRASP_POSITION_LIMIT_M = 0.004
SIDE_APPROACH_LIMIT_RAD = np.deg2rad(42.0)
SIDE_APPROACH_TILT_LIMIT_RAD = np.deg2rad(12.0)
GRASP_ROTATION_WEIGHT_M = 0.006
RETURN_HOME_RETRACT_M = 0.090
RETURN_HOME_LIFT_M = 0.070
RETURN_HOME_FRAMES = 150
TCP_POSITION_LIMIT_M = 0.025


class ExpertError(RuntimeError):
    pass


def _stage(recorder: Any, name: str) -> None:
    setter = getattr(recorder, "set_stage", None)
    if setter is not None:
        setter(name)


def _site(env: Any, name: str) -> np.ndarray:
    site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, name)
    if site < 0:
        raise ExpertError(f"missing site {name}")
    return np.asarray(env.data.site_xpos[site], dtype=float).copy()


def _body(env: Any, name: str) -> np.ndarray:
    body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        raise ExpertError(f"missing body {name}")
    return np.asarray(env.data.xpos[body], dtype=float).copy()


def _site_at_joint(
    env: Any, site_name: str, joint_name: str, value: float
) -> np.ndarray:
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    address = env.model.jnt_qposadr[joint]
    scratch = mujoco.MjData(env.model)
    scratch.qpos[:] = env.data.qpos
    scratch.qvel[:] = env.data.qvel
    scratch.ctrl[:] = env.data.ctrl
    scratch.qpos[address] = value
    scratch.qvel[:] = 0.0
    mujoco.mj_forward(env.model, scratch)
    site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site < 0:
        raise ExpertError(f"missing site {site_name}")
    return np.asarray(scratch.site_xpos[site], dtype=float).copy()


def _unit(vector: np.ndarray) -> np.ndarray:
    result = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(result))
    if norm <= 1e-9:
        raise ExpertError("axis must be nonzero")
    return result / norm


def _door_outward_normal(angle_rad: float) -> np.ndarray:
    """Front/handle-side normal of the door panel at a hinge angle."""

    cosine = float(np.cos(angle_rad))
    sine = float(np.sin(angle_rad))
    return np.array([sine, -cosine, 0.0], dtype=float)


def _grasp_rotation(approach: np.ndarray, closure_axis: np.ndarray) -> np.ndarray:
    local_z = _unit(approach)
    closure = _unit(closure_axis)
    closure -= float(np.dot(closure, local_z)) * local_z
    closure = _unit(closure)
    local_x = -closure
    local_y = _unit(np.cross(local_z, local_x))
    return np.column_stack([local_x, local_y, local_z])


def _rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    return 0.5 * sum(
        np.cross(current[:, axis], target[:, axis]) for axis in range(3)
    )


def _rotation_angle(current: np.ndarray, target: np.ndarray) -> float:
    cosine = np.clip((np.trace(target.T @ current) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


def _wrist_headroom(qpos: np.ndarray, arm: Arm, wrist_delta_rad: float) -> float:
    if wrist_delta_rad >= 0.0:
        return float(arm.hi[4] - qpos[4])
    return float(qpos[4] - arm.lo[4])


def _fixed_jaw_qpos(
    arm: Arm,
    desired_position: np.ndarray,
    *,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    wrist_delta_rad: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    saved_qpos = arm.d.qpos.copy()
    saved_qvel = arm.d.qvel.copy()
    saved_ctrl = arm.d.ctrl.copy()
    target = np.asarray(desired_position, dtype=float)
    target_rotation = _grasp_rotation(approach, closure_axis)
    reference = mujoco.mj_name2id(
        arm.m, mujoco.mjtObj.mjOBJ_GEOM, FIXED_JAW_REFERENCE_GEOM
    )
    if reference < 0:
        raise ExpertError(f"missing geom {FIXED_JAW_REFERENCE_GEOM}")
    reference_body = int(arm.m.geom_bodyid[reference])
    shoulder = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan")
    shoulder_position = np.asarray(arm.d.xanchor[shoulder], dtype=float)
    pan = float(
        np.arctan2(
            target[0] - shoulder_position[0],
            target[1] - shoulder_position[1],
        )
    )
    if wrist_delta_rad >= 0.0:
        roll_seed = -np.pi / 2.0 if closure_axis[0] >= 0.0 else np.pi / 2.0
    else:
        roll_seed = np.pi / 2.0 if closure_axis[0] >= 0.0 else -np.pi / 2.0
    current = arm.qpos()[:5]
    seeds = (
        current,
        np.array([pan, 0.35, 1.30, -1.55, roll_seed]),
        np.array([pan, -0.15, 1.50, -1.35, roll_seed]),
    )
    jacp = np.zeros((3, arm.m.nv), dtype=float)
    jacr = np.zeros((3, arm.m.nv), dtype=float)
    candidates: list[tuple[tuple[float, ...], np.ndarray, dict[str, float]]] = []
    needed_headroom = abs(float(wrist_delta_rad))

    def measure(qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arm.d.qpos[arm.qadr[:5]] = qpos
        arm.d.qpos[arm.qadr[5]] = arm.grip_rad(grip_pct)
        arm.d.qvel[:] = 0.0
        mujoco.mj_forward(arm.m, arm.d)
        position = np.asarray(arm.d.geom_xpos[reference], dtype=float).copy()
        rotation = np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
        return position, rotation.copy()

    def cost(position: np.ndarray, rotation: np.ndarray) -> float:
        position_error = target - position
        orientation_error = _rotation_error(rotation, target_rotation)
        return float(
            position_error @ position_error
            + GRASP_ROTATION_WEIGHT_M**2 * (orientation_error @ orientation_error)
        )

    try:
        for initial_seed in seeds:
            qpos = np.clip(
                np.asarray(initial_seed, dtype=float), arm.lo[:5], arm.hi[:5]
            )
            for _ in range(180):
                position, rotation = measure(qpos)
                position_error = target - position
                orientation_error = _rotation_error(rotation, target_rotation)
                mujoco.mj_jac(
                    arm.m,
                    arm.d,
                    jacp,
                    jacr,
                    position,
                    reference_body,
                )
                reference_jacobian = jacp[:, arm.dadr[:5]]
                mujoco.mj_jacSite(arm.m, arm.d, jacp, jacr, arm.tcp)
                rotation_jacobian = jacr[:, arm.dadr[:5]]
                jacobian = np.vstack(
                    [
                        reference_jacobian,
                        GRASP_ROTATION_WEIGHT_M * rotation_jacobian,
                    ]
                )
                error = np.concatenate(
                    [position_error, GRASP_ROTATION_WEIGHT_M * orientation_error]
                )
                system = jacobian.T @ jacobian + 0.012**2 * np.eye(5)
                step = np.linalg.solve(system, jacobian.T @ error)
                maximum = float(np.max(np.abs(step)))
                if maximum > 0.12:
                    step *= 0.12 / maximum
                base_cost = cost(position, rotation)
                scale = 1.0
                accepted = False
                while scale >= 1.0 / 32.0:
                    trial = np.clip(qpos + scale * step, arm.lo[:5], arm.hi[:5])
                    trial_position, trial_rotation = measure(trial)
                    if cost(trial_position, trial_rotation) < base_cost:
                        qpos = trial
                        accepted = True
                        break
                    scale *= 0.5
                if not accepted or float(np.max(np.abs(scale * step))) < 1e-6:
                    break

            position, rotation = measure(qpos)
            position_error = float(np.linalg.norm(position - target))
            finger_forward = rotation @ FINGER_FORWARD_LOCAL
            closure_world = rotation @ GRIPPER_CLOSURE_LOCAL
            approach_unit = _unit(approach)
            closure_unit = _unit(closure_axis)
            approach_error = float(
                np.arccos(np.clip(np.dot(finger_forward, approach_unit), -1.0, 1.0))
            )
            closure_error = float(
                np.arccos(np.clip(np.dot(closure_world, closure_unit), -1.0, 1.0))
            )
            horizontal_tilt = float(
                np.arcsin(np.clip(abs(finger_forward[2]), 0.0, 1.0))
            )
            rotation_error = _rotation_angle(rotation, target_rotation)
            headroom = _wrist_headroom(qpos, arm, wrist_delta_rad)
            diagnostics = {
                "fixed_jaw_error_m": position_error,
                "approach_error_rad": approach_error,
                "closure_axis_error_rad": closure_error,
                "horizontal_tilt_rad": horizontal_tilt,
                "rotation_error_rad": rotation_error,
                "wrist_headroom_rad": headroom,
                "closure_axis_x": float(closure_world[0]),
                "closure_axis_y": float(closure_world[1]),
                "closure_axis_z": float(closure_world[2]),
            }
            headroom_violation = max(0.0, needed_headroom - headroom)
            rank = (
                float(position_error > GRASP_POSITION_LIMIT_M),
                headroom_violation,
                position_error,
                rotation_error,
                float(np.linalg.norm(qpos - current)),
            )
            candidates.append((rank, qpos.copy(), diagnostics))
        _, qpos, diagnostics = min(candidates, key=lambda item: item[0])
        return qpos, diagnostics
    finally:
        arm.d.qpos[:] = saved_qpos
        arm.d.qvel[:] = saved_qvel
        arm.d.ctrl[:] = saved_ctrl
        mujoco.mj_forward(arm.m, arm.d)


def _goto_fixed_jaw(
    arm: Arm,
    recorder: Any,
    stage: str,
    desired_position: np.ndarray,
    *,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    frames: int = 40,
    wrist_delta_rad: float = 0.0,
    enforce_side_pose: bool = True,
) -> dict[str, float]:
    qpos, diagnostics = _fixed_jaw_qpos(
        arm,
        desired_position,
        approach=approach,
        closure_axis=closure_axis,
        grip_pct=grip_pct,
        wrist_delta_rad=wrist_delta_rad,
    )
    position_limit = GRASP_POSITION_LIMIT_M if enforce_side_pose else 0.010
    if diagnostics["fixed_jaw_error_m"] > position_limit:
        raise ExpertError(
            f"{stage} fixed-jaw IK error {diagnostics['fixed_jaw_error_m']:.4f} m"
        )
    if (
        enforce_side_pose
        and diagnostics["approach_error_rad"] > SIDE_APPROACH_LIMIT_RAD
    ):
        raise ExpertError(
            f"{stage} side-approach error "
            f"{np.rad2deg(diagnostics['approach_error_rad']):.1f} deg"
        )
    if (
        enforce_side_pose
        and diagnostics["closure_axis_error_rad"] > SIDE_APPROACH_LIMIT_RAD
    ):
        raise ExpertError(
            f"{stage} X closure-axis error "
            f"{np.rad2deg(diagnostics['closure_axis_error_rad']):.1f} deg"
        )
    if (
        enforce_side_pose
        and diagnostics["horizontal_tilt_rad"] > SIDE_APPROACH_TILT_LIMIT_RAD
    ):
        raise ExpertError(
            f"{stage} finger tilt "
            f"{np.rad2deg(diagnostics['horizontal_tilt_rad']):.1f} deg"
        )
    if diagnostics["wrist_headroom_rad"] < abs(wrist_delta_rad) - 1e-4:
        raise ExpertError(f"{stage} lacks wrist headroom for the requested turn")
    _stage(recorder, stage)
    arm.move_ctrl(np.array([*qpos, arm.grip_rad(grip_pct)]), frames)
    return diagnostics


def _side_roll(arm: Arm, pinch_axis: np.ndarray) -> float:
    roll, _ = arm.roll_for_axis(pinch_axis, arm.qpos(), signed=False)
    return float(roll)


def _goto_tcp(
    arm: Arm,
    recorder: Any,
    stage: str,
    position: np.ndarray,
    *,
    grip_pct: float,
    approach: np.ndarray = APPROACH,
    frames: int = 45,
    roll: float | None = None,
    limit_m: float = TCP_POSITION_LIMIT_M,
) -> float:
    _stage(recorder, stage)
    if roll is None:
        roll = _side_roll(arm, PINCH_X)
    residual = arm.goto(
        position,
        roll,
        grip_pct=grip_pct,
        frames=frames,
        approach=approach,
    )
    if residual > limit_m:
        raise ExpertError(f"{stage} TCP residual {residual:.4f} m")
    return float(residual)


def _set_grip(arm: Arm, recorder: Any, stage: str, grip_pct: float, frames: int = 20) -> None:
    _stage(recorder, stage)
    target = arm.d.ctrl[arm.aids].copy()
    target[5] = arm.grip_rad(grip_pct)
    arm.move_ctrl(target, frames)


def _grip(
    arm: Arm,
    recorder: Any,
    stage: str,
    body_name: str,
    *,
    pinch_axis: np.ndarray,
    start_pct: float,
    minimum_contact_force_n: float = 0.02,
    minimum_normal_alignment: float = 0.25,
) -> bool:
    _stage(recorder, stage)
    return arm.close_until_contact(
        [body_name],
        min_pct=0.0,
        start_pct=start_pct,
        squeeze_pct=8.0,
        max_frames=80,
        pinch_axis=pinch_axis,
        minimum_contact_force_n=minimum_contact_force_n,
        minimum_normal_alignment=minimum_normal_alignment,
    )


def _jog(
    arm: Arm,
    recorder: Any,
    stage: str,
    direction: np.ndarray,
    distance_m: float,
    *,
    step_m: float = 0.002,
    frames: int = 4,
) -> None:
    if distance_m <= 1e-5:
        return
    _stage(recorder, stage)
    arm.jog(_unit(direction), float(distance_m), step_m=step_m, frames=frames)


def _follow_positions(
    arm: Arm,
    recorder: Any,
    stage: str,
    positions: np.ndarray,
    *,
    step_m: float = 0.002,
    frames: int = 5,
) -> None:
    previous = arm.tcp_pos()
    for index, target in enumerate(positions):
        delta = np.asarray(target, dtype=float) - previous
        distance = float(np.linalg.norm(delta))
        _stage(recorder, f"{stage}_{index}")
        if distance > 1e-4:
            arm.jog(delta, distance, step_m=step_m, frames=frames)
        previous = arm.tcp_pos()


def _door_hinge(env: Any) -> np.ndarray:
    return _body(env, "microwave_right_door")


def _door_tangent(env: Any, *, opening: bool) -> np.ndarray:
    handle = _site(env, "microwave_door_handle_site")
    radial = handle - _door_hinge(env)
    tangent = np.array([-radial[1], radial[0], 0.0], dtype=float)
    if not opening:
        tangent = -tangent
    return _unit(tangent)


def _drive_door_arc(
    env: Any,
    arm: Arm,
    recorder: Any,
    stage: str,
    *,
    opening: bool,
    target_rad: float,
    step_m: float = 0.012,
    max_steps: int = 28,
) -> None:
    for index in range(max_steps):
        angle = joint_position(env, "microwave_right_door_joint")
        reached = angle >= target_rad if opening else angle <= target_rad
        if reached:
            return
        _jog(
            arm,
            recorder,
            f"{stage}_{index}",
            _door_tangent(env, opening=opening),
            step_m,
        )


def _return_home(
    arm: Arm,
    recorder: Any,
    *,
    jog_step_m: float = 0.004,
    jog_frames: int = 4,
    home_frames: int = RETURN_HOME_FRAMES,
    smooth: bool = False,
) -> None:
    if smooth:
        start = arm.tcp_pos()
        _follow_positions(
            arm,
            recorder,
            "return_home_clearance",
            np.array(
                [
                    start - 0.020 * APPROACH + 0.025 * UP,
                    start - 0.045 * APPROACH + 0.045 * UP,
                    start - 0.070 * APPROACH + 0.060 * UP,
                    start - RETURN_HOME_RETRACT_M * APPROACH + RETURN_HOME_LIFT_M * UP,
                ]
            ),
            step_m=jog_step_m,
            frames=jog_frames,
        )
        start_ctrl = arm.d.ctrl[arm.aids].copy()
        segment_frames = home_frames // 5
        for index in range(1, 6):
            progress = index / 5.0
            eased = progress * progress * (3.0 - 2.0 * progress)
            target = (1.0 - eased) * start_ctrl + eased * ROBOT_INITIAL_QPOS_RAD
            _stage(recorder, f"return_home_pose_{index}")
            arm.move_ctrl(target, segment_frames)
        return
    _stage(recorder, "return_home_lift")
    arm.jog(UP, RETURN_HOME_LIFT_M, step_m=jog_step_m, frames=jog_frames)
    _stage(recorder, "return_home_retract")
    arm.jog(
        -APPROACH,
        RETURN_HOME_RETRACT_M,
        step_m=jog_step_m,
        frames=jog_frames,
    )
    _stage(recorder, "return_home")
    arm.move_ctrl(ROBOT_INITIAL_QPOS_RAD, home_frames)


def wrist_only_target(
    current_ctrl: np.ndarray,
    wrist_delta_rad: float,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    target = np.asarray(current_ctrl, dtype=float).copy()
    requested = target[4] + float(wrist_delta_rad)
    if requested < low[4] or requested > high[4]:
        raise ExpertError("90-degree wrist rotation exceeds the actuator range")
    target[4] = requested
    return target


def _knob_roll(arm: Arm, pinch_axis: np.ndarray, wrist_delta_rad: float) -> float:
    """Pick a pinch-aligned wrist roll that still has 90° of travel."""

    if wrist_delta_rad >= 0.0:
        roll, _ = arm.roll_for_axis(
            pinch_axis,
            arm.qpos(),
            hi=float(arm.hi[4] - wrist_delta_rad),
            signed=True,
        )
    else:
        roll, _ = arm.roll_for_axis(
            pinch_axis,
            arm.qpos(),
            lo=float(arm.lo[4] - wrist_delta_rad),
            signed=True,
        )
    return float(roll)


def _knob_expert(
    env: Any, arm: Arm, recorder: Any, spec: KnobStrategy
) -> dict[str, Any]:
    knob = _site(env, "microwave_lever_grasp_site")
    wrist_delta = spec.wrist_delta_rad
    pinch = np.asarray(spec.pinch_axis, dtype=float)
    roll = _knob_roll(arm, pinch, wrist_delta)
    waypoint_residual = _goto_tcp(
        arm,
        recorder,
        "knob_safe_waypoint",
        knob - spec.waypoint_standoff_m * APPROACH + spec.waypoint_lift_m * UP,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=55,
        limit_m=0.018,
    )
    pregrasp_residual = _goto_tcp(
        arm,
        recorder,
        "knob_pregrasp",
        knob - spec.pregrasp_standoff_m * APPROACH,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=50,
    )
    grasp_residual = _goto_tcp(
        arm,
        recorder,
        "knob_grasp",
        knob,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=35,
    )
    grasped = _grip(
        arm,
        recorder,
        "knob_close",
        "microwave_lever",
        pinch_axis=pinch,
        start_pct=spec.approach_grip_pct,
        minimum_contact_force_n=0.0,
        minimum_normal_alignment=0.0,
    )
    if not grasped:
        _set_grip(arm, recorder, "knob_forced_close", spec.grasp_grip_pct, frames=18)
        grasped = False
    before = arm.d.ctrl[arm.aids].copy()
    target = wrist_only_target(before, wrist_delta, arm.lo, arm.hi)
    direction = "clockwise" if wrist_delta >= 0.0 else "counterclockwise"
    _stage(recorder, f"knob_wrist_{direction}_90")
    arm.move_ctrl(target, 140)
    other_joint_command_error = float(np.max(np.abs(target[:4] - before[:4])))
    _set_grip(arm, recorder, "knob_release", 100.0)
    _jog(arm, recorder, "knob_clearance_drop", -UP, spec.clearance_drop_m)
    _jog(arm, recorder, "knob_clearance_direct_retract", -APPROACH, spec.clearance_retract_m)
    return {
        "route": spec.route,
        "grasped": grasped,
        "commanded_wrist_delta_rad": float(target[4] - before[4]),
        "other_joint_command_error_rad": other_joint_command_error,
        "pose_diagnostics": {
            "waypoint_residual_m": waypoint_residual,
            "pregrasp_residual_m": pregrasp_residual,
            "grasp_residual_m": grasp_residual,
        },
    }


def _open_door_expert(
    env: Any, arm: Arm, recorder: Any, spec: DoorOpenStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_door_handle_site")
    roll = _side_roll(arm, PINCH_X)
    _goto_tcp(
        arm,
        recorder,
        "door_handle_waypoint",
        handle - spec.approach_standoff_m * APPROACH + spec.approach_lift_m * UP,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=50,
        limit_m=0.028,
    )
    insert = _goto_tcp(
        arm,
        recorder,
        "door_handle_straddle",
        handle + 0.012 * APPROACH,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=45,
    )
    _grip(
        arm,
        recorder,
        "door_handle_hook",
        "microwave_right_door",
        pinch_axis=PINCH_X,
        start_pct=spec.approach_grip_pct,
        minimum_contact_force_n=0.0,
        minimum_normal_alignment=0.0,
    )
    _set_grip(arm, recorder, "door_handle_pinch", spec.hook_grip_pct, frames=10)
    _jog(arm, recorder, "door_unlatch", np.array([0.42, -0.91, 0.0]), 0.055)
    ctrl = arm.d.ctrl[arm.aids].copy()
    start_pan = float(ctrl[0])
    for index, pan in enumerate(
        np.linspace(start_pan, min(start_pan + 1.10, float(arm.hi[0])), 16)
    ):
        ctrl[0] = pan
        _stage(recorder, f"door_pan_sweep_{index}")
        arm.move_ctrl(ctrl, 12)
    _jog(arm, recorder, "door_opening_impulse", np.array([0.50, -0.85, 0.0]), 0.160)
    _jog(arm, recorder, "door_opening_extend", np.array([1.0, -0.10, 0.0]), 0.080)
    _drive_door_arc(
        env,
        arm,
        recorder,
        "door_handle_arc_pull",
        opening=True,
        target_rad=spec.sweep_target_rad,
        step_m=0.015,
        max_steps=16,
    )
    _set_grip(arm, recorder, "door_release", 80.0, frames=12)
    _jog(arm, recorder, "door_retreat_back", -APPROACH, 0.100)
    _jog(arm, recorder, "door_retreat_up", UP, 0.050)
    return {
        "route": spec.route,
        "grasped": False,
        "insert_residual_m": insert,
        "final_door_angle_rad": joint_position(env, "microwave_right_door_joint"),
    }


def _close_door_expert(
    env: Any, arm: Arm, recorder: Any, spec: DoorCloseStrategy
) -> dict[str, Any]:
    start = joint_position(env, "microwave_right_door_joint")
    handle = _site(env, "microwave_door_handle_site")
    contact = handle + spec.push_offset_m * _door_outward_normal(start)
    roll = _side_roll(arm, PINCH_X)
    _goto_tcp(
        arm,
        recorder,
        "door_close_lift",
        np.array([0.0, 0.15, 0.18]),
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=40,
        limit_m=0.030,
    )
    _goto_tcp(
        arm,
        recorder,
        "door_close_clearance",
        np.array([0.25, 0.08, 0.18]),
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=45,
        limit_m=0.030,
    )
    _goto_tcp(
        arm,
        recorder,
        "door_close_waypoint",
        np.array([contact[0], 0.08, contact[2] + 0.040]),
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=35,
        limit_m=0.030,
    )
    approach = _goto_tcp(
        arm,
        recorder,
        "door_close_contact",
        contact,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=40,
        limit_m=0.028,
    )
    start = joint_position(env, "microwave_right_door_joint")
    angles = np.linspace(start - np.deg2rad(4.0), spec.sweep_target_rad, 20)
    targets = []
    for angle in angles:
        site = _site_at_joint(
            env,
            "microwave_door_handle_site",
            "microwave_right_door_joint",
            float(max(angle, 0.0)),
        )
        targets.append(site + spec.push_offset_m * _door_outward_normal(float(angle)))
    _follow_positions(arm, recorder, "door_panel_push_close", np.array(targets))
    _drive_door_arc(
        env,
        arm,
        recorder,
        "door_close_finish",
        opening=False,
        target_rad=spec.sweep_target_rad,
        step_m=0.012,
        max_steps=16,
    )
    closed_handle = _site_at_joint(
        env, "microwave_door_handle_site", "microwave_right_door_joint", 0.0
    )
    _goto_tcp(
        arm,
        recorder,
        "door_close_latch",
        closed_handle + spec.push_offset_m * _door_outward_normal(0.0),
        grip_pct=spec.approach_grip_pct,
        frames=30,
        limit_m=0.030,
    )
    _jog(arm, recorder, "door_close_press", APPROACH, 0.055)
    _jog(arm, recorder, "door_close_retreat", -APPROACH, 0.040)
    return {
        "route": spec.route,
        "grasped": False,
        "contact_residual_m": approach,
        "final_door_angle_rad": joint_position(env, "microwave_right_door_joint"),
    }


def _pull_drawer_expert(
    env: Any, arm: Arm, recorder: Any, spec: DrawerPullStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_drawer_handle_site")
    roll = _side_roll(arm, PINCH_X)
    _goto_tcp(
        arm,
        recorder,
        "drawer_pull_clearance",
        handle - 0.050 * APPROACH + spec.lift_m * UP,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=50,
        limit_m=0.025,
    )
    above = _goto_tcp(
        arm,
        recorder,
        "drawer_handle_above",
        handle - 0.010 * APPROACH + 0.050 * UP,
        grip_pct=spec.approach_grip_pct,
        roll=roll,
        frames=40,
        limit_m=0.025,
    )
    insert = _goto_tcp(
        arm,
        recorder,
        "drawer_handle_over_lip",
        handle + 0.025 * APPROACH + 0.050 * UP,
        grip_pct=spec.hook_grip_pct,
        roll=roll,
        frames=40,
        limit_m=0.030,
    )
    _jog(arm, recorder, "drawer_hook_descend", -UP, 0.045)
    _set_grip(arm, recorder, "drawer_handle_hook", spec.hook_grip_pct, frames=12)
    _jog(arm, recorder, "drawer_hook_pull", -APPROACH, spec.pull_m + 0.060)
    if joint_position(env, "microwave_drawer_joint") < 0.090:
        _jog(arm, recorder, "drawer_hook_pull_extra", -APPROACH, 0.050)
    _set_grip(arm, recorder, "drawer_release", 80.0, frames=12)
    _jog(arm, recorder, "drawer_retreat_up", UP, 0.055)
    _jog(arm, recorder, "drawer_retreat_back", -APPROACH, 0.040)
    return {
        "route": spec.route,
        "grasped": False,
        "insert_residual_m": insert,
        "above_residual_m": above,
        "final_drawer_extension_m": joint_position(env, "microwave_drawer_joint"),
    }


def _push_drawer_expert(
    env: Any, arm: Arm, recorder: Any, spec: DrawerPushStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_drawer_handle_site")
    contact = handle - spec.push_offset_m * APPROACH
    roll = _side_roll(arm, PINCH_X)
    _goto_tcp(
        arm,
        recorder,
        "drawer_push_clearance",
        contact - 0.050 * APPROACH + spec.lift_m * UP,
        grip_pct=spec.push_grip_pct,
        roll=roll,
        frames=50,
        limit_m=0.030,
    )
    approach = _goto_tcp(
        arm,
        recorder,
        "drawer_front_face_contact",
        contact,
        grip_pct=spec.push_grip_pct,
        roll=roll,
        frames=40,
    )
    _jog(arm, recorder, "drawer_front_face_push", APPROACH, spec.push_m)
    _jog(arm, recorder, "drawer_push_retreat", -APPROACH, 0.040)
    _jog(arm, recorder, "drawer_push_retreat_up", UP, 0.040)
    return {
        "route": spec.route,
        "grasped": False,
        "contact_residual_m": approach,
        "final_drawer_extension_m": joint_position(env, "microwave_drawer_joint"),
    }


def _place_tiramisu_expert(
    env: Any, arm: Arm, recorder: Any, spec: PlaceTiramisuStrategy
) -> dict[str, Any]:
    cake = _body(env, "tiramisu")
    interior = _site(env, "microwave_drawer_interior_site")
    handle_top = _site(env, "microwave_drawer_handle_top_site")
    contact = cake.copy()
    contact[0] -= spec.grasp_half_width_m
    contact[2] = cake[2]
    grasp_approach = np.asarray(spec.approach_axis, dtype=float)
    _goto_fixed_jaw(
        arm,
        recorder,
        "tiramisu_top_down_pregrasp",
        contact + spec.pregrasp_lift_m * UP,
        approach=grasp_approach,
        closure_axis=PINCH_X,
        grip_pct=spec.approach_grip_pct,
        frames=60,
        enforce_side_pose=False,
    )
    grasp_diag = _goto_fixed_jaw(
        arm,
        recorder,
        "tiramisu_top_down_grasp",
        contact,
        approach=grasp_approach,
        closure_axis=PINCH_X,
        grip_pct=spec.approach_grip_pct,
        frames=70,
        enforce_side_pose=False,
    )
    descend = grasp_diag["fixed_jaw_error_m"]
    grasped = _grip(
        arm,
        recorder,
        "tiramisu_close",
        "tiramisu",
        pinch_axis=PINCH_X,
        start_pct=spec.approach_grip_pct,
        minimum_contact_force_n=0.0,
        minimum_normal_alignment=0.0,
    )
    if not grasped:
        raise ExpertError("tiramisu did not contact both gripper pads")
    _set_grip(arm, recorder, "tiramisu_squeeze", spec.grasp_grip_pct, frames=8)
    _jog(
        arm,
        recorder,
        "tiramisu_lift",
        UP,
        spec.transport_lift_m,
        step_m=0.004,
        frames=3,
    )
    if float(_body(env, "tiramisu")[2]) < cake[2] + 0.008:
        _set_grip(arm, recorder, "tiramisu_squeeze_retry", 0.0, frames=12)
        _jog(arm, recorder, "tiramisu_lift_retry", UP, 0.050)
        if float(_body(env, "tiramisu")[2]) < cake[2] + 0.008:
            raise ExpertError("tiramisu did not lift clear of the table")
    high = max(float(arm.tcp_pos()[2]), 0.16)
    place = interior.copy()
    place[1] -= spec.release_front_offset_m
    tcp = arm.tcp_pos()
    _follow_positions(
        arm,
        recorder,
        "tiramisu_loaded_transport_fast",
        np.array(
            [
                [tcp[0], tcp[1], high],
                [tcp[0], 0.180, high],
                [place[0], 0.180, high],
            ]
        ),
        step_m=0.008,
        frames=4,
    )
    release_tcp_z = handle_top[2] + spec.maximum_release_height_above_handle_top_m
    _jog(
        arm,
        recorder,
        "tiramisu_release_approach",
        -UP,
        max(0.0, float(arm.tcp_pos()[2] - release_tcp_z)),
    )
    lowered = arm.tcp_pos()
    _follow_positions(
        arm,
        recorder,
        "tiramisu_loaded_insert",
        np.array([[place[0], place[1], lowered[2]]]),
        step_m=0.004,
        frames=3,
    )
    release_height_error = float(arm.tcp_pos()[2] - release_tcp_z)
    if release_height_error > 0.001:
        _jog(
            arm,
            recorder,
            "tiramisu_release_height_correction",
            -UP,
            release_height_error,
        )
    release_height_above_handle_top = float(arm.tcp_pos()[2] - handle_top[2])
    _set_grip(arm, recorder, "tiramisu_release", 100.0, frames=12)
    _jog(
        arm,
        recorder,
        "tiramisu_retreat_back",
        -APPROACH,
        0.050,
        step_m=0.008,
        frames=2,
    )
    _jog(
        arm,
        recorder,
        "tiramisu_retreat",
        UP,
        spec.retreat_lift_m,
        step_m=0.008,
        frames=2,
    )
    return {
        "route": spec.route,
        "grasped": bool(grasped),
        "grasp_residual_m": descend,
        "release_height_above_handle_top_m": release_height_above_handle_top,
    }


_EXPERTS: dict[str, Callable[[Any, Arm, Any, Any], dict[str, Any]]] = {
    "turn_knob_left_to_right": _knob_expert,
    "turn_knob_right_to_left": _knob_expert,
    "open_door": _open_door_expert,
    "close_door": _close_door_expert,
    "pull_drawer": _pull_drawer_expert,
    "push_drawer": _push_drawer_expert,
    "place_tiramisu_in_drawer": _place_tiramisu_expert,
}


def execute_expert(env: Any, spec: MicrowaveTaskSpec, recorder: Any) -> dict[str, Any]:
    try:
        expert = _EXPERTS[spec.task_id]
    except KeyError as error:
        raise ValueError(f"unsupported microwave task {spec.task_id!r}") from error
    policy = strategy_for_task(spec.task_id)
    arm = Arm(env.model, env.data, recorder)
    arm.step_frames(SETTLE_FRAMES)
    initial = None
    if spec.task_id in JOINT_BY_TASK:
        initial = joint_position(env, JOINT_BY_TASK[spec.task_id])
    route = expert(env, arm, recorder, policy)
    if spec.task_id == "place_tiramisu_in_drawer":
        completed = evaluate_task(env, spec)
    else:
        completed = evaluate_task(env, spec, initial_position=initial)
    if spec.task_id == "place_tiramisu_in_drawer":
        _return_home(
            arm,
            recorder,
            jog_step_m=0.008,
            jog_frames=2,
            home_frames=60,
            smooth=True,
        )
    else:
        _return_home(arm, recorder)
    _stage(recorder, "final_settle")
    arm.step_frames(SETTLE_FRAMES)
    if spec.task_id == "place_tiramisu_in_drawer":
        final = evaluate_task(env, spec)
    else:
        final = evaluate_task(env, spec, initial_position=initial)
    home_error = float(np.max(np.abs(arm.qpos() - ROBOT_INITIAL_QPOS_RAD)))
    return {
        **route,
        "completion_evaluation": completed,
        "evaluation": final,
        "home_error_rad": home_error,
    }


__all__ = ["ExpertError", "execute_expert", "wrist_only_target"]
