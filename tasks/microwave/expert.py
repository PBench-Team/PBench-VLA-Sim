"""Scripted S2 experts for eleven tasks composed from seven microwave atoms."""

from __future__ import annotations

from typing import Any, Callable

import mujoco
import numpy as np

from tasks.common.arm import Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.microwave.catalog import MicrowaveTaskSpec, get_task
from tasks.microwave.strategy import (
    DoorCloseStrategy,
    DoorOpenStrategy,
    DrawerPullStrategy,
    DrawerPushStrategy,
    KnobStrategy,
    PlaceTiramisuStrategy,
    strategy_for_task,
)
from tasks.microwave.success import (
    DRAWER_CLOSED_MAX_M,
    JOINT_BY_TASK,
    KNOB_LEFT_MAX_RAD,
    evaluate_task,
    joint_position,
)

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
DOOR_DRAWER_APPROACH_FRAMES = 40
DOOR_DRAWER_CONTACT_FRAMES = 30
DOOR_CLOSE_CONTACT_FRAMES = 40
DOOR_DRAWER_JOG_STEP_M = 0.003
DOOR_DRAWER_JOG_FRAMES = 3
DOOR_OPEN_SWEEP_WAYPOINT_FRAMES = 4
DOOR_CLOSE_SWEEP_WAYPOINT_FRAMES = 6
DOOR_HANDLE_TRANSFER_STANDOFF_M = 0.180
DOOR_HANDLE_WAYPOINT_STANDOFF_M = 0.050
FAST_RETURN_JOG_STEP_M = 0.006
FAST_RETURN_JOG_FRAMES = 2
DOOR_DRAWER_RETURN_HOME_FRAMES = 90
DRAWER_RETURN_HOME_FRAMES = 60
KNOB_RETURN_HOME_FRAMES = 60
KNOB_RELEASE_JOG_STEP_M = 0.004
KNOB_RELEASE_JOG_FRAMES = 2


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


def _door_inboard_axis(angle_rad: float) -> np.ndarray:
    """Direction within the panel from its free edge toward the hinge."""

    return np.array(
        [float(np.cos(angle_rad)), float(np.sin(angle_rad)), 0.0],
        dtype=float,
    )


def _grasp_rotation(approach: np.ndarray, closure_axis: np.ndarray) -> np.ndarray:
    local_z = _unit(approach)
    closure = _unit(closure_axis)
    closure -= float(np.dot(closure, local_z)) * local_z
    closure = _unit(closure)
    local_x = -closure
    local_y = _unit(np.cross(local_z, local_x))
    return np.column_stack([local_x, local_y, local_z])


def _rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    return 0.5 * sum(np.cross(current[:, axis], target[:, axis]) for axis in range(3))


def _rotation_angle(current: np.ndarray, target: np.ndarray) -> float:
    cosine = np.clip((np.trace(target.T @ current) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


def _wrist_headroom(qpos: np.ndarray, arm: Arm, wrist_delta_rad: float) -> float:
    if wrist_delta_rad >= 0.0:
        return float(arm.hi[4] - qpos[4])
    return float(qpos[4] - arm.lo[4])


def _reference_geom_qpos(
    arm: Arm,
    desired_position: np.ndarray,
    *,
    reference_geom_name: str,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    wrist_delta_rad: float = 0.0,
    fixed_wrist_roll_rad: float | None = None,
    current_seed_only: bool = False,
    seed_qpos_rad: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    saved_qpos = arm.d.qpos.copy()
    saved_qvel = arm.d.qvel.copy()
    saved_ctrl = arm.d.ctrl.copy()
    target = np.asarray(desired_position, dtype=float)
    target_rotation = _grasp_rotation(approach, closure_axis)
    reference = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_GEOM, reference_geom_name)
    if reference < 0:
        raise ExpertError(f"missing geom {reference_geom_name}")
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
    if seed_qpos_rad is None:
        current = arm.qpos()[:5].copy()
    else:
        current = np.asarray(seed_qpos_rad, dtype=float).copy()
        if current.shape != (5,):
            raise ExpertError("reference IK seed must contain five arm joints")
    active_joints = np.arange(5)
    if fixed_wrist_roll_rad is not None:
        if not arm.lo[4] <= fixed_wrist_roll_rad <= arm.hi[4]:
            raise ExpertError("fixed wrist roll exceeds the actuator range")
        current[4] = fixed_wrist_roll_rad
        roll_seed = fixed_wrist_roll_rad
        active_joints = np.arange(4)
    generic_seeds = (
        np.array([pan, 0.35, 1.30, -1.55, roll_seed]),
        np.array([pan, -0.15, 1.50, -1.35, roll_seed]),
    )
    seeds = (current,) if current_seed_only else (current, *generic_seeds)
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
            if fixed_wrist_roll_rad is not None:
                qpos[4] = fixed_wrist_roll_rad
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
                reference_jacobian = jacp[:, arm.dadr[active_joints]]
                mujoco.mj_jacSite(arm.m, arm.d, jacp, jacr, arm.tcp)
                rotation_jacobian = jacr[:, arm.dadr[active_joints]]
                jacobian = np.vstack(
                    [
                        reference_jacobian,
                        GRASP_ROTATION_WEIGHT_M * rotation_jacobian,
                    ]
                )
                error = np.concatenate(
                    [position_error, GRASP_ROTATION_WEIGHT_M * orientation_error]
                )
                system = jacobian.T @ jacobian + 0.012**2 * np.eye(len(active_joints))
                step = np.linalg.solve(system, jacobian.T @ error)
                maximum = float(np.max(np.abs(step)))
                if maximum > 0.12:
                    step *= 0.12 / maximum
                base_cost = cost(position, rotation)
                scale = 1.0
                accepted = False
                while scale >= 1.0 / 32.0:
                    trial = qpos.copy()
                    trial[active_joints] = np.clip(
                        qpos[active_joints] + scale * step,
                        arm.lo[active_joints],
                        arm.hi[active_joints],
                    )
                    if fixed_wrist_roll_rad is not None:
                        trial[4] = fixed_wrist_roll_rad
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
                "reference_error_m": position_error,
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


def _goto_reference_geom(
    arm: Arm,
    recorder: Any,
    stage: str,
    desired_position: np.ndarray,
    *,
    reference_geom_name: str = FIXED_JAW_REFERENCE_GEOM,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    frames: int = 40,
    wrist_delta_rad: float = 0.0,
    fixed_wrist_roll_rad: float | None = None,
    current_seed_only: bool = False,
    seed_qpos_rad: np.ndarray | None = None,
    enforce_side_pose: bool = True,
    position_limit_m: float | None = None,
) -> dict[str, float]:
    qpos, diagnostics = _reference_geom_qpos(
        arm,
        desired_position,
        reference_geom_name=reference_geom_name,
        approach=approach,
        closure_axis=closure_axis,
        grip_pct=grip_pct,
        wrist_delta_rad=wrist_delta_rad,
        fixed_wrist_roll_rad=fixed_wrist_roll_rad,
        current_seed_only=current_seed_only,
        seed_qpos_rad=seed_qpos_rad,
    )
    if position_limit_m is None:
        position_limit = GRASP_POSITION_LIMIT_M if enforce_side_pose else 0.010
    else:
        position_limit = float(position_limit_m)
    if diagnostics["reference_error_m"] > position_limit:
        raise ExpertError(
            f"{stage} {reference_geom_name} IK error "
            f"{diagnostics['reference_error_m']:.4f} m"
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


def _set_grip(
    arm: Arm, recorder: Any, stage: str, grip_pct: float, frames: int = 20
) -> None:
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
    squeeze_pct: float = 8.0,
    minimum_contact_force_n: float = 0.02,
    minimum_normal_alignment: float = 0.25,
) -> bool:
    _stage(recorder, stage)
    return arm.close_until_contact(
        [body_name],
        min_pct=0.0,
        start_pct=start_pct,
        squeeze_pct=squeeze_pct,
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
            step_m=DOOR_DRAWER_JOG_STEP_M,
            frames=DOOR_DRAWER_JOG_FRAMES,
        )


def _follow_door_edge_reference(
    env: Any,
    arm: Arm,
    recorder: Any,
    stage: str,
    *,
    opening: bool,
    target_rad: float,
    reference_geom_name: str,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    wrist_roll_rad: float,
    contact_offset_m: float,
    waypoints: int,
    waypoint_frames: int,
) -> float:
    start = joint_position(env, "microwave_right_door_joint")
    maximum_error = 0.0
    for index, angle in enumerate(np.linspace(start, target_rad, waypoints + 1)[1:]):
        edge = _site_at_joint(
            env,
            "microwave_door_upper_left_site",
            "microwave_right_door_joint",
            float(angle),
        )
        side = -1.0 if opening else 1.0
        contact = edge + side * contact_offset_m * _door_outward_normal(float(angle))
        diagnostics = _goto_reference_geom(
            arm,
            recorder,
            f"{stage}_{index}",
            contact,
            reference_geom_name=reference_geom_name,
            approach=approach,
            closure_axis=closure_axis,
            grip_pct=grip_pct,
            fixed_wrist_roll_rad=wrist_roll_rad,
            current_seed_only=True,
            frames=waypoint_frames,
            enforce_side_pose=False,
        )
        maximum_error = max(maximum_error, diagnostics["reference_error_m"])
    return maximum_error


def _drive_drawer_closed(
    env: Any,
    arm: Arm,
    recorder: Any,
    stage: str,
    *,
    target_m: float = DRAWER_CLOSED_MAX_M,
    step_m: float = 0.004,
    max_steps: int = 32,
    settle_frames: int = 0,
) -> None:
    """Push only until the drawer reaches its closed success threshold."""

    for index in range(max_steps):
        if joint_position(env, "microwave_drawer_joint") <= target_m:
            if settle_frames:
                _stage(recorder, f"{stage}_settle")
                arm.step_frames(settle_frames)
                if joint_position(env, "microwave_drawer_joint") <= target_m:
                    return
        _jog(
            arm,
            recorder,
            f"{stage}_{index}",
            APPROACH,
            step_m,
            frames=2,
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


def _set_wrist_roll(
    arm: Arm,
    recorder: Any,
    stage: str,
    wrist_roll_rad: float,
    *,
    frames: int,
) -> tuple[float, float]:
    before = arm.d.ctrl[arm.aids].copy()
    if not arm.lo[4] <= wrist_roll_rad <= arm.hi[4]:
        raise ExpertError("wrist roll exceeds the actuator range")
    target = before.copy()
    target[4] = wrist_roll_rad
    _stage(recorder, stage)
    arm.move_ctrl(target, frames)
    other_joint_error = float(np.max(np.abs(target[:4] - before[:4])))
    return float(target[4] - before[4]), other_joint_error


def _data_aligned_knob_target(
    env: Any,
    arm: Arm,
    spec: KnobStrategy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map a real keyframe branch onto the simulated knob depth."""

    if spec.data_grasp_seed_qpos_rad is None:
        raise ExpertError("data-aligned knob target requires a joint seed")
    seed = np.asarray(spec.data_grasp_seed_qpos_rad, dtype=float)
    if seed.shape != (5,):
        raise ExpertError("data-aligned knob seed must contain five arm joints")
    scratch = mujoco.MjData(arm.m)
    scratch.qpos[:] = arm.d.qpos
    scratch.qpos[arm.qadr[:5]] = seed
    scratch.qpos[arm.qadr[5]] = arm.grip_rad(spec.approach_grip_pct)
    scratch.qvel[:] = 0.0
    mujoco.mj_forward(arm.m, scratch)

    reference = mujoco.mj_name2id(
        arm.m, mujoco.mjtObj.mjOBJ_GEOM, FIXED_JAW_REFERENCE_GEOM
    )
    if reference < 0:
        raise ExpertError("missing fixed-jaw reference geometry")
    center = _site(env, "microwave_lever_grasp_site")
    pivot = _body(env, "microwave_lever")
    target = np.asarray(scratch.geom_xpos[reference], dtype=float).copy()
    target[1] = center[1]

    rotation = np.asarray(scratch.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
    closure = rotation @ GRIPPER_CLOSURE_LOCAL
    closure[1] = 0.0
    closure = _unit(closure)
    radial = _site(env, "microwave_lever_upper_site") - pivot
    radial[1] = 0.0
    radial = _unit(radial)
    target += spec.data_closure_offset_m * closure
    target += spec.data_radial_offset_m * radial
    return target, closure, seed


def _align_knob_grasp(
    env: Any,
    arm: Arm,
    recorder: Any,
    spec: KnobStrategy,
    *,
    pinch_axis: np.ndarray,
) -> dict[str, Any]:
    """Pre-rotate at clearance, then center both pads on the lever."""

    pinch = _unit(pinch_axis)
    center = _site(env, "microwave_lever_grasp_site")
    pivot = _body(env, "microwave_lever")
    data_seed: np.ndarray | None = None
    data_closure: np.ndarray | None = None
    if spec.data_grasp_seed_qpos_rad is None:
        fixed = center - spec.grasp_half_width_m * pinch
    else:
        fixed, data_closure, data_seed = _data_aligned_knob_target(env, arm, spec)
    diagnostics: dict[str, Any] = {}
    diagnostics["safe"] = _goto_reference_geom(
        arm,
        recorder,
        "knob_safe_waypoint",
        fixed - spec.waypoint_standoff_m * APPROACH + spec.waypoint_lift_m * UP,
        approach=APPROACH,
        closure_axis=pinch,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=float(ROBOT_INITIAL_QPOS_RAD[4]),
        frames=55,
        enforce_side_pose=False,
    )
    prealign_delta, prealign_other_error = _set_wrist_roll(
        arm,
        recorder,
        "knob_safe_wrist_prealign",
        spec.pregrasp_wrist_roll_rad,
        frames=55,
    )
    diagnostics["safe_wrist_prealign_delta_rad"] = prealign_delta
    diagnostics["safe_wrist_other_joint_command_error_rad"] = prealign_other_error
    rotation = np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
    current_closure = rotation @ GRIPPER_CLOSURE_LOCAL
    if data_closure is None:
        closure_sign = 1.0 if float(np.dot(current_closure, pinch)) >= 0.0 else -1.0
        grasp_closure = closure_sign * pinch
    else:
        closure_sign = 1.0 if float(np.dot(data_closure, pinch)) >= 0.0 else -1.0
        grasp_closure = data_closure
    diagnostics["closure_axis_sign"] = closure_sign

    wrist = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_JOINT, "wrist_roll")
    reference = mujoco.mj_name2id(
        arm.m, mujoco.mjtObj.mjOBJ_GEOM, FIXED_JAW_REFERENCE_GEOM
    )
    if wrist < 0 or reference < 0:
        raise ExpertError("missing wrist axis or fixed-jaw reference geometry")
    if data_seed is not None:
        diagnostics["pregrasp"] = _goto_reference_geom(
            arm,
            recorder,
            "knob_pregrasp",
            fixed - spec.pregrasp_standoff_m * APPROACH,
            approach=APPROACH,
            closure_axis=grasp_closure,
            grip_pct=spec.approach_grip_pct,
            wrist_delta_rad=spec.wrist_delta_rad,
            fixed_wrist_roll_rad=spec.pregrasp_wrist_roll_rad,
            current_seed_only=True,
            seed_qpos_rad=data_seed,
            frames=50,
            enforce_side_pose=False,
        )
        diagnostics["grasp"] = _goto_reference_geom(
            arm,
            recorder,
            "knob_grasp",
            fixed,
            approach=APPROACH,
            closure_axis=grasp_closure,
            grip_pct=spec.approach_grip_pct,
            wrist_delta_rad=spec.wrist_delta_rad,
            fixed_wrist_roll_rad=spec.pregrasp_wrist_roll_rad,
            current_seed_only=True,
            frames=40,
            enforce_side_pose=False,
        )
        diagnostics["data_seed_qpos_rad"] = data_seed.tolist()
        diagnostics["data_target_m"] = fixed.tolist()
        diagnostics["axis_errors_xz_m"] = []
        diagnostics["final_axis_error_xz_m"] = (
            arm.d.xanchor[wrist][[0, 2]] - pivot[[0, 2]]
        ).tolist()
        return diagnostics

    rigid_offset = arm.d.geom_xpos[reference] - arm.d.xanchor[wrist]
    fixed = center.copy()
    fixed[[0, 2]] = pivot[[0, 2]] + rigid_offset[[0, 2]]
    diagnostics["pregrasp"] = _goto_reference_geom(
        arm,
        recorder,
        "knob_pregrasp",
        fixed - spec.pregrasp_standoff_m * APPROACH,
        approach=APPROACH,
        closure_axis=grasp_closure,
        grip_pct=spec.approach_grip_pct,
        wrist_delta_rad=spec.wrist_delta_rad,
        fixed_wrist_roll_rad=spec.pregrasp_wrist_roll_rad,
        frames=50,
        enforce_side_pose=False,
    )
    axis_errors: list[list[float]] = []
    for index in range(3):
        axis_error = arm.d.xanchor[wrist][[0, 2]] - pivot[[0, 2]]
        axis_errors.append(axis_error.tolist())
        fixed[[0, 2]] -= axis_error
        diagnostics[f"axis_align_{index}"] = _goto_reference_geom(
            arm,
            recorder,
            f"knob_axis_align_{index}",
            fixed - spec.pregrasp_standoff_m * APPROACH,
            approach=APPROACH,
            closure_axis=grasp_closure,
            grip_pct=spec.approach_grip_pct,
            wrist_delta_rad=spec.wrist_delta_rad,
            fixed_wrist_roll_rad=spec.pregrasp_wrist_roll_rad,
            current_seed_only=True,
            frames=35,
            enforce_side_pose=False,
        )
    diagnostics["grasp"] = _goto_reference_geom(
        arm,
        recorder,
        "knob_grasp",
        fixed,
        approach=APPROACH,
        closure_axis=grasp_closure,
        grip_pct=spec.approach_grip_pct,
        wrist_delta_rad=spec.wrist_delta_rad,
        fixed_wrist_roll_rad=spec.pregrasp_wrist_roll_rad,
        current_seed_only=True,
        frames=40,
        enforce_side_pose=False,
    )
    diagnostics["axis_errors_xz_m"] = axis_errors
    diagnostics["final_axis_error_xz_m"] = (
        arm.d.xanchor[wrist][[0, 2]] - pivot[[0, 2]]
    ).tolist()
    return diagnostics


def _grip_pct_from_ctrl(arm: Arm) -> float:
    grip_ctrl = float(arm.d.ctrl[arm.aids][5])
    return float(100.0 * ((grip_ctrl - arm.lo[5]) / (arm.hi[5] - arm.lo[5])))


def _turn_knob_wrist_segment(
    arm: Arm,
    recorder: Any,
    stage: str,
    wrist_delta_rad: float,
    *,
    frames: int,
) -> tuple[float, float]:
    before = arm.d.ctrl[arm.aids].copy()
    target = wrist_only_target(before, wrist_delta_rad, arm.lo, arm.hi)
    _stage(recorder, stage)
    arm.move_ctrl(target, frames)
    other_joint_error = float(np.max(np.abs(target[:4] - before[:4])))
    return float(target[4] - before[4]), other_joint_error


def _knob_expert(
    env: Any, arm: Arm, recorder: Any, spec: KnobStrategy
) -> dict[str, Any]:
    pinch = _unit(np.asarray(spec.pinch_axis, dtype=float))
    pose_diagnostics = _align_knob_grasp(
        env,
        arm,
        recorder,
        spec,
        pinch_axis=pinch,
    )
    grasped = _grip(
        arm,
        recorder,
        "knob_close",
        "microwave_lever",
        pinch_axis=pinch,
        start_pct=spec.approach_grip_pct,
        squeeze_pct=spec.contact_squeeze_pct,
        minimum_contact_force_n=0.02,
        minimum_normal_alignment=0.15,
    )
    if not grasped:
        raise ExpertError("knob grasp did not establish bilateral pad contact")
    contact_grip_pcts = [_grip_pct_from_ctrl(arm)]
    delta, error = _turn_knob_wrist_segment(
        arm,
        recorder,
        "knob_wrist_turn",
        spec.wrist_delta_rad,
        frames=140,
    )
    _set_grip(arm, recorder, "knob_release_partial", 20.0, frames=8)
    _jog(
        arm,
        recorder,
        "knob_release_fixed_jaw_clearance",
        -pinch,
        0.015,
        step_m=KNOB_RELEASE_JOG_STEP_M,
        frames=KNOB_RELEASE_JOG_FRAMES,
    )
    _jog(
        arm,
        recorder,
        "knob_release_slide_off",
        -APPROACH,
        spec.release_slide_m,
        step_m=KNOB_RELEASE_JOG_STEP_M,
        frames=KNOB_RELEASE_JOG_FRAMES,
    )
    _set_grip(
        arm,
        recorder,
        "knob_release",
        spec.release_grip_pct,
        frames=12,
    )
    _jog(
        arm,
        recorder,
        "knob_clearance_lift",
        UP,
        spec.clearance_lift_m,
        step_m=KNOB_RELEASE_JOG_STEP_M,
        frames=KNOB_RELEASE_JOG_FRAMES,
    )
    _jog(
        arm,
        recorder,
        "knob_clearance_direct_retract",
        -APPROACH,
        max(0.0, spec.clearance_retract_m - spec.release_slide_m),
        step_m=KNOB_RELEASE_JOG_STEP_M,
        frames=KNOB_RELEASE_JOG_FRAMES,
    )
    return {
        "route": spec.route,
        "grasped": grasped,
        "regrasped": False,
        "commanded_wrist_deltas_rad": [delta],
        "other_joint_command_error_rad": error,
        "contact_grip_pcts": contact_grip_pcts,
        "pose_diagnostics": pose_diagnostics,
    }


def _open_door_expert(
    env: Any, arm: Arm, recorder: Any, spec: DoorOpenStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_door_handle_site")
    hook_approach = np.asarray(spec.hook_approach_axis, dtype=float)
    hook_closure = np.asarray(spec.hook_closure_axis, dtype=float)
    hook_contact = handle + np.asarray(spec.hook_contact_offset_m, dtype=float)
    _goto_reference_geom(
        arm,
        recorder,
        "door_handle_transfer_clearance",
        hook_contact - DOOR_HANDLE_TRANSFER_STANDOFF_M * hook_approach,
        reference_geom_name=spec.hook_reference_geom,
        approach=hook_approach,
        closure_axis=hook_closure,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        frames=DOOR_DRAWER_APPROACH_FRAMES,
        enforce_side_pose=False,
    )
    _goto_reference_geom(
        arm,
        recorder,
        "door_handle_waypoint",
        hook_contact - DOOR_HANDLE_WAYPOINT_STANDOFF_M * hook_approach,
        reference_geom_name=spec.hook_reference_geom,
        approach=hook_approach,
        closure_axis=hook_closure,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_DRAWER_CONTACT_FRAMES,
        enforce_side_pose=False,
    )
    insert = _goto_reference_geom(
        arm,
        recorder,
        "door_moving_jaw_hook_contact",
        hook_contact,
        reference_geom_name=spec.hook_reference_geom,
        approach=hook_approach,
        closure_axis=hook_closure,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_DRAWER_CONTACT_FRAMES,
        enforce_side_pose=False,
    )
    _set_grip(
        arm,
        recorder,
        "door_moving_jaw_hook_open",
        spec.hook_grip_pct,
        frames=6,
    )
    _drive_door_arc(
        env,
        arm,
        recorder,
        "door_moving_jaw_hook_pull",
        opening=True,
        target_rad=spec.hook_target_rad,
        step_m=0.008,
        max_steps=18,
    )
    hook_angle = joint_position(env, "microwave_right_door_joint")
    if hook_angle < spec.minimum_hook_angle_rad:
        raise ExpertError(
            "moving-jaw hook did not pull the door to the two-stage transition angle"
        )

    _jog(
        arm,
        recorder,
        "door_hook_release_lift",
        UP,
        spec.transition_lift_m,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    _set_grip(
        arm,
        recorder,
        "door_stage2_close_in_clearance",
        spec.sweep_grip_pct,
        frames=12,
    )

    start = joint_position(env, "microwave_right_door_joint")
    normal = _door_outward_normal(start)
    panel_edge = _site(env, "microwave_door_upper_left_site")
    contact = panel_edge - spec.sweep_contact_offset_m * normal
    sweep_approach = np.asarray(spec.sweep_approach_axis, dtype=float)
    sweep_closure = np.asarray(spec.sweep_closure_axis, dtype=float)
    _goto_reference_geom(
        arm,
        recorder,
        "door_closed_jaw_reposition",
        contact - 0.045 * sweep_approach,
        reference_geom_name=spec.sweep_reference_geom,
        approach=sweep_approach,
        closure_axis=sweep_closure,
        grip_pct=spec.sweep_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        frames=DOOR_DRAWER_APPROACH_FRAMES,
        enforce_side_pose=False,
    )
    panel_contact = _goto_reference_geom(
        arm,
        recorder,
        "door_closed_jaw_panel_contact",
        contact,
        reference_geom_name=spec.sweep_reference_geom,
        approach=sweep_approach,
        closure_axis=sweep_closure,
        grip_pct=spec.sweep_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_DRAWER_CONTACT_FRAMES,
        enforce_side_pose=False,
    )
    sweep_error = _follow_door_edge_reference(
        env,
        arm,
        recorder,
        "door_closed_jaw_panel_sweep",
        opening=True,
        target_rad=spec.sweep_target_rad,
        reference_geom_name=spec.sweep_reference_geom,
        approach=sweep_approach,
        closure_axis=sweep_closure,
        grip_pct=spec.sweep_grip_pct,
        wrist_roll_rad=spec.interaction_wrist_roll_rad,
        contact_offset_m=spec.sweep_contact_offset_m,
        waypoints=spec.sweep_waypoints,
        waypoint_frames=DOOR_OPEN_SWEEP_WAYPOINT_FRAMES,
    )
    sweep_end_angle = joint_position(env, "microwave_right_door_joint")
    if sweep_end_angle < spec.minimum_sweep_angle_rad:
        raise ExpertError(
            "closed-jaw panel sweep did not open the door to the 105-degree minimum"
        )
    _jog(
        arm,
        recorder,
        "door_stage2_release_lift",
        UP,
        0.060,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    _jog(
        arm,
        recorder,
        "door_stage2_retreat_behind",
        -_door_outward_normal(sweep_end_angle),
        0.050,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    final_angle = joint_position(env, "microwave_right_door_joint")
    return {
        "route": spec.route,
        "grasped": False,
        "hooked": True,
        "insert_residual_m": insert["reference_error_m"],
        "panel_contact_residual_m": panel_contact["reference_error_m"],
        "maximum_sweep_residual_m": sweep_error,
        "stage_transition_angle_rad": hook_angle,
        "sweep_end_angle_rad": sweep_end_angle,
        "final_door_angle_rad": final_angle,
    }


def _close_door_expert(
    env: Any, arm: Arm, recorder: Any, spec: DoorCloseStrategy
) -> dict[str, Any]:
    start = joint_position(env, "microwave_right_door_joint")
    panel_edge = _site(env, "microwave_door_upper_left_site")
    outward_normal = _door_outward_normal(start)
    contact = panel_edge + spec.push_offset_m * outward_normal
    approach_axis = np.asarray(spec.approach_axis, dtype=float)
    closure_axis = np.asarray(spec.closure_axis, dtype=float)
    transfer = (
        contact
        - spec.transfer_outward_clearance_m * outward_normal
        + spec.transfer_inboard_m * _door_inboard_axis(start)
        + spec.transfer_lift_m * UP
    )
    _goto_reference_geom(
        arm,
        recorder,
        "door_close_transfer_clearance",
        transfer,
        reference_geom_name=spec.reference_geom,
        approach=np.asarray(spec.transfer_approach_axis, dtype=float),
        closure_axis=np.asarray(spec.transfer_closure_axis, dtype=float),
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_DRAWER_APPROACH_FRAMES,
        enforce_side_pose=False,
    )
    _goto_reference_geom(
        arm,
        recorder,
        "door_close_waypoint",
        contact - spec.waypoint_standoff_m * approach_axis,
        reference_geom_name=spec.reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_DRAWER_CONTACT_FRAMES,
        enforce_side_pose=False,
    )
    approach = _goto_reference_geom(
        arm,
        recorder,
        "door_close_contact",
        contact,
        reference_geom_name=spec.reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_CLOSE_CONTACT_FRAMES,
        enforce_side_pose=False,
    )
    sweep_waypoints = max(
        1,
        int(
            np.ceil(
                abs(
                    joint_position(env, "microwave_right_door_joint")
                    - spec.sweep_target_rad
                )
                / spec.maximum_sweep_step_rad
            )
        ),
    )
    sweep_error = _follow_door_edge_reference(
        env,
        arm,
        recorder,
        "door_upper_edge_push_close",
        opening=False,
        target_rad=spec.sweep_target_rad,
        reference_geom_name=spec.reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.approach_grip_pct,
        wrist_roll_rad=spec.interaction_wrist_roll_rad,
        contact_offset_m=spec.push_offset_m,
        waypoints=sweep_waypoints,
        waypoint_frames=DOOR_CLOSE_SWEEP_WAYPOINT_FRAMES,
    )
    final_angle = joint_position(env, "microwave_right_door_joint")
    _jog(
        arm,
        recorder,
        "door_close_retreat_outward",
        _door_outward_normal(final_angle),
        0.060,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    _jog(
        arm,
        recorder,
        "door_close_retreat_up",
        UP,
        0.040,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    return {
        "route": spec.route,
        "grasped": False,
        "contact_residual_m": approach["reference_error_m"],
        "maximum_sweep_residual_m": sweep_error,
        "sweep_waypoints": sweep_waypoints,
        "final_door_angle_rad": joint_position(env, "microwave_right_door_joint"),
    }


def _pull_drawer_expert(
    env: Any, arm: Arm, recorder: Any, spec: DrawerPullStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_drawer_handle_site")
    contact = handle + np.asarray(spec.hook_contact_offset_m, dtype=float)
    approach_axis = np.asarray(spec.approach_axis, dtype=float)
    closure_axis = np.asarray(spec.closure_axis, dtype=float)
    above = _goto_reference_geom(
        arm,
        recorder,
        "drawer_handle_above",
        contact - 0.055 * approach_axis,
        reference_geom_name=spec.hook_reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        frames=DOOR_DRAWER_APPROACH_FRAMES,
        enforce_side_pose=False,
    )
    insert = _goto_reference_geom(
        arm,
        recorder,
        "drawer_moving_jaw_hook_contact",
        contact,
        reference_geom_name=spec.hook_reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.hook_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_DRAWER_CONTACT_FRAMES,
        enforce_side_pose=False,
    )
    _set_grip(arm, recorder, "drawer_handle_hook", spec.hook_grip_pct, frames=8)
    _jog(
        arm,
        recorder,
        "drawer_hook_pull",
        -APPROACH,
        spec.pull_m,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    if joint_position(env, "microwave_drawer_joint") < 0.090:
        raise ExpertError("moving-jaw hook did not pull the drawer open")
    _jog(
        arm,
        recorder,
        "drawer_retreat_up",
        UP,
        0.055,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    _jog(
        arm,
        recorder,
        "drawer_retreat_back",
        -APPROACH,
        0.040,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    return {
        "route": spec.route,
        "grasped": False,
        "hooked": True,
        "insert_residual_m": insert["reference_error_m"],
        "above_residual_m": above["reference_error_m"],
        "final_drawer_extension_m": joint_position(env, "microwave_drawer_joint"),
    }


def _push_drawer_expert(
    env: Any, arm: Arm, recorder: Any, spec: DrawerPushStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_drawer_handle_site")
    contact = handle + np.asarray(spec.contact_offset_m, dtype=float)
    if joint_position(env, "microwave_lever_joint") <= KNOB_LEFT_MAX_RAD:
        contact[0] += spec.left_knob_clearance_offset_x_m
    approach_axis = np.asarray(spec.approach_axis, dtype=float)
    closure_axis = np.asarray(spec.closure_axis, dtype=float)
    _goto_reference_geom(
        arm,
        recorder,
        "drawer_push_clearance",
        contact - 0.050 * approach_axis,
        reference_geom_name=spec.reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.push_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        frames=DOOR_DRAWER_APPROACH_FRAMES,
        enforce_side_pose=False,
    )
    approach = _goto_reference_geom(
        arm,
        recorder,
        "drawer_front_face_contact",
        contact,
        reference_geom_name=spec.reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.push_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        current_seed_only=True,
        frames=DOOR_DRAWER_CONTACT_FRAMES,
        enforce_side_pose=False,
        position_limit_m=0.012,
    )
    _drive_drawer_closed(
        env,
        arm,
        recorder,
        "drawer_front_face_push",
        step_m=spec.feedback_step_m,
        # The first small jogs preload the compliant closed nose before the
        # drawer starts following.  The joint threshold, rather than this
        # generous budget, remains the stopping condition.
        max_steps=max(1, int(np.ceil(spec.push_m / spec.feedback_step_m)) + 48),
        settle_frames=spec.closed_settle_frames,
    )
    _jog(
        arm,
        recorder,
        "drawer_push_retreat_up",
        UP,
        0.020,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    _jog(
        arm,
        recorder,
        "drawer_push_retreat_back",
        -APPROACH,
        0.040,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    return {
        "route": spec.route,
        "grasped": False,
        "contact_residual_m": approach["reference_error_m"],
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
    _goto_reference_geom(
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
    grasp_diag = _goto_reference_geom(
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


def _execute_atom(
    env: Any,
    arm: Arm,
    recorder: Any,
    task_id: str,
    step_index: int,
) -> tuple[dict[str, Any], float | None]:
    try:
        expert = _EXPERTS[task_id]
    except KeyError as error:
        raise ValueError(f"unsupported microwave task atom {task_id!r}") from error
    policy = strategy_for_task(task_id)
    atom_spec = get_task(task_id)
    _stage(recorder, f"phase_{step_index}_{task_id}")
    initial = None
    if task_id in JOINT_BY_TASK:
        initial = joint_position(env, JOINT_BY_TASK[task_id])
    route = expert(env, arm, recorder, policy)
    if task_id == "place_tiramisu_in_drawer":
        completed = evaluate_task(env, atom_spec)
    else:
        completed = evaluate_task(env, atom_spec, initial_position=initial)
    return {
        "step_index": step_index,
        "task_id": task_id,
        **route,
        "completion_evaluation": completed,
    }, initial


def _transition_push_drawer_to_close_door(
    env: Any,
    arm: Arm,
    recorder: Any,
) -> None:
    if joint_position(env, "microwave_lever_joint") > KNOB_LEFT_MAX_RAD:
        return
    policy = strategy_for_task("push_drawer")
    if not isinstance(policy, DrawerPushStrategy):
        raise TypeError("push_drawer strategy must be DrawerPushStrategy")
    _jog(
        arm,
        recorder,
        "drawer_to_door_lateral_clearance",
        -PINCH_X,
        policy.left_knob_clearance_offset_x_m,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )


def _return_after_atom(
    arm: Arm,
    recorder: Any,
    task_id: str,
) -> None:
    if task_id == "place_tiramisu_in_drawer":
        _return_home(
            arm,
            recorder,
            jog_step_m=0.008,
            jog_frames=2,
            home_frames=60,
            smooth=True,
        )
    elif task_id in {"pull_drawer", "push_drawer"}:
        _stage(recorder, "return_home")
        arm.move_ctrl(ROBOT_INITIAL_QPOS_RAD, DRAWER_RETURN_HOME_FRAMES)
    elif task_id.startswith("turn_knob_"):
        _return_home(
            arm,
            recorder,
            jog_step_m=FAST_RETURN_JOG_STEP_M,
            jog_frames=FAST_RETURN_JOG_FRAMES,
            home_frames=KNOB_RETURN_HOME_FRAMES,
        )
    else:
        _return_home(
            arm,
            recorder,
            jog_step_m=FAST_RETURN_JOG_STEP_M,
            jog_frames=FAST_RETURN_JOG_FRAMES,
            home_frames=DOOR_DRAWER_RETURN_HOME_FRAMES,
        )


def execute_expert(env: Any, spec: MicrowaveTaskSpec, recorder: Any) -> dict[str, Any]:
    try:
        registered = get_task(spec.task_id)
    except ValueError as error:
        raise ValueError(f"unsupported microwave task {spec.task_id!r}") from error
    if tuple(spec.steps) != registered.steps:
        raise ValueError(f"microwave task {spec.task_id!r} steps differ from catalog")

    arm = Arm(env.model, env.data, recorder)
    arm.step_frames(SETTLE_FRAMES)
    phases: list[dict[str, Any]] = []
    initial_positions: list[float | None] = []
    completed_steps: list[str] = []
    for step_index, task_id in enumerate(spec.steps):
        if completed_steps[-1:] == ["push_drawer"] and task_id == "close_door":
            _transition_push_drawer_to_close_door(env, arm, recorder)
        phase, initial = _execute_atom(env, arm, recorder, task_id, step_index)
        phases.append(phase)
        initial_positions.append(initial)
        if phase["completion_evaluation"]["success"] is not True:
            break
        completed_steps.append(task_id)

    step_results = [phase["completion_evaluation"] for phase in phases]
    if spec.is_long_horizon:
        completed = evaluate_task(
            env,
            spec,
            completed_steps=completed_steps,
            step_results=step_results,
        )
    else:
        completed = phases[0]["completion_evaluation"]

    _return_after_atom(arm, recorder, spec.steps[-1])
    _stage(recorder, "final_settle")
    arm.step_frames(SETTLE_FRAMES)
    if spec.is_long_horizon:
        final = evaluate_task(
            env,
            spec,
            completed_steps=completed_steps,
            step_results=step_results,
        )
    elif spec.task_id == "place_tiramisu_in_drawer":
        final = evaluate_task(env, spec)
    else:
        final = evaluate_task(
            env,
            spec,
            initial_position=initial_positions[0],
        )
    home_error = float(np.max(np.abs(arm.qpos() - ROBOT_INITIAL_QPOS_RAD)))
    if spec.is_long_horizon:
        route: dict[str, Any] = {
            "route": "ordered_atomic_sequence",
            "phases": phases,
            "completed_steps": completed_steps,
        }
    else:
        route = {
            key: value
            for key, value in phases[0].items()
            if key not in {"step_index", "task_id", "completion_evaluation"}
        }
    return {
        **route,
        "completion_evaluation": completed,
        "evaluation": final,
        "home_error_rad": home_error,
    }


__all__ = ["ExpertError", "execute_expert", "wrist_only_target"]
