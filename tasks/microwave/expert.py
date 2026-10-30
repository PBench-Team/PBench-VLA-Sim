"""Scripted S2 experts for eleven tasks composed from seven microwave atoms."""

from __future__ import annotations

from copy import copy
from typing import Any, Callable

import mujoco
import numpy as np

from tasks.common import cadence
from tasks.common.arm import Arm
from tasks.common.cadence import ACTION_HOLD_CONTROL_TICKS, BASE_CONTROL_HZ
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.microwave.catalog import MicrowaveTaskSpec, get_task
from tasks.microwave.config import (
    DOOR_COLLECTION_RANGE_RAD,
    DRAWER_COLLECTION_RANGE_M,
    KNOB_LEFT_COLLECTION_RANGE_RAD,
    KNOB_RIGHT_COLLECTION_RANGE_RAD,
    MicrowaveEpisodeConfig,
    sample_episode_config,
)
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
    KNOB_RIGHT_MIN_RAD,
    evaluate_task,
    joint_position,
)
from tasks.microwave.tiramisu_planner import plan_tiramisu

# Durations are control ticks at 30 Hz, written in seconds.  Jog steps are
# derived from a TCP speed so a step and its tick count stay paired.
SETTLE_FRAMES = cadence.frames(0.4)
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
RETURN_HOME_FRAMES = cadence.frames(3.0)
TCP_POSITION_LIMIT_M = 0.025
DOOR_DRAWER_APPROACH_FRAMES = cadence.frames(0.8)
DOOR_DRAWER_CONTACT_FRAMES = cadence.frames(0.6)
DOOR_CLOSE_CONTACT_FRAMES = cadence.frames(0.8)
DOOR_DRAWER_JOG_FRAMES = 2
DOOR_DRAWER_JOG_STEP_M = 0.050 * DOOR_DRAWER_JOG_FRAMES / BASE_CONTROL_HZ
DOOR_OPEN_SWEEP_WAYPOINT_FRAMES = 2
# 40 deg/s along the panel edge.
DOOR_OPEN_SWEEP_WAYPOINT_RAD = (
    np.deg2rad(40.0) * DOOR_OPEN_SWEEP_WAYPOINT_FRAMES / BASE_CONTROL_HZ
)
DOOR_CLOSE_SWEEP_WAYPOINT_FRAMES = cadence.frames(0.12)
DOOR_HANDLE_TRANSFER_STANDOFF_M = 0.180
DOOR_HANDLE_WAYPOINT_STANDOFF_M = 0.050
DOOR_DISENGAGE_COMPENSATION_RAD = tuple(np.deg2rad((20.0, 22.0, 22.0, 23.5)))
DOOR_DISENGAGE_EDGE_BAND_RAD = np.deg2rad(5.0)
DOOR_DISENGAGE_DISTANCE_M = 0.050
DOOR_DISENGAGE_GRIP_PCT = 50.0
DOOR_RELEASE_FEEDBACK_MARGIN_RAD = np.deg2rad(0.5)
# The straight disengage jog, not the grip release, carries the door through the
# last twenty degrees, and the angle it lands on grows monotonically with the jog
# length at roughly 0.3 deg/mm. That makes the jog length the control to solve
# for; this span brackets the reachable band from every sweep end.
DOOR_DISENGAGE_DISTANCE_RANGE_M = (0.030, 0.070)
DOOR_RELEASE_SEARCH_ITERATIONS = 6
FAST_RETURN_JOG_FRAMES = 1
FAST_RETURN_JOG_STEP_M = 0.150 * FAST_RETURN_JOG_FRAMES / BASE_CONTROL_HZ
DOOR_DRAWER_RETURN_HOME_FRAMES = cadence.frames(1.8)
DRAWER_RETURN_HOME_FRAMES = cadence.frames(1.2)
KNOB_RETURN_HOME_FRAMES = cadence.frames(1.2)
KNOB_RELEASE_JOG_FRAMES = 1
KNOB_RELEASE_JOG_STEP_M = 0.100 * KNOB_RELEASE_JOG_FRAMES / BASE_CONTROL_HZ
KNOB_RELEASE_CENTERING_FRACTION = 0.7
KNOB_RELEASE_CENTERED_STEP_FRAMES = 2
# The centered release opens the jaw at 25 %/s.
KNOB_RELEASE_CENTERED_STEP_PCT = (
    25.0 * KNOB_RELEASE_CENTERED_STEP_FRAMES / BASE_CONTROL_HZ
)
DOOR_EXPERT_FINAL_RANGE_RAD = DOOR_COLLECTION_RANGE_RAD
KNOB_ENDPOINT_ERROR_LIMIT_RAD = float(np.deg2rad(2.0))
KNOB_ENDPOINT_STABLE_SAMPLES = 3
KNOB_ENDPOINT_SAMPLE_FRAMES = cadence.frames(0.4)
KNOB_LEFT_ENDPOINT_PRELOAD_RAD = float(np.deg2rad(2.0))
# The knob feedback turn commands the wrist at 50 deg/s in per-tick increments.
KNOB_TURN_INCREMENT_RAD = np.deg2rad(50.0) / BASE_CONTROL_HZ
KNOB_ENDPOINT_PRELOAD_FRAMES = cadence.frames(0.24)
OPEN_DOOR_HOME_SETTLE_FRAMES = cadence.frames(0.4)
TIRAMISU_RELEASE_SETTLE_FRAMES = cadence.frames(0.4)
TIRAMISU_LOADED_TRANSPORT_FRAMES = cadence.frames(1.0)
TIRAMISU_RETREAT_JOG_FRAMES = 1
TIRAMISU_RETREAT_JOG_STEP_M = 0.200 * TIRAMISU_RETREAT_JOG_FRAMES / BASE_CONTROL_HZ


class ExpertError(RuntimeError):
    pass


def knob_endpoint_error_limit_rad(task_id: str) -> float:
    if task_id == "turn_knob_left_to_right":
        return abs(float(KNOB_RIGHT_MIN_RAD))
    return KNOB_ENDPOINT_ERROR_LIMIT_RAD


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


def _body_rotation(env: Any, name: str) -> np.ndarray:
    body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        raise ExpertError(f"missing body {name}")
    return np.asarray(env.data.xmat[body], dtype=float).reshape(3, 3).copy()


def _joint_velocity(env: Any, name: str) -> float:
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint < 0:
        raise ExpertError(f"missing joint {name}")
    address = int(env.model.jnt_dofadr[joint])
    return float(env.data.qvel[address])


def _config(env: Any) -> MicrowaveEpisodeConfig | None:
    return getattr(env, "episode_config", None)


def _path_clearance_lift_m(env: Any) -> float:
    config = _config(env)
    if config is not None and config.path_template == "high_clearance":
        return 0.010
    return 0.0


def _path_standoff_m(env: Any) -> float:
    config = _config(env)
    if config is not None and config.path_template == "wide_standoff":
        return 0.010
    return 0.0


def _scaled_frames(arm: Arm, frames: int) -> int:
    scale = float(getattr(arm, "microwave_tempo_scale", 1.0))
    scaled = max(1, round(frames * scale))
    hold = int(getattr(arm, "action_hold_frames", 1))
    return ((scaled + hold - 1) // hold) * hold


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
    frames: int = cadence.frames(0.8),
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
    arm.move_ctrl(
        np.array([*qpos, arm.grip_rad(grip_pct)]),
        _scaled_frames(arm, frames),
    )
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
    frames: int = cadence.frames(0.9),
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
        frames=_scaled_frames(arm, frames),
        approach=approach,
    )
    if residual > limit_m:
        raise ExpertError(f"{stage} TCP residual {residual:.4f} m")
    return float(residual)


def _set_grip(
    arm: Arm,
    recorder: Any,
    stage: str,
    grip_pct: float,
    frames: int = cadence.frames(0.4),
) -> None:
    _stage(recorder, stage)
    target = arm.d.ctrl[arm.aids].copy()
    target[5] = arm.grip_rad(grip_pct)
    arm.move_ctrl(target, _scaled_frames(arm, frames))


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
        max_frames=cadence.frames(1.6),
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
    step_m: float = 0.025 * 2 / BASE_CONTROL_HZ,
    frames: int = 2,
) -> None:
    if distance_m <= 1e-5:
        return
    _stage(recorder, stage)
    arm.jog(
        _unit(direction),
        float(distance_m),
        step_m=step_m,
        frames=_scaled_frames(arm, frames),
    )


def _follow_positions(
    arm: Arm,
    recorder: Any,
    stage: str,
    positions: np.ndarray,
    *,
    step_m: float = 0.020 * 3 / BASE_CONTROL_HZ,
    frames: int = 3,
) -> None:
    previous = arm.tcp_pos()
    for index, target in enumerate(positions):
        delta = np.asarray(target, dtype=float) - previous
        distance = float(np.linalg.norm(delta))
        _stage(recorder, f"{stage}_{index}")
        if distance > 1e-4:
            arm.jog(
                delta,
                distance,
                step_m=step_m,
                frames=_scaled_frames(arm, frames),
            )
        previous = arm.tcp_pos()


def _door_hinge(env: Any) -> np.ndarray:
    return _body(env, "microwave_right_door")


def _door_tangent(
    env: Any,
    *,
    opening: bool,
    contact_offset_local_m: np.ndarray | None = None,
    direction_offset_rad: float = 0.0,
) -> np.ndarray:
    handle = _site(env, "microwave_door_handle_site")
    if contact_offset_local_m is not None:
        handle += _body_rotation(env, "microwave_right_door") @ np.asarray(
            contact_offset_local_m, dtype=float
        )
    radial = handle - _door_hinge(env)
    radial[2] = 0.0
    radial_unit = _unit(radial)
    tangent = np.array([-radial[1], radial[0], 0.0], dtype=float)
    if not opening:
        tangent = -tangent
    tangent = _unit(tangent)
    return _unit(
        np.cos(direction_offset_rad) * tangent
        + np.sin(direction_offset_rad) * radial_unit
    )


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
    contact_offset_local_m: np.ndarray | None = None,
    direction_offset_rad: float = 0.0,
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
            _door_tangent(
                env,
                opening=opening,
                contact_offset_local_m=contact_offset_local_m,
                direction_offset_rad=direction_offset_rad,
            ),
            step_m,
            step_m=DOOR_DRAWER_JOG_STEP_M,
            frames=DOOR_DRAWER_JOG_FRAMES,
        )


def _door_release_compensation_rad(target_rad: float) -> float:
    low, high = DOOR_EXPERT_FINAL_RANGE_RAD
    return float(
        np.interp(
            target_rad,
            (
                low,
                low + DOOR_DISENGAGE_EDGE_BAND_RAD,
                high - DOOR_DISENGAGE_EDGE_BAND_RAD,
                high,
            ),
            DOOR_DISENGAGE_COMPENSATION_RAD,
        )
    )


def _predict_door_release_angle(
    env: Any,
    arm: Arm,
    distance_m: float = DOOR_DISENGAGE_DISTANCE_M,
) -> float:
    scratch_data = mujoco.MjData(arm.m)
    mujoco.mj_copyData(scratch_data, arm.m, arm.d)
    scratch_env = copy(env)
    scratch_env.data = scratch_data
    scratch_arm = Arm(
        arm.m, scratch_data, action_hold_frames=arm.action_hold_frames
    )
    scratch_arm.control_tick_index = arm.control_tick_index
    scratch_arm.microwave_tempo_scale = float(
        getattr(arm, "microwave_tempo_scale", 1.0)
    )
    angle = joint_position(scratch_env, "microwave_right_door_joint")
    scratch_arm.jog(
        _door_outward_normal(angle),
        distance_m,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=_scaled_frames(scratch_arm, DOOR_DRAWER_JOG_FRAMES),
    )
    target = scratch_arm.d.ctrl[scratch_arm.aids].copy()
    target[5] = scratch_arm.grip_rad(DOOR_DISENGAGE_GRIP_PCT)
    scratch_arm.move_ctrl(target, _scaled_frames(scratch_arm, cadence.frames(0.24)))
    return joint_position(scratch_env, "microwave_right_door_joint")


def _solve_door_release_distance(
    env: Any,
    arm: Arm,
    requested_target_rad: float,
) -> tuple[float, float, list[float]]:
    """Search the disengage jog that leaves the door on its requested angle.

    Correcting the angle by nudging the live door had to perturb the panel
    contact to learn anything, and every nudge moved the predicted release by a
    couple of degrees in either direction, so the loop chased its own noise. The
    jog length reaches the same range monotonically and can be searched inside a
    scratch rollout, which leaves the door untouched until the one withdrawal
    that is actually executed.
    """
    low, high = DOOR_EXPERT_FINAL_RANGE_RAD
    release_target = float(
        np.clip(
            requested_target_rad,
            low + DOOR_RELEASE_FEEDBACK_MARGIN_RAD,
            high - DOOR_RELEASE_FEEDBACK_MARGIN_RAD,
        )
    )
    near_m, far_m = DOOR_DISENGAGE_DISTANCE_RANGE_M
    near_angle = _predict_door_release_angle(env, arm, near_m)
    far_angle = _predict_door_release_angle(env, arm, far_m)
    predictions = [near_angle, far_angle]
    evaluated = [(near_m, near_angle), (far_m, far_angle)]
    if release_target <= near_angle:
        return near_m, release_target, predictions
    if release_target >= far_angle:
        return far_m, release_target, predictions
    for _ in range(DOOR_RELEASE_SEARCH_ITERATIONS):
        middle_m = 0.5 * (near_m + far_m)
        middle_angle = _predict_door_release_angle(env, arm, middle_m)
        predictions.append(middle_angle)
        evaluated.append((middle_m, middle_angle))
        if middle_angle < release_target:
            near_m, near_angle = middle_m, middle_angle
        else:
            far_m, far_angle = middle_m, middle_angle
    # Contact changes make the response locally non-monotonic. Retain every
    # evaluated candidate: a later bracket can discard the best valid rollout.
    distance, _ = min(
        evaluated,
        key=lambda item: (
            not low <= item[1] <= high,
            abs(item[1] - release_target),
        ),
    )
    return distance, release_target, predictions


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
    contact_offset_m: np.ndarray,
    reference_geom_name: str,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    wrist_roll_rad: float,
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
                arm.step_frames(_scaled_frames(arm, settle_frames))
                if joint_position(env, "microwave_drawer_joint") <= target_m:
                    return
        live_contact = (
            _site(env, "microwave_drawer_handle_site")
            + np.asarray(contact_offset_m, dtype=float)
            + step_m * APPROACH
        )
        _goto_reference_geom(
            arm,
            recorder,
            f"{stage}_{index}",
            live_contact,
            reference_geom_name=reference_geom_name,
            approach=approach,
            closure_axis=closure_axis,
            grip_pct=grip_pct,
            fixed_wrist_roll_rad=wrist_roll_rad,
            current_seed_only=True,
            frames=1,
            enforce_side_pose=False,
            position_limit_m=0.012,
        )


def _drive_drawer_open(
    env: Any,
    arm: Arm,
    recorder: Any,
    stage: str,
    *,
    target_m: float,
    step_m: float,
    maximum_travel_m: float,
) -> None:
    maximum_steps = max(1, int(np.ceil(maximum_travel_m / step_m)))
    for index in range(maximum_steps):
        if joint_position(env, "microwave_drawer_joint") >= target_m:
            return
        _jog(
            arm,
            recorder,
            f"{stage}_{index}",
            -APPROACH,
            step_m,
            step_m=DOOR_DRAWER_JOG_STEP_M,
            frames=DOOR_DRAWER_JOG_FRAMES,
        )
    if joint_position(env, "microwave_drawer_joint") < target_m:
        raise ExpertError("drawer feedback pull did not reach its configured target")


def _return_home(
    arm: Arm,
    recorder: Any,
    *,
    jog_step_m: float = 0.050 * 2 / BASE_CONTROL_HZ,
    jog_frames: int = 2,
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
            arm.move_ctrl(target, _scaled_frames(arm, segment_frames))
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
    arm.move_ctrl(ROBOT_INITIAL_QPOS_RAD, _scaled_frames(arm, home_frames))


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
    arm.move_ctrl(target, _scaled_frames(arm, frames))
    other_joint_error = float(np.max(np.abs(target[:4] - before[:4])))
    return float(target[4] - before[4]), other_joint_error


def _data_aligned_knob_target(
    env: Any,
    arm: Arm,
    spec: KnobStrategy,
    wrist_roll_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map a real keyframe branch onto the simulated knob depth."""

    if spec.data_grasp_seed_qpos_rad is None:
        raise ExpertError("data-aligned knob target requires a joint seed")
    seed = np.asarray(spec.data_grasp_seed_qpos_rad, dtype=float).copy()
    if seed.shape != (5,):
        raise ExpertError("data-aligned knob seed must contain five arm joints")
    seed[4] = wrist_roll_rad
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


def _live_knob_pregrasp_wrist_roll(
    env: Any,
    spec: KnobStrategy,
) -> float:
    initial_endpoint = (
        KNOB_LEFT_COLLECTION_RANGE_RAD[0]
        if spec.wrist_delta_rad < 0.0
        else KNOB_RIGHT_COLLECTION_RANGE_RAD[1]
    )
    initial_angle = joint_position(env, "microwave_lever_joint")
    return float(spec.pregrasp_wrist_roll_rad - (initial_angle - initial_endpoint))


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
    pregrasp_wrist_roll_rad = _live_knob_pregrasp_wrist_roll(env, spec)
    data_seed: np.ndarray | None = None
    data_closure: np.ndarray | None = None
    if spec.data_grasp_seed_qpos_rad is None:
        fixed = center - spec.grasp_half_width_m * pinch
    else:
        fixed, data_closure, data_seed = _data_aligned_knob_target(
            env,
            arm,
            spec,
            pregrasp_wrist_roll_rad,
        )
    waypoint_standoff = spec.waypoint_standoff_m + _path_standoff_m(env)
    waypoint_lift = spec.waypoint_lift_m + _path_clearance_lift_m(env)
    pregrasp_standoff = spec.pregrasp_standoff_m + _path_standoff_m(env)
    diagnostics: dict[str, Any] = {}
    diagnostics["safe"] = _goto_reference_geom(
        arm,
        recorder,
        "knob_safe_waypoint",
        fixed - waypoint_standoff * APPROACH + waypoint_lift * UP,
        approach=APPROACH,
        closure_axis=pinch,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=float(ROBOT_INITIAL_QPOS_RAD[4]),
        frames=cadence.frames(1.1),
        enforce_side_pose=False,
    )
    prealign_delta, prealign_other_error = _set_wrist_roll(
        arm,
        recorder,
        "knob_safe_wrist_prealign",
        pregrasp_wrist_roll_rad,
        frames=cadence.frames(1.1),
    )
    diagnostics["live_pregrasp_wrist_roll_rad"] = pregrasp_wrist_roll_rad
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
            fixed - pregrasp_standoff * APPROACH,
            approach=APPROACH,
            closure_axis=grasp_closure,
            grip_pct=spec.approach_grip_pct,
            wrist_delta_rad=spec.wrist_delta_rad,
            fixed_wrist_roll_rad=pregrasp_wrist_roll_rad,
            current_seed_only=True,
            seed_qpos_rad=data_seed,
            frames=cadence.frames(1.0),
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
            fixed_wrist_roll_rad=pregrasp_wrist_roll_rad,
            current_seed_only=True,
            frames=cadence.frames(0.8),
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
        fixed - pregrasp_standoff * APPROACH,
        approach=APPROACH,
        closure_axis=grasp_closure,
        grip_pct=spec.approach_grip_pct,
        wrist_delta_rad=spec.wrist_delta_rad,
        fixed_wrist_roll_rad=pregrasp_wrist_roll_rad,
        frames=cadence.frames(1.0),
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
            fixed - pregrasp_standoff * APPROACH,
            approach=APPROACH,
            closure_axis=grasp_closure,
            grip_pct=spec.approach_grip_pct,
            wrist_delta_rad=spec.wrist_delta_rad,
            fixed_wrist_roll_rad=pregrasp_wrist_roll_rad,
            current_seed_only=True,
            frames=cadence.frames(0.7),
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
        fixed_wrist_roll_rad=pregrasp_wrist_roll_rad,
        current_seed_only=True,
        frames=cadence.frames(0.8),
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
    env: Any | None = None,
    target_lever_rad: float | None = None,
) -> tuple[float, float]:
    before = arm.d.ctrl[arm.aids].copy()
    if env is None or target_lever_rad is None:
        target = wrist_only_target(before, wrist_delta_rad, arm.lo, arm.hi)
        _stage(recorder, stage)
        arm.move_ctrl(target, _scaled_frames(arm, frames))
        other_joint_error = float(np.max(np.abs(target[:4] - before[:4])))
        return float(target[4] - before[4]), other_joint_error

    direction = float(np.sign(wrist_delta_rad))
    if direction == 0.0:
        raise ExpertError("knob wrist turn requires a non-zero direction")
    maximum_delta = abs(float(wrist_delta_rad))
    increment = KNOB_TURN_INCREMENT_RAD
    commanded = 0.0
    allocated_frames = 0
    total_frames = _scaled_frames(arm, frames)
    _stage(recorder, stage)
    while commanded < maximum_delta - 1e-9:
        lever = joint_position(env, "microwave_lever_joint")
        reached = (
            lever >= target_lever_rad if direction < 0.0 else lever <= target_lever_rad
        )
        if reached:
            break
        step = min(increment, maximum_delta - commanded)
        commanded += step
        target = before.copy()
        target[4] = np.clip(
            before[4] + direction * commanded,
            arm.lo[4],
            arm.hi[4],
        )
        hold = int(getattr(arm, "action_hold_frames", 1))
        target_allocated_frames = max(
            allocated_frames + hold,
            round(total_frames * commanded / maximum_delta),
        )
        target_allocated_frames = (
            (target_allocated_frames + hold - 1) // hold
        ) * hold
        segment_frames = target_allocated_frames - allocated_frames
        allocated_frames = target_allocated_frames
        arm.move_ctrl(target, segment_frames)
    else:
        lever = joint_position(env, "microwave_lever_joint")
        reached = (
            lever >= target_lever_rad if direction < 0.0 else lever <= target_lever_rad
        )
        if not reached:
            raise ExpertError("knob feedback turn did not reach its configured target")

    if direction > 0.0:
        preload_start = arm.d.ctrl[arm.aids].copy()
        preload_target = preload_start.copy()
        preload_target[4] = np.clip(
            preload_start[4] + KNOB_LEFT_ENDPOINT_PRELOAD_RAD,
            arm.lo[4],
            arm.hi[4],
        )
        arm.move_ctrl(
            preload_target,
            _scaled_frames(arm, KNOB_ENDPOINT_PRELOAD_FRAMES),
        )

    target = arm.d.ctrl[arm.aids].copy()
    other_joint_error = float(np.max(np.abs(target[:4] - before[:4])))
    return float(target[4] - before[4]), other_joint_error


def _centered_knob_release(
    arm: Arm,
    recorder: Any,
    pinch_axis: np.ndarray,
    *,
    grip_pct: float,
    centering_fraction: float = KNOB_RELEASE_CENTERING_FRACTION,
) -> dict[str, float]:
    fixed = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_GEOM, FIXED_JAW_REFERENCE_GEOM)
    moving = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_box2")
    if fixed < 0 or moving < 0:
        raise ExpertError("missing jaw geometry for centered knob release")

    current_pct = _grip_pct_from_ctrl(arm)
    steps = max(
        1, int(np.ceil((grip_pct - current_pct) / KNOB_RELEASE_CENTERED_STEP_PCT))
    )
    diagnostics: dict[str, float] = {}
    for index, next_pct in enumerate(np.linspace(current_pct, grip_pct, steps + 1)[1:]):
        current_fixed = np.asarray(arm.d.geom_xpos[fixed], dtype=float).copy()
        current_moving = np.asarray(arm.d.geom_xpos[moving], dtype=float).copy()
        saved_qpos = arm.d.qpos.copy()
        saved_qvel = arm.d.qvel.copy()
        try:
            arm.d.qpos[arm.qadr[5]] = arm.grip_rad(float(next_pct))
            arm.d.qvel[:] = 0.0
            mujoco.mj_forward(arm.m, arm.d)
            moving_displacement = (
                np.asarray(arm.d.geom_xpos[moving], dtype=float) - current_moving
            )
        finally:
            arm.d.qpos[:] = saved_qpos
            arm.d.qvel[:] = saved_qvel
            mujoco.mj_forward(arm.m, arm.d)

        diagnostics = _goto_reference_geom(
            arm,
            recorder,
            f"knob_release_centered_open_{index}",
            current_fixed - centering_fraction * moving_displacement,
            reference_geom_name=FIXED_JAW_REFERENCE_GEOM,
            approach=APPROACH,
            closure_axis=pinch_axis,
            grip_pct=float(next_pct),
            fixed_wrist_roll_rad=float(arm.qpos()[4]),
            current_seed_only=True,
            frames=KNOB_RELEASE_CENTERED_STEP_FRAMES,
            enforce_side_pose=False,
            position_limit_m=0.008,
        )
    return diagnostics


def _release_knob(
    env: Any, arm: Arm, recorder: Any, spec: KnobStrategy,
    pinch: np.ndarray, centering_fraction: float,
) -> tuple[dict[str, float], list[float]]:
    release_diagnostics = _centered_knob_release(
        arm,
        recorder,
        pinch,
        grip_pct=spec.release_grip_pct,
        centering_fraction=centering_fraction,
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
        frames=cadence.frames(0.24),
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
    _stage(recorder, "knob_post_release_settle")
    stable_samples = []
    for _ in range(KNOB_ENDPOINT_STABLE_SAMPLES):
        arm.step_frames(_scaled_frames(arm, KNOB_ENDPOINT_SAMPLE_FRAMES))
        stable_samples.append(joint_position(env, "microwave_lever_joint"))
    return release_diagnostics, stable_samples


def _select_knob_release_fraction(
    env: Any, arm: Arm, spec: KnobStrategy, pinch: np.ndarray, target: float,
) -> float:
    """Check release and delayed drift on copies before moving the live grasp."""
    candidates = []
    for fraction in (KNOB_RELEASE_CENTERING_FRACTION, 0.8, 0.6, 0.5):
        scratch = mujoco.MjData(arm.m)
        mujoco.mj_copyData(scratch, arm.m, arm.d)
        scratch_env = copy(env)
        scratch_env.data = scratch
        scratch_arm = Arm(arm.m, scratch, action_hold_frames=arm.action_hold_frames)
        scratch_arm.control_tick_index = arm.control_tick_index
        scratch_arm.microwave_tempo_scale = getattr(arm, "microwave_tempo_scale", 1.0)
        try:
            _, samples = _release_knob(
                scratch_env, scratch_arm, None, spec, pinch, fraction
            )
            scratch_arm.step_frames(_scaled_frames(scratch_arm, cadence.frames(4.0)))
            samples.append(joint_position(scratch_env, "microwave_lever_joint"))
        except ExpertError:
            continue
        error = max(abs(value - target) for value in samples)
        # A lever left beyond its mechanical endpoint can be moved by the
        # drawer later, even though it is stationary immediately after release.
        endpoint_clear = min(samples) >= -np.pi / 2.0 + np.deg2rad(0.1)
        candidates.append((
            error > KNOB_ENDPOINT_ERROR_LIMIT_RAD, not endpoint_clear, error, fraction
        ))
        if endpoint_clear and error <= KNOB_ENDPOINT_ERROR_LIMIT_RAD:
            return fraction
    return min(candidates)[3] if candidates else KNOB_RELEASE_CENTERING_FRACTION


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
    config = _config(env)
    requested_target_lever_rad = (
        KNOB_RIGHT_MIN_RAD
        if config is None and spec.wrist_delta_rad < 0.0
        else KNOB_LEFT_MAX_RAD
        if config is None
        else config.knob_final_angle_rad
    )
    target_lever_rad = requested_target_lever_rad
    delta, error = _turn_knob_wrist_segment(
        arm,
        recorder,
        "knob_wrist_turn",
        spec.wrist_delta_rad,
        frames=cadence.frames(2.8),
        env=env,
        target_lever_rad=target_lever_rad,
    )
    _stage(recorder, "knob_load_settle")
    arm.step_frames(_scaled_frames(arm, cadence.frames(0.6)))
    centering_fraction = _select_knob_release_fraction(
        env, arm, spec, pinch, requested_target_lever_rad
    )
    release_diagnostics, stable_samples = _release_knob(
        env, arm, recorder, spec, pinch, centering_fraction
    )
    release_diagnostics["centering_fraction"] = centering_fraction
    stable_errors = [
        abs(value - requested_target_lever_rad) for value in stable_samples
    ]
    knob_endpoint = {
        "requested_angle_rad": requested_target_lever_rad,
        "final_angle_rad": stable_samples[-1],
        "absolute_error_rad": stable_errors[-1],
        "maximum_stable_error_rad": max(stable_errors),
        "stable_samples_rad": stable_samples,
        "stability_span_rad": max(stable_samples) - min(stable_samples),
    }
    return {
        "route": spec.route,
        "grasped": grasped,
        "regrasped": False,
        "commanded_wrist_deltas_rad": [delta],
        "requested_knob_final_angle_rad": requested_target_lever_rad,
        "feedback_knob_target_angle_rad": target_lever_rad,
        "knob_endpoint": knob_endpoint,
        "other_joint_command_error_rad": error,
        "contact_grip_pcts": contact_grip_pcts,
        "pose_diagnostics": pose_diagnostics,
        "release_diagnostics": release_diagnostics,
    }


def _open_door_expert(
    env: Any, arm: Arm, recorder: Any, spec: DoorOpenStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_door_handle_site")
    config = _config(env)
    hook_x_offset = 0.0 if config is None else config.door_hook_x_offset_m
    pull_direction_offset = (
        0.0 if config is None else config.door_pull_direction_offset_rad
    )
    hook_target = (
        spec.hook_target_rad if config is None else config.door_hook_transition_rad
    )
    sweep_target = (
        spec.sweep_target_rad if config is None else config.door_final_angle_rad
    )
    hook_approach = np.asarray(spec.hook_approach_axis, dtype=float)
    hook_closure = np.asarray(spec.hook_closure_axis, dtype=float)
    hook_offset_local = np.asarray(spec.hook_contact_offset_m, dtype=float).copy()
    hook_offset_local[0] += hook_x_offset
    hook_contact = (
        handle + hook_offset_local
        if config is None
        else handle + _body_rotation(env, "microwave_right_door") @ hook_offset_local
    )
    transfer = (
        hook_contact
        - (DOOR_HANDLE_TRANSFER_STANDOFF_M + _path_standoff_m(env)) * hook_approach
        + _path_clearance_lift_m(env) * UP
    )
    _goto_reference_geom(
        arm,
        recorder,
        "door_handle_transfer_clearance",
        transfer,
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
        "door_handle_branch_convergence",
        hook_contact - DOOR_HANDLE_TRANSFER_STANDOFF_M * hook_approach,
        reference_geom_name=spec.hook_reference_geom,
        approach=hook_approach,
        closure_axis=hook_closure,
        grip_pct=spec.approach_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        seed_qpos_rad=ROBOT_INITIAL_QPOS_RAD[:5],
        frames=DOOR_DRAWER_APPROACH_FRAMES,
        enforce_side_pose=False,
    )
    _goto_reference_geom(
        arm,
        recorder,
        "door_handle_waypoint",
        hook_contact
        - (DOOR_HANDLE_WAYPOINT_STANDOFF_M + _path_standoff_m(env)) * hook_approach,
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
        frames=cadence.frames(0.12),
    )
    _drive_door_arc(
        env,
        arm,
        recorder,
        "door_moving_jaw_hook_pull",
        opening=True,
        target_rad=hook_target,
        step_m=0.008,
        max_steps=28,
        contact_offset_local_m=hook_offset_local,
        direction_offset_rad=pull_direction_offset,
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
        frames=cadence.frames(0.24),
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
        contact
        - (0.045 + _path_standoff_m(env)) * sweep_approach
        + _path_clearance_lift_m(env) * UP,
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
    release_target = sweep_target - _door_release_compensation_rad(sweep_target)
    sweep_error = _follow_door_edge_reference(
        env,
        arm,
        recorder,
        "door_closed_jaw_panel_sweep",
        opening=True,
        target_rad=release_target,
        reference_geom_name=spec.sweep_reference_geom,
        approach=sweep_approach,
        closure_axis=sweep_closure,
        grip_pct=spec.sweep_grip_pct,
        wrist_roll_rad=spec.interaction_wrist_roll_rad,
        contact_offset_m=spec.sweep_contact_offset_m,
        waypoints=max(
            12,
            int(np.ceil(abs(release_target - start) / DOOR_OPEN_SWEEP_WAYPOINT_RAD)),
        ),
        waypoint_frames=DOOR_OPEN_SWEEP_WAYPOINT_FRAMES,
    )
    _drive_door_arc(
        env,
        arm,
        recorder,
        "door_closed_jaw_panel_feedback",
        opening=True,
        target_rad=release_target,
        step_m=0.001,
        max_steps=24,
    )
    (
        release_distance_m,
        release_feedback_target,
        release_predictions,
    ) = _solve_door_release_distance(env, arm, sweep_target)
    sweep_end_angle = joint_position(env, "microwave_right_door_joint")
    disengage_angle = joint_position(env, "microwave_right_door_joint")
    _jog(
        arm,
        recorder,
        "door_stage2_straight_disengage",
        _door_outward_normal(disengage_angle),
        release_distance_m,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    _set_grip(
        arm,
        recorder,
        "door_stage2_release_open",
        DOOR_DISENGAGE_GRIP_PCT,
        frames=cadence.frames(0.24),
    )
    final_angle = joint_position(env, "microwave_right_door_joint")
    if final_angle < spec.minimum_sweep_angle_rad:
        raise ExpertError("door disengage ended below the 95-degree minimum")
    if config is not None and not (
        DOOR_EXPERT_FINAL_RANGE_RAD[0] <= final_angle <= DOOR_EXPERT_FINAL_RANGE_RAD[1]
    ):
        raise ExpertError(
            "final door angle is outside the expert 95-to-125-degree band"
        )
    if config is not None and abs(final_angle - sweep_target) > np.deg2rad(4.0):
        raise ExpertError(
            "final door angle missed its feedback target by over 4 degrees"
        )
    return {
        "route": spec.route,
        "grasped": False,
        "hooked": True,
        "hook_contact_offset_local_m": hook_offset_local.tolist(),
        "hook_x_offset_m": hook_x_offset,
        "pull_direction_offset_rad": pull_direction_offset,
        "requested_hook_transition_rad": hook_target,
        "requested_final_door_angle_rad": sweep_target,
        "release_feedback_target_rad": release_feedback_target,
        "release_distance_m": release_distance_m,
        "predicted_release_angles_rad": release_predictions,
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
        - (spec.transfer_outward_clearance_m + _path_standoff_m(env)) * outward_normal
        + spec.transfer_inboard_m * _door_inboard_axis(start)
        + (spec.transfer_lift_m + _path_clearance_lift_m(env)) * UP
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
        contact - (spec.waypoint_standoff_m + _path_standoff_m(env)) * approach_axis,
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
    _jog(
        arm,
        recorder,
        "door_close_retreat_up",
        UP,
        0.040,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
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
    final_angle = joint_position(env, "microwave_right_door_joint")
    return {
        "route": spec.route,
        "grasped": False,
        "contact_residual_m": approach["reference_error_m"],
        "maximum_sweep_residual_m": sweep_error,
        "sweep_waypoints": sweep_waypoints,
        "final_door_angle_rad": final_angle,
    }


def _pull_drawer_expert(
    env: Any, arm: Arm, recorder: Any, spec: DrawerPullStrategy
) -> dict[str, Any]:
    handle = _site(env, "microwave_drawer_handle_site")
    config = _config(env)
    hook_x_offset = 0.0 if config is None else config.drawer_hook_x_offset_m
    target_extension = 0.100 if config is None else config.drawer_final_extension_m
    hook_offset_local = np.asarray(spec.hook_contact_offset_m, dtype=float).copy()
    hook_offset_local[0] += hook_x_offset
    contact = handle + _body_rotation(env, "microwave_drawer") @ hook_offset_local
    approach_axis = np.asarray(spec.approach_axis, dtype=float)
    closure_axis = np.asarray(spec.closure_axis, dtype=float)
    above = _goto_reference_geom(
        arm,
        recorder,
        "drawer_handle_above",
        contact
        - (0.070 + _path_standoff_m(env)) * approach_axis
        + _path_clearance_lift_m(env) * UP,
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
    _set_grip(
        arm,
        recorder,
        "drawer_handle_hook",
        spec.hook_grip_pct,
        frames=cadence.frames(0.16),
    )
    _drive_drawer_open(
        env,
        arm,
        recorder,
        "drawer_hook_pull",
        target_m=target_extension,
        step_m=spec.feedback_step_m,
        maximum_travel_m=spec.pull_m,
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
    final_extension = joint_position(env, "microwave_drawer_joint")
    if config is not None and not (
        DRAWER_COLLECTION_RANGE_M[0] <= final_extension <= 0.110
    ):
        raise ExpertError("final drawer extension is outside the collection band")
    if config is not None and abs(final_extension - target_extension) > 0.004:
        raise ExpertError(
            "final drawer extension missed its feedback target by over 4 mm"
        )
    return {
        "route": spec.route,
        "grasped": False,
        "hooked": True,
        "hook_contact_offset_local_m": hook_offset_local.tolist(),
        "hook_x_offset_m": hook_x_offset,
        "requested_drawer_extension_m": target_extension,
        "insert_residual_m": insert["reference_error_m"],
        "above_residual_m": above["reference_error_m"],
        "final_drawer_extension_m": final_extension,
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
        contact
        - (0.050 + _path_standoff_m(env)) * approach_axis
        + _path_clearance_lift_m(env) * UP,
        reference_geom_name=spec.reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.push_grip_pct,
        fixed_wrist_roll_rad=spec.interaction_wrist_roll_rad,
        seed_qpos_rad=ROBOT_INITIAL_QPOS_RAD[:5],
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
        contact_offset_m=contact - handle,
        reference_geom_name=spec.reference_geom,
        approach=approach_axis,
        closure_axis=closure_axis,
        grip_pct=spec.push_grip_pct,
        wrist_roll_rad=spec.interaction_wrist_roll_rad,
        target_m=(
            min(spec.closed_target_m, 0.001)
            if _config(env) is not None
            and "close_door" in get_task(_config(env).task_id).steps
            else spec.closed_target_m
        ),
        step_m=spec.feedback_step_m,
        # Re-solved poses retain a small preload while the loaded drawer follows.
        max_steps=max(1, int(np.ceil(spec.push_m / spec.feedback_step_m)) + 48),
        settle_frames=spec.closed_settle_frames,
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
    _jog(
        arm,
        recorder,
        "drawer_push_retreat_up",
        UP,
        0.020,
        step_m=DOOR_DRAWER_JOG_STEP_M,
        frames=DOOR_DRAWER_JOG_FRAMES,
    )
    final_extension = joint_position(env, "microwave_drawer_joint")
    final_velocity = _joint_velocity(env, "microwave_drawer_joint")
    if final_extension > DRAWER_CLOSED_MAX_M:
        raise ExpertError("drawer did not stop within 10 mm of fully closed")
    if abs(final_velocity) > 0.005:
        raise ExpertError("drawer retained excessive velocity after closing")
    return {
        "route": spec.route,
        "grasped": False,
        "contact_residual_m": approach["reference_error_m"],
        "final_drawer_extension_m": final_extension,
        "final_drawer_velocity_m_s": final_velocity,
    }


def _place_tiramisu_expert(
    env: Any, arm: Arm, recorder: Any, spec: PlaceTiramisuStrategy
) -> dict[str, Any]:
    cake = _body(env, "tiramisu")
    handle_top = _site(env, "microwave_drawer_handle_top_site")
    config = _config(env)
    if config is None:
        config = sample_episode_config("place_tiramisu_in_drawer", 0, "baseline")
    plan = plan_tiramisu(env, arm, config, spec, _reference_geom_qpos)
    pregrasp, grasp, *loaded = plan.waypoints
    for waypoint, frames in (
        (pregrasp, cadence.frames(1.2)),
        (grasp, cadence.frames(1.4)),
    ):
        _stage(recorder, waypoint.stage)
        arm.move_ctrl(
            np.asarray(waypoint.qpos_rad, dtype=float),
            _scaled_frames(arm, frames),
        )
    pinch_axis = np.asarray(plan.grasp.world_pinch_axis, dtype=float)
    grasped = _grip(
        arm,
        recorder,
        "tiramisu_close",
        "tiramisu",
        pinch_axis=pinch_axis,
        start_pct=spec.approach_grip_pct,
        minimum_contact_force_n=0.0,
        minimum_normal_alignment=0.0,
    )
    if not grasped:
        raise ExpertError("tiramisu did not contact both gripper pads")
    _set_grip(
        arm,
        recorder,
        "tiramisu_squeeze",
        spec.grasp_grip_pct,
        frames=cadence.frames(0.16),
    )
    for index, waypoint in enumerate(loaded):
        _stage(recorder, waypoint.stage)
        frames = (
            cadence.frames(1.4) if index == 0 else TIRAMISU_LOADED_TRANSPORT_FRAMES
        )
        arm.move_ctrl(
            np.asarray(waypoint.qpos_rad, dtype=float),
            _scaled_frames(arm, frames),
        )
        if index == 0 and float(_body(env, "tiramisu")[2]) < cake[2] + 0.008:
            raise ExpertError("tiramisu did not remain held during the planned lift")
    reference = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        FIXED_JAW_REFERENCE_GEOM,
    )
    release_height_above_handle_top = float(
        env.data.geom_xpos[reference][2] - handle_top[2]
    )
    _set_grip(
        arm,
        recorder,
        "tiramisu_release",
        spec.approach_grip_pct,
        frames=cadence.frames(0.24),
    )
    _stage(recorder, "tiramisu_release_settle")
    arm.step_frames(_scaled_frames(
        arm,
        cadence.frames(1.2)
        if plan.grasp.local_point_m[2] > 0.004
        else TIRAMISU_RELEASE_SETTLE_FRAMES,
    ))
    _jog(
        arm,
        recorder,
        "tiramisu_retreat_back",
        -APPROACH,
        0.050,
        step_m=TIRAMISU_RETREAT_JOG_STEP_M,
        frames=TIRAMISU_RETREAT_JOG_FRAMES,
    )
    _jog(
        arm,
        recorder,
        "tiramisu_retreat",
        UP,
        spec.retreat_lift_m,
        step_m=TIRAMISU_RETREAT_JOG_STEP_M,
        frames=TIRAMISU_RETREAT_JOG_FRAMES,
    )
    return {
        "route": spec.route,
        "grasped": bool(grasped),
        "grasp_residual_m": plan.grasp_position_residual_m,
        "release_height_above_handle_top_m": release_height_above_handle_top,
        "initial_tiramisu_center_m": cake.tolist(),
        "final_tiramisu_center_m": _body(env, "tiramisu").tolist(),
        "tiramisu_plan": plan.to_dict(),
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
    initial_lever = joint_position(env, "microwave_lever_joint")
    initial = None
    if task_id in JOINT_BY_TASK:
        initial = joint_position(env, JOINT_BY_TASK[task_id])
    route = expert(env, arm, recorder, policy)
    final_lever = joint_position(env, "microwave_lever_joint")
    if task_id == "place_tiramisu_in_drawer":
        completed = evaluate_task(env, atom_spec)
    else:
        completed = evaluate_task(env, atom_spec, initial_position=initial)
    return {
        "step_index": step_index,
        "task_id": task_id,
        "initial_lever_angle_rad": initial_lever,
        "final_lever_angle_rad": final_lever,
        "lever_change_rad": abs(final_lever - initial_lever),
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


def _home_tcp_position(arm: Arm) -> np.ndarray:
    scratch = mujoco.MjData(arm.m)
    scratch.qpos[:] = arm.d.qpos
    scratch.qpos[arm.qadr] = ROBOT_INITIAL_QPOS_RAD
    scratch.qvel[:] = 0.0
    mujoco.mj_forward(arm.m, scratch)
    return np.asarray(scratch.site_xpos[arm.tcp], dtype=float).copy()


def _open_door_cartesian_targets(
    arm: Arm,
    target: np.ndarray,
) -> tuple[np.ndarray, ...]:
    start_position = arm.tcp_pos()
    start_qpos = arm.qpos()
    delta = target - start_position
    distance = float(np.linalg.norm(delta))
    steps = max(1, int(np.ceil(distance / FAST_RETURN_JOG_STEP_M)))
    grip = float(arm.d.ctrl[arm.aids][5])
    targets: list[np.ndarray] = []
    for index, alpha in enumerate(np.linspace(0.0, 1.0, steps + 1)[1:], start=1):
        if index == steps:
            qpos = ROBOT_INITIAL_QPOS_RAD[:5].copy()
        else:
            position = start_position + alpha * delta
            seed = (1.0 - alpha) * start_qpos[:5] + alpha * ROBOT_INITIAL_QPOS_RAD[:5]
            qpos, residual = arm.solve_ik(position, seed, float(seed[4]))
            if residual > 0.004:
                raise ExpertError(
                    f"open-door straight return IK error {residual:.4f} m"
                )
        targets.append(np.array([*qpos, grip], dtype=float))
    return tuple(targets)


def _open_door_return_is_collision_free(
    arm: Arm,
    targets: tuple[np.ndarray, ...],
) -> bool:
    shoulder = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan")
    robot_root = int(arm.m.jnt_bodyid[shoulder])

    def is_robot_body(body: int) -> bool:
        while body:
            if body == robot_root:
                return True
            body = int(arm.m.body_parentid[body])
        return False

    robot_geoms = {
        geom
        for geom in range(arm.m.ngeom)
        if is_robot_body(int(arm.m.geom_bodyid[geom]))
    }
    table_geom = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_GEOM, "table")

    class ContactProbe:
        collided = False

        def before_step(self, _data: mujoco.MjData) -> None:
            return

        def capture(self, data: mujoco.MjData) -> None:
            for contact in data.contact[: data.ncon]:
                pair = {int(contact.geom1), int(contact.geom2)}
                if table_geom in pair and pair.intersection(robot_geoms):
                    self.collided = True

    scratch_data = mujoco.MjData(arm.m)
    mujoco.mj_copyData(scratch_data, arm.m, arm.d)
    probe = ContactProbe()
    scratch_arm = Arm(
        arm.m, scratch_data, probe, action_hold_frames=arm.action_hold_frames
    )
    scratch_arm.control_tick_index = arm.control_tick_index
    scratch_arm.microwave_tempo_scale = float(
        getattr(arm, "microwave_tempo_scale", 1.0)
    )
    for target in targets:
        scratch_arm.move_ctrl(
            target,
            _scaled_frames(scratch_arm, FAST_RETURN_JOG_FRAMES),
        )
    scratch_arm.move_ctrl(
        ROBOT_INITIAL_QPOS_RAD,
        _scaled_frames(scratch_arm, OPEN_DOOR_HOME_SETTLE_FRAMES),
    )
    return not probe.collided


def _return_open_door_home(arm: Arm, recorder: Any) -> None:
    target = _home_tcp_position(arm)
    targets = _open_door_cartesian_targets(arm, target)
    if not _open_door_return_is_collision_free(arm, targets):
        raise ExpertError("open-door straight return is not collision-free")
    _stage(recorder, "open_door_return_home_cartesian_line")
    for cartesian_target in targets:
        arm.move_ctrl(
            cartesian_target,
            _scaled_frames(arm, FAST_RETURN_JOG_FRAMES),
        )
    _stage(recorder, "open_door_return_home_joint_settle")
    arm.move_ctrl(
        ROBOT_INITIAL_QPOS_RAD,
        _scaled_frames(arm, OPEN_DOOR_HOME_SETTLE_FRAMES),
    )


def _return_after_atom(
    arm: Arm,
    recorder: Any,
    task_id: str,
) -> None:
    if task_id == "open_door":
        _return_open_door_home(arm, recorder)
    elif task_id == "place_tiramisu_in_drawer":
        _return_home(
            arm,
            recorder,
            jog_step_m=TIRAMISU_RETREAT_JOG_STEP_M,
            jog_frames=TIRAMISU_RETREAT_JOG_FRAMES,
            home_frames=cadence.frames(1.2),
            smooth=True,
        )
    elif task_id in {"pull_drawer", "push_drawer"}:
        _stage(recorder, "return_home")
        arm.move_ctrl(
            ROBOT_INITIAL_QPOS_RAD,
            _scaled_frames(arm, DRAWER_RETURN_HOME_FRAMES),
        )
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


def execute_expert(
    env: Any,
    spec: MicrowaveTaskSpec,
    recorder: Any,
    episode_config: MicrowaveEpisodeConfig | None = None,
    *,
    action_hold_frames: int = ACTION_HOLD_CONTROL_TICKS,
) -> dict[str, Any]:
    try:
        registered = get_task(spec.task_id)
    except ValueError as error:
        raise ValueError(f"unsupported microwave task {spec.task_id!r}") from error
    if tuple(spec.steps) != registered.steps:
        raise ValueError(f"microwave task {spec.task_id!r} steps differ from catalog")
    if episode_config is None:
        episode_config = _config(env)
    if episode_config is None:
        episode_config = sample_episode_config(spec.task_id, 0, "baseline")
    if episode_config.task_id != spec.task_id:
        raise ValueError("episode config does not match the expert task")
    if hasattr(env, "episode_config"):
        env.episode_config = episode_config

    arm = Arm(
        env.model,
        env.data,
        recorder,
        action_hold_frames=action_hold_frames,
    )
    bind_arm = getattr(recorder, "bind_arm", None)
    if bind_arm is not None:
        bind_arm(arm)
    arm.microwave_tempo_scale = episode_config.tempo_scale
    arm.step_frames(_scaled_frames(arm, SETTLE_FRAMES))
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

    _return_after_atom(arm, recorder, phases[-1]["task_id"])
    _stage(recorder, "final_settle")
    if "place_tiramisu_in_drawer" in spec.steps:
        final_settle_frames = cadence.frames(2.4 if spec.is_long_horizon else 1.2)
    else:
        final_settle_frames = SETTLE_FRAMES
    arm.step_frames(_scaled_frames(arm, final_settle_frames))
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
        "episode_config": episode_config.to_dict(),
    }


__all__ = [
    "DOOR_EXPERT_FINAL_RANGE_RAD",
    "KNOB_ENDPOINT_ERROR_LIMIT_RAD",
    "ExpertError",
    "execute_expert",
    "knob_endpoint_error_limit_rad",
    "wrist_only_target",
]
