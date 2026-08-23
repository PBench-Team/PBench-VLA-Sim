"""Scripted S2 experts for the three microwave mechanisms."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from tasks.common.arm import Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.microwave.catalog import MicrowaveTaskSpec
from tasks.microwave.success import evaluate_task, joint_position

SETTLE_FRAMES = 20
APPROACH = np.array([0.0, 1.0, 0.0])
FIXED_JAW_REFERENCE_GEOM = "fixed_jaw_box4"
FINGER_FORWARD_LOCAL = np.array([0.0, 0.0, 1.0])
GRIPPER_CLOSURE_LOCAL = np.array([-1.0, 0.0, 0.0])
GRASP_POSITION_LIMIT_M = 0.004
SIDE_APPROACH_LIMIT_RAD = np.deg2rad(42.0)
SIDE_APPROACH_TILT_LIMIT_RAD = np.deg2rad(12.0)
GRASP_ROTATION_WEIGHT_M = 0.006
DOOR_HANDLE_SLOT_PULL_DIRECTION = np.array([0.42, -0.91, 0.0])
DOOR_HANDLE_SLOT_PULL_M = 0.115
DOOR_UPPER_SWEEP_TARGET_RAD = np.deg2rad(110.0)
RETURN_HOME_RETRACT_M = 0.090
RETURN_HOME_LIFT_M = 0.070
RETURN_HOME_FRAMES = 150
DRAWER_INNER_HANDLE_SWEEP_ENTRY_QPOS_RAD = np.array(
    [0.465, -0.210, -0.223, 1.480, -1.600]
)
DRAWER_INNER_HANDLE_RESEAT_QPOS_RAD = (
    np.array([0.472, -0.019, 1.201, -1.231, -1.563]),
    np.array([0.594, -0.015, 1.518, -1.662, -1.571]),
)
DRAWER_RATCHET_PULLS_M = (0.022, 0.018)
DRAWER_HOOK_GRIP_PCT = 30.0
KNOB_GRASP_HALF_WIDTH_M = 0.006
KNOB_CLEARANCE_DROP_M = 0.042
KNOB_CLEARANCE_DIRECT_RETRACT_M = 0.120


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


def _site_at_joint(env: Any, site_name: str, joint_name: str, value: float) -> np.ndarray:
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
        raise ExpertError("grasp axis must be nonzero")
    return result / norm


def _grasp_rotation(approach: np.ndarray, closure_axis: np.ndarray) -> np.ndarray:
    """Site rotation with finger length along approach and jaw closure transverse."""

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


def _fixed_jaw_qpos(
    arm: Arm,
    desired_position: np.ndarray,
    *,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    positive_wrist_headroom: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve fixed-tip position plus the physical finger/closure frame."""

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
    shoulder = mujoco.mj_name2id(
        arm.m, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan"
    )
    shoulder_position = np.asarray(arm.d.xanchor[shoulder], dtype=float)
    pan = float(
        np.arctan2(
            target[0] - shoulder_position[0],
            target[1] - shoulder_position[1],
        )
    )
    roll_seed = np.pi / 2.0 if closure_axis[0] < 0.0 else -np.pi / 2.0
    current = arm.qpos()[:5]
    seeds = (
        current,
        np.array([pan, 0.35, 1.30, -1.55, roll_seed]),
        np.array([pan, -0.15, 1.50, -1.35, roll_seed]),
    )
    jacp = np.zeros((3, arm.m.nv), dtype=float)
    jacr = np.zeros((3, arm.m.nv), dtype=float)
    candidates: list[tuple[tuple[float, ...], np.ndarray, dict[str, float]]] = []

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
            wrist_headroom = float(arm.hi[4] - qpos[4])
            diagnostics = {
                "fixed_jaw_error_m": position_error,
                "approach_error_rad": approach_error,
                "closure_axis_error_rad": closure_error,
                "horizontal_tilt_rad": horizontal_tilt,
                "rotation_error_rad": rotation_error,
                "positive_wrist_headroom_rad": wrist_headroom,
                "closure_axis_x": float(closure_world[0]),
                "closure_axis_y": float(closure_world[1]),
                "closure_axis_z": float(closure_world[2]),
            }
            headroom_violation = max(0.0, positive_wrist_headroom - wrist_headroom)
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


def _aligned_fixed_contact(
    arm: Arm,
    center: np.ndarray,
    half_width_m: float,
    *,
    approach: np.ndarray,
    closure_axis: np.ndarray,
    grip_pct: float,
    positive_wrist_headroom: float = 0.0,
) -> np.ndarray:
    """Place the fixed pad on the real, kinematically reached closure line."""

    target = np.asarray(center, dtype=float) - half_width_m * _unit(closure_axis)
    for _ in range(3):
        _, diagnostics = _fixed_jaw_qpos(
            arm,
            target,
            approach=approach,
            closure_axis=closure_axis,
            grip_pct=grip_pct,
            positive_wrist_headroom=positive_wrist_headroom,
        )
        reached_closure = np.array(
            [
                diagnostics["closure_axis_x"],
                diagnostics["closure_axis_y"],
                diagnostics["closure_axis_z"],
            ]
        )
        target = np.asarray(center, dtype=float) - half_width_m * reached_closure
    return target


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
    positive_wrist_headroom: float = 0.0,
    enforce_side_pose: bool = True,
) -> dict[str, float]:
    qpos, diagnostics = _fixed_jaw_qpos(
        arm,
        desired_position,
        approach=approach,
        closure_axis=closure_axis,
        grip_pct=grip_pct,
        positive_wrist_headroom=positive_wrist_headroom,
    )
    position_limit = GRASP_POSITION_LIMIT_M if enforce_side_pose else 0.010
    if diagnostics["fixed_jaw_error_m"] > position_limit:
        raise ExpertError(
            f"{stage} fixed-jaw IK error "
            f"{diagnostics['fixed_jaw_error_m']:.4f} m"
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
    if diagnostics["positive_wrist_headroom_rad"] < positive_wrist_headroom - 1e-4:
        raise ExpertError(f"{stage} lacks wrist headroom for the requested turn")
    _stage(recorder, stage)
    arm.move_ctrl(np.array([*qpos, arm.grip_rad(grip_pct)]), frames)
    return diagnostics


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


def _release(arm: Arm, recorder: Any, stage: str) -> None:
    _stage(recorder, stage)
    target = arm.d.ctrl[arm.aids].copy()
    target[5] = arm.grip_rad(100.0)
    arm.move_ctrl(target, 20)


def _closed(arm: Arm, recorder: Any, stage: str) -> None:
    _stage(recorder, stage)
    target = arm.d.ctrl[arm.aids].copy()
    target[5] = arm.grip_rad(0.0)
    arm.move_ctrl(target, 30)


def _return_home(arm: Arm, recorder: Any) -> None:
    _stage(recorder, "return_home_lift")
    arm.jog(np.array([0.0, 0.0, 1.0]), RETURN_HOME_LIFT_M, frames=4)
    _stage(recorder, "return_home_retract")
    arm.jog(-APPROACH, RETURN_HOME_RETRACT_M, frames=4)
    _stage(recorder, "return_home")
    arm.move_ctrl(ROBOT_INITIAL_QPOS_RAD, RETURN_HOME_FRAMES)


def _door_expert(env: Any, arm: Arm, recorder: Any) -> dict[str, Any]:
    slot = _site(env, "microwave_door_handle_slot_site")
    pinch_axis = np.array([1.0, 0.0, 0.0])
    _closed(arm, recorder, "door_close_gripper_tip")
    _goto_fixed_jaw(
        arm,
        recorder,
        "door_handle_slot_waypoint",
        slot - 0.050 * APPROACH + np.array([0.0, 0.0, 0.020]),
        grip_pct=0.0,
        approach=APPROACH,
        closure_axis=pinch_axis,
        frames=50,
        enforce_side_pose=False,
    )
    slot_diagnostics = _goto_fixed_jaw(
        arm,
        recorder,
        "door_handle_slot_insert",
        slot,
        grip_pct=0.0,
        approach=APPROACH,
        closure_axis=pinch_axis,
        frames=50,
        enforce_side_pose=False,
    )

    _stage(recorder, "door_handle_slot_pull_partial")
    arm.jog(
        DOOR_HANDLE_SLOT_PULL_DIRECTION,
        DOOR_HANDLE_SLOT_PULL_M,
        step_m=0.0015,
        frames=4,
    )

    _stage(recorder, "door_handle_slot_retreat")
    arm.jog(-APPROACH, 0.030, frames=3)
    arm.jog(np.array([0.0, 0.0, 1.0]), 0.020, frames=3)
    angle = max(joint_position(env, "microwave_right_door_joint"), 0.0)
    upper = _site_at_joint(
        env,
        "microwave_door_upper_left_frame_site",
        "microwave_right_door_joint",
        angle,
    )
    top_down = np.array([0.0, 0.0, -1.0])
    _goto_fixed_jaw(
        arm,
        recorder,
        "door_upper_left_frame_waypoint",
        upper + np.array([0.0, 0.0, 0.040]),
        grip_pct=0.0,
        approach=top_down,
        closure_axis=pinch_axis,
        frames=60,
        enforce_side_pose=False,
    )
    upper_diagnostics = _goto_fixed_jaw(
        arm,
        recorder,
        "door_upper_left_frame_contact",
        upper,
        grip_pct=0.0,
        approach=top_down,
        closure_axis=pinch_axis,
        frames=35,
        enforce_side_pose=False,
    )
    previous = upper
    for angle_rad in np.linspace(
        angle + np.deg2rad(8.0),
        DOOR_UPPER_SWEEP_TARGET_RAD,
        14,
    ):
        target = _site_at_joint(
            env,
            "microwave_door_upper_left_frame_site",
            "microwave_right_door_joint",
            angle_rad,
        )
        delta = target - previous
        _stage(recorder, f"door_frame_sweep_{int(round(np.rad2deg(angle_rad)))}")
        arm.jog(
            delta,
            float(np.linalg.norm(delta)),
            step_m=0.0010,
            frames=5,
        )
        previous = target
    _stage(recorder, "door_retreat")
    arm.jog(np.array([0.0, 0.0, 1.0]), 0.050, frames=3)
    arm.jog(-APPROACH, 0.050, frames=3)
    return {
        "route": "closed_tip_slot_pull_then_upper_left_frame_sweep",
        "grasped": False,
        "pose_diagnostics": {
            "slot": slot_diagnostics,
            "upper_left_frame": upper_diagnostics,
        },
    }


def _drawer_expert(env: Any, arm: Arm, recorder: Any) -> dict[str, Any]:
    door_route = _door_expert(env, arm, recorder)
    _stage(recorder, "drawer_inner_handle_sweep_entry")
    arm.move_ctrl(
        np.array([*DRAWER_INNER_HANDLE_SWEEP_ENTRY_QPOS_RAD, arm.grip_rad(0.0)]),
        60,
    )
    for index, (qpos, pull_m) in enumerate(
        zip(DRAWER_INNER_HANDLE_RESEAT_QPOS_RAD, DRAWER_RATCHET_PULLS_M),
        start=1,
    ):
        _stage(recorder, f"drawer_inner_handle_reseat_{index}")
        arm.move_ctrl(
            np.array([*qpos, arm.grip_rad(DRAWER_HOOK_GRIP_PCT)]),
            45,
        )
        _stage(recorder, f"drawer_ratcheted_pull_{index}")
        arm.jog(
            -APPROACH,
            pull_m,
            step_m=0.001,
            frames=4,
        )
    _stage(recorder, "drawer_retreat")
    arm.jog(np.array([0.0, 0.0, 1.0]), 0.065, frames=3)
    arm.jog(APPROACH, 0.050, frames=3)
    return {
        "route": "open_door_then_camera_up_inner_handle_ratchet",
        "grasped": False,
        "door_route": door_route,
    }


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


def _knob_expert(env: Any, arm: Arm, recorder: Any) -> dict[str, Any]:
    knob = _site(env, "microwave_lever_grasp_site")
    # The +X closure branch leaves enough positive wrist travel for the
    # subsequent clockwise 90-degree command while keeping the fingers along Y.
    pinch_axis = np.array([1.0, 0.0, 0.0])
    wrist_turn = np.deg2rad(90.0)
    fixed_contact = _aligned_fixed_contact(
        arm,
        knob,
        KNOB_GRASP_HALF_WIDTH_M,
        approach=APPROACH,
        closure_axis=pinch_axis,
        grip_pct=20.0,
        positive_wrist_headroom=wrist_turn,
    )
    _goto_fixed_jaw(
        arm,
        recorder,
        "knob_safe_waypoint",
        fixed_contact - 0.060 * APPROACH + np.array([0.0, 0.0, 0.050]),
        grip_pct=0.0,
        approach=APPROACH,
        closure_axis=pinch_axis,
        frames=55,
        positive_wrist_headroom=wrist_turn,
        enforce_side_pose=False,
    )
    pregrasp_diagnostics = _goto_fixed_jaw(
        arm,
        recorder,
        "knob_pregrasp",
        fixed_contact - 0.030 * APPROACH,
        grip_pct=20.0,
        approach=APPROACH,
        closure_axis=pinch_axis,
        positive_wrist_headroom=wrist_turn,
        frames=70,
        enforce_side_pose=False,
    )
    grasp_diagnostics = _goto_fixed_jaw(
        arm,
        recorder,
        "knob_grasp",
        fixed_contact,
        grip_pct=20.0,
        approach=APPROACH,
        closure_axis=pinch_axis,
        frames=35,
        positive_wrist_headroom=wrist_turn,
        enforce_side_pose=False,
    )
    grasped = _grip(
        arm,
        recorder,
        "knob_close",
        "microwave_lever",
        pinch_axis=pinch_axis,
        start_pct=20.0,
        minimum_contact_force_n=0.0,
        minimum_normal_alignment=0.0,
    )
    if not grasped:
        raise ExpertError("knob did not contact both gripper pads")
    before = arm.d.ctrl[arm.aids].copy()
    target = wrist_only_target(before, wrist_turn, arm.lo, arm.hi)
    _stage(recorder, "knob_wrist_clockwise_90")
    arm.move_ctrl(target, 100)
    other_joint_command_error = float(np.max(np.abs(target[:4] - before[:4])))
    _release(arm, recorder, "knob_release")
    _stage(recorder, "knob_clearance_drop")
    arm.jog(
        np.array([0.0, 0.0, -1.0]),
        KNOB_CLEARANCE_DROP_M,
        step_m=0.004,
        frames=2,
    )
    _stage(recorder, "knob_clearance_direct_retract")
    arm.jog(
        pinch_axis,
        KNOB_CLEARANCE_DIRECT_RETRACT_M,
        step_m=0.004,
        frames=2,
    )
    return {
        "route": "grasp_then_wrist_only_clockwise_90",
        "grasped": grasped,
        "commanded_wrist_delta_rad": float(target[4] - before[4]),
        "other_joint_command_error_rad": other_joint_command_error,
        "pose_diagnostics": {
            "pregrasp": pregrasp_diagnostics,
            "grasp": grasp_diagnostics,
        },
    }


def execute_expert(env: Any, spec: MicrowaveTaskSpec, recorder: Any) -> dict[str, Any]:
    arm = Arm(env.model, env.data, recorder)
    arm.step_frames(SETTLE_FRAMES)
    initial = joint_position(env, {
        "open_door": "microwave_right_door_joint",
        "pull_drawer": "microwave_drawer_joint",
        "turn_knob": "microwave_lever_joint",
    }[spec.task_id])
    if spec.task_id == "open_door":
        route = _door_expert(env, arm, recorder)
    elif spec.task_id == "pull_drawer":
        route = _drawer_expert(env, arm, recorder)
    elif spec.task_id == "turn_knob":
        route = _knob_expert(env, arm, recorder)
    else:
        raise ValueError(f"unsupported microwave task {spec.task_id!r}")
    completed = evaluate_task(env, spec, initial_position=initial)
    _return_home(arm, recorder)
    _stage(recorder, "final_settle")
    arm.step_frames(SETTLE_FRAMES)
    home_error = float(np.max(np.abs(arm.qpos() - ROBOT_INITIAL_QPOS_RAD)))
    return {
        **route,
        "completion_evaluation": completed,
        "evaluation": evaluate_task(env, spec, initial_position=initial),
        "home_error_rad": home_error,
    }


__all__ = ["ExpertError", "execute_expert", "wrist_only_target"]
