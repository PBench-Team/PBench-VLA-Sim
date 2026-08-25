"""Physical success criteria for seven atoms and four composite tasks."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from tasks.assets.microwave.model import (
    DRAWER_FLOOR_TOP_LOCAL_Z_M,
    DRAWER_OPENING_CENTER_LOCAL_M,
    DRAWER_OPENING_HALF_XY_M,
    DRAWER_RIM_LOCAL_Z_M,
)
from tasks.common.placement import containment_metrics
from tasks.microwave.catalog import MicrowaveTaskSpec

DOOR_OPEN_MIN_RAD = np.deg2rad(70.0)
DOOR_CLOSED_MAX_RAD = np.deg2rad(5.0)
DOOR_CLOSE_ROBUSTNESS_MIN_RAD = np.deg2rad(10.0)
DRAWER_OPEN_MIN_M = 0.090
DRAWER_CLOSED_MAX_M = 0.010
DRAWER_PUSH_ROBUSTNESS_MIN_M = 0.015
KNOB_LEFT_MAX_RAD = np.deg2rad(-80.0)
KNOB_RIGHT_MIN_RAD = np.deg2rad(-10.0)
MIN_TIRAMISU_SOLID_XY_FRACTION = 0.90

# Compatibility constants used by the existing expert draft.
DOOR_SUCCESS_RAD = DOOR_OPEN_MIN_RAD
DRAWER_SUCCESS_M = DRAWER_OPEN_MIN_M
KNOB_SUCCESS_RAD = KNOB_LEFT_MAX_RAD

JOINT_BY_TASK = {
    "open_door": "microwave_right_door_joint",
    "close_door": "microwave_right_door_joint",
    "pull_drawer": "microwave_drawer_joint",
    "push_drawer": "microwave_drawer_joint",
    "turn_knob_left_to_right": "microwave_lever_joint",
    "turn_knob_right_to_left": "microwave_lever_joint",
}


def joint_position(env: Any, joint_name: str) -> float:
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return float(env.data.qpos[env.model.jnt_qposadr[joint]])


def drawer_interior_bounds(env: Any) -> dict[str, Any]:
    """Return the moving drawer opening in world coordinates."""

    mujoco.mj_forward(env.model, env.data)
    drawer = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "microwave_drawer")
    rotation = np.asarray(env.data.xmat[drawer], dtype=float).reshape(3, 3)
    position = np.asarray(env.data.xpos[drawer], dtype=float)
    center_local = np.array([*DRAWER_OPENING_CENTER_LOCAL_M, 0.0])
    center = position + rotation @ center_local
    floor = position + rotation @ np.array([0.0, 0.0, DRAWER_FLOOR_TOP_LOCAL_Z_M])
    rim = position + rotation @ np.array([0.0, 0.0, DRAWER_RIM_LOCAL_Z_M])
    return {
        "center_xy_m": center[:2].tolist(),
        "half_opening_xy_m": list(DRAWER_OPENING_HALF_XY_M),
        "yaw_rad": float(np.arctan2(rotation[1, 0], rotation[0, 0])),
        "bottom_z": float(floor[2]),
        "rim_z": float(rim[2]),
    }


def tiramisu_placement_metrics(env: Any) -> dict[str, Any]:
    bounds = drawer_interior_bounds(env)
    metrics = containment_metrics(
        env.model,
        env.data,
        {"microwave_drawer": bounds},
        ["tiramisu"],
        min_solid_xy_fraction=MIN_TIRAMISU_SOLID_XY_FRACTION,
    )["tiramisu"]["microwave_drawer"]
    return {**metrics, "drawer_interior": bounds}


def _mechanism_evaluation(
    task_id: str,
    initial: float,
    final: float,
) -> dict[str, Any]:
    if task_id == "open_door":
        initial_endpoint = initial <= DOOR_CLOSED_MAX_RAD
        target_endpoint = final >= DOOR_OPEN_MIN_RAD
        direction = final > initial
        threshold = DOOR_OPEN_MIN_RAD
    elif task_id == "close_door":
        initial_endpoint = initial >= DOOR_CLOSE_ROBUSTNESS_MIN_RAD
        target_endpoint = final <= DOOR_CLOSED_MAX_RAD
        direction = final < initial
        threshold = DOOR_CLOSED_MAX_RAD
    elif task_id == "pull_drawer":
        initial_endpoint = initial <= DRAWER_CLOSED_MAX_M
        target_endpoint = final >= DRAWER_OPEN_MIN_M
        direction = final > initial
        threshold = DRAWER_OPEN_MIN_M
    elif task_id == "push_drawer":
        initial_endpoint = initial >= DRAWER_PUSH_ROBUSTNESS_MIN_M
        target_endpoint = final <= DRAWER_CLOSED_MAX_M
        direction = final < initial
        threshold = DRAWER_CLOSED_MAX_M
    elif task_id == "turn_knob_left_to_right":
        initial_endpoint = initial <= KNOB_LEFT_MAX_RAD
        target_endpoint = final >= KNOB_RIGHT_MIN_RAD
        direction = final > initial
        threshold = KNOB_RIGHT_MIN_RAD
    elif task_id == "turn_knob_right_to_left":
        initial_endpoint = initial >= KNOB_RIGHT_MIN_RAD
        target_endpoint = final <= KNOB_LEFT_MAX_RAD
        direction = final < initial
        threshold = KNOB_LEFT_MAX_RAD
    else:
        raise ValueError(f"unsupported microwave mechanism task {task_id!r}")
    return {
        "success": bool(initial_endpoint and target_endpoint and direction),
        "initial_endpoint_satisfied": bool(initial_endpoint),
        "target_endpoint_satisfied": bool(target_endpoint),
        "direction_satisfied": bool(direction),
        "threshold": float(threshold),
    }


def _composite_evaluation(
    env: Any,
    spec: MicrowaveTaskSpec,
    *,
    completed_steps: Sequence[str] | None,
    step_results: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    if completed_steps is None or step_results is None:
        raise ValueError(f"{spec.task_id} success requires completed steps and results")
    if not step_results or len(step_results) > len(spec.steps):
        raise ValueError("step_results must be a non-empty task-sequence prefix")

    door_target: str | None = None
    drawer_target: str | None = None
    lever_target: str | None = None
    requires_tiramisu = False
    for step in spec.steps:
        if step == "open_door":
            door_target = "open"
        elif step == "close_door":
            door_target = "closed"
        elif step == "pull_drawer":
            drawer_target = "open"
        elif step == "push_drawer":
            drawer_target = "closed"
        elif step == "turn_knob_left_to_right":
            lever_target = "right"
        elif step == "turn_knob_right_to_left":
            lever_target = "left"
        elif step == "place_tiramisu_in_drawer":
            requires_tiramisu = True

    door_angle = joint_position(env, "microwave_right_door_joint")
    drawer_extension = joint_position(env, "microwave_drawer_joint")
    lever_angle = joint_position(env, "microwave_lever_joint")
    target_checks: dict[str, bool] = {}
    if door_target == "open":
        target_checks["door_open"] = bool(door_angle >= DOOR_OPEN_MIN_RAD)
    elif door_target == "closed":
        target_checks["door_closed"] = bool(door_angle <= DOOR_CLOSED_MAX_RAD)
    if drawer_target == "open":
        target_checks["drawer_open"] = bool(drawer_extension >= DRAWER_OPEN_MIN_M)
    elif drawer_target == "closed":
        target_checks["drawer_closed"] = bool(drawer_extension <= DRAWER_CLOSED_MAX_M)
    if lever_target == "left":
        target_checks["knob_left"] = bool(lever_angle <= KNOB_LEFT_MAX_RAD)
    elif lever_target == "right":
        target_checks["knob_right"] = bool(lever_angle >= KNOB_RIGHT_MIN_RAD)

    placement = None
    if requires_tiramisu:
        placement = tiramisu_placement_metrics(env)
        target_checks["tiramisu_contained"] = bool(placement["contained"])

    evaluated_steps = [dict(result) for result in step_results]
    sequence_valid = tuple(completed_steps) == spec.steps
    steps_succeeded = all(result.get("success") is True for result in evaluated_steps)
    targets_satisfied = bool(target_checks) and all(target_checks.values())
    success = bool(sequence_valid and steps_succeeded and targets_satisfied)
    if not steps_succeeded:
        failure_reason = "step_success_false"
    elif not sequence_valid:
        failure_reason = "wrong_step_sequence"
    elif not targets_satisfied:
        failure_reason = "final_target_false"
    else:
        failure_reason = None
    result = {
        "success": success,
        "task_id": spec.task_id,
        "task_index": spec.task_index,
        "failure_reason": failure_reason,
        "completed_steps": list(completed_steps),
        "sequence_valid": sequence_valid,
        "step_results": evaluated_steps,
        "target_checks": target_checks,
        "door_angle_rad": door_angle,
        "drawer_extension_m": drawer_extension,
        "lever_angle_rad": lever_angle,
    }
    if placement is not None:
        result["placement"] = placement
    return result


def evaluate_task(
    env: Any,
    spec: MicrowaveTaskSpec,
    *,
    initial_position: float | None = None,
    completed_steps: Sequence[str] | None = None,
    step_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    if spec.is_long_horizon:
        return _composite_evaluation(
            env,
            spec,
            completed_steps=completed_steps,
            step_results=step_results,
        )
    if spec.task_id == "place_tiramisu_in_drawer":
        placement = tiramisu_placement_metrics(env)
        door_angle = joint_position(env, "microwave_right_door_joint")
        drawer_extension = joint_position(env, "microwave_drawer_joint")
        door_open = door_angle >= DOOR_OPEN_MIN_RAD
        drawer_open = drawer_extension >= DRAWER_OPEN_MIN_M
        return {
            "success": bool(placement["contained"] and door_open and drawer_open),
            "task_id": spec.task_id,
            "placement": placement,
            "door_open": bool(door_open),
            "drawer_open": bool(drawer_open),
            "door_angle_rad": door_angle,
            "drawer_extension_m": drawer_extension,
        }

    if initial_position is None:
        raise ValueError(f"{spec.task_id} success requires its initial joint position")
    joint_name = JOINT_BY_TASK[spec.task_id]
    final = joint_position(env, joint_name)
    transition = _mechanism_evaluation(spec.task_id, initial_position, final)
    if spec.task_id in {"pull_drawer", "push_drawer"}:
        door_angle = joint_position(env, "microwave_right_door_joint")
        transition["door_open"] = bool(door_angle >= DOOR_OPEN_MIN_RAD)
        transition["door_angle_rad"] = door_angle
        transition["success"] = bool(transition["success"] and transition["door_open"])
    return {
        **transition,
        "task_id": spec.task_id,
        "joint_name": joint_name,
        "initial_position": float(initial_position),
        "final_position": final,
    }


__all__ = [
    "DOOR_CLOSED_MAX_RAD",
    "DOOR_CLOSE_ROBUSTNESS_MIN_RAD",
    "DOOR_OPEN_MIN_RAD",
    "DRAWER_CLOSED_MAX_M",
    "DRAWER_OPEN_MIN_M",
    "DRAWER_PUSH_ROBUSTNESS_MIN_M",
    "KNOB_LEFT_MAX_RAD",
    "KNOB_RIGHT_MIN_RAD",
    "MIN_TIRAMISU_SOLID_XY_FRACTION",
    "drawer_interior_bounds",
    "evaluate_task",
    "joint_position",
    "tiramisu_placement_metrics",
]
