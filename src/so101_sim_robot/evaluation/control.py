"""Common control-profile construction and protocol semantics."""

from __future__ import annotations

from typing import Any, Mapping

from so101_sim_robot.protocol.contracts import (
    ACTION_DIM,
    ACTION_REPRESENTATION,
    ACTION_UNITS,
    CONTROL_HZ,
)
from so101_sim_robot.tasks.api import TaskPlugin

CONTROL_SEMANTICS = {
    "action_representation": ACTION_REPRESENTATION,
    "action_kind": "absolute",
    "action_dim": ACTION_DIM,
    "action_units": ACTION_UNITS,
    "control_hz": CONTROL_HZ,
    "action_ema_joint_indices": [0, 1, 2, 3, 4],
    "action_ema_applies_to_gripper": False,
}


def build_control_profile(
    defaults: Mapping[str, int | float],
    overrides: Mapping[str, Any],
    task: TaskPlugin,
) -> dict[str, Any]:
    control = dict(defaults)
    for key, value in overrides.items():
        if value is not None:
            control[key] = value
    task.validate_control(control)
    return control


def control_id(control: Mapping[str, Any]) -> str:
    alpha = format(float(control["action_ema_alpha"]), ".8g")
    alpha = alpha.replace("-", "m").replace(".", "p")
    return f"h{int(control['execute_horizon'])}_ema{alpha}"


__all__ = ["CONTROL_SEMANTICS", "build_control_profile", "control_id"]
