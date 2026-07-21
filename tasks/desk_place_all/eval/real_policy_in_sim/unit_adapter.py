"""真机 v2.1 关节单位与 MuJoCo 关节单位之间的线性适配。"""

from __future__ import annotations

import numpy as np


JOINT_DIM = 6
BODY_DIM = 5


def _vector(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (JOINT_DIM,):
        raise ValueError(f"{name} shape must be ({JOINT_DIM},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def sim_state_to_real_units(
    qpos_rad: np.ndarray,
    ctrl_low_rad: np.ndarray,
    ctrl_high_rad: np.ndarray,
) -> np.ndarray:
    """把 MuJoCo `[rad×5, gripper_rad]` 转成真机 `[deg×5, 0–100]`。"""
    qpos = _vector(qpos_rad, "qpos_rad")
    low = _vector(ctrl_low_rad, "ctrl_low_rad")
    high = _vector(ctrl_high_rad, "ctrl_high_rad")
    gripper_span = high[5] - low[5]
    if gripper_span <= 0:
        raise ValueError("gripper control range must be positive")

    state = qpos.copy()
    state[:BODY_DIM] = np.rad2deg(state[:BODY_DIM])
    state[5] = 100.0 * (state[5] - low[5]) / gripper_span
    state[5] = np.clip(state[5], 0.0, 100.0)
    return state.astype(np.float32)


def real_action_to_sim_units(
    action_real: np.ndarray,
    ctrl_low_rad: np.ndarray,
    ctrl_high_rad: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """把真机绝对关节动作转成 MuJoCo 控制量，并返回是否发生裁剪。"""
    action = _vector(action_real, "action_real")
    low = _vector(ctrl_low_rad, "ctrl_low_rad")
    high = _vector(ctrl_high_rad, "ctrl_high_rad")
    gripper_span = high[5] - low[5]
    if gripper_span <= 0:
        raise ValueError("gripper control range must be positive")

    command = action.copy()
    command[:BODY_DIM] = np.deg2rad(command[:BODY_DIM])
    command[5] = low[5] + action[5] / 100.0 * gripper_span
    clipped = np.clip(command, low, high)
    was_clipped = bool(np.any(np.abs(clipped - command) > 1e-8))
    return clipped.astype(np.float64), was_clipped
