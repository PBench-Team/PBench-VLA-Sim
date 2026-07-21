from __future__ import annotations

import mujoco
import numpy as np

from tasks.common.scene_base import ROBOT_BASE_Y_M
from tasks.desk_place_all_v2.scene import (
    ARM_JOINTS,
    INITIAL_QPOS_RAD,
    ROBOT_FORWARD_OFFSET_M,
    make_env,
)


def _arm_qpos(env) -> np.ndarray:
    values = []
    for name in ARM_JOINTS:
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        values.append(env.data.qpos[env.model.jnt_qposadr[joint]])
    return np.asarray(values)


def test_reset_uses_fixed_initial_pose_without_perturbation() -> None:
    env = make_env()
    try:
        assert np.array_equal(_arm_qpos(env), INITIAL_QPOS_RAD)
        env.data.qpos[:] += 0.01
        env.reset()
        assert np.array_equal(_arm_qpos(env), INITIAL_QPOS_RAD)
    finally:
        env.close()


def test_initial_pose_is_inside_joint_limits() -> None:
    env = make_env()
    try:
        for name, value in zip(ARM_JOINTS, INITIAL_QPOS_RAD, strict=True):
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            low, high = env.model.jnt_range[joint]
            assert low <= value <= high
    finally:
        env.close()


def test_robot_base_is_shifted_forward_three_centimeters() -> None:
    env = make_env()
    try:
        base = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        assert env.model.body_pos[base, 1] == (
            ROBOT_BASE_Y_M + ROBOT_FORWARD_OFFSET_M
        )
    finally:
        env.close()
