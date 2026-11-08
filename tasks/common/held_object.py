"""Rigid held-object pose for kinematic collision checks while carrying."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import numpy as np

from tasks.common.arm import Arm

# 夹持物与环境（桌面、其他物块）的接触在穿深超过这个值时才算碰撞：刚离桌的斜抬起点上
# 物块仍贴着桌面（静置时本来就有亚毫米穿深）。
HELD_PENETRATION_TOLERANCE_M = 0.0005


@dataclass(frozen=True)
class HeldBlock:
    """A grasped block carried rigidly by the gripper in kinematic checks."""

    block_id: str
    position_in_gripper: tuple[float, float, float]
    quaternion_in_gripper: tuple[float, float, float, float]

    @classmethod
    def at_pose(
        cls,
        arm: Arm,
        block_id: str,
        qpos: np.ndarray,
        center_m: np.ndarray,
        quaternion_wxyz: np.ndarray,
    ) -> HeldBlock:
        """Fix the block-in-gripper transform from one rigid arm pose and block pose."""
        saved = (arm.d.qpos.copy(), arm.d.qvel.copy())
        try:
            arm.set_rigid_qpos(qpos)
            mujoco.mj_kinematics(arm.m, arm.d)
            gripper = mujoco.mj_name2id(arm.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
            rotation = arm.d.xmat[gripper].reshape(3, 3)
            position = rotation.T @ (np.asarray(center_m, float) - arm.d.xpos[gripper])
            inverse = np.zeros(4)
            mujoco.mju_negQuat(inverse, arm.d.xquat[gripper])
            quaternion = np.zeros(4)
            mujoco.mju_mulQuat(quaternion, inverse, np.asarray(quaternion_wxyz, float))
        finally:
            arm.d.qpos[:], arm.d.qvel[:] = saved
            mujoco.mj_forward(arm.m, arm.d)
        return cls(
            block_id,
            tuple(float(v) for v in position),
            tuple(float(v) for v in quaternion),
        )

    def place(self, model: mujoco.MjModel, data: mujoco.MjData) -> int:
        """Move the block's free joint onto the gripper of the current arm qpos."""
        mujoco.mj_kinematics(model, data)
        gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.block_id)
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.block_id}_free"
        )
        address = int(model.jnt_qposadr[joint])
        rotation = data.xmat[gripper].reshape(3, 3)
        data.qpos[address : address + 3] = data.xpos[gripper] + rotation @ np.asarray(
            self.position_in_gripper
        )
        quaternion = np.zeros(4)
        mujoco.mju_mulQuat(
            quaternion, data.xquat[gripper], np.asarray(self.quaternion_in_gripper)
        )
        data.qpos[address + 3 : address + 7] = quaternion
        return body

    @contextmanager
    def released_at(self, arm: Arm, qpos: np.ndarray) -> Iterator[None]:
        """Leave the block where the gripper at rigid ``qpos`` lets it go (kinematic
        checks of the moves after the release); the state is restored on exit."""
        saved = (arm.d.qpos.copy(), arm.d.qvel.copy())
        try:
            arm.set_rigid_qpos(np.asarray(qpos, float)[:5])
            self.place(arm.m, arm.d)
            yield
        finally:
            arm.d.qpos[:], arm.d.qvel[:] = saved
            mujoco.mj_forward(arm.m, arm.d)
