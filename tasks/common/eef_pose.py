"""Shared SO101 TCP pose helpers for dataset writing and closed-loop eval."""

from __future__ import annotations

import mujoco
import numpy as np

from tasks.common.arm import Arm


def mat_to_euler(mat: np.ndarray) -> np.ndarray:
    """Convert a row-major 3x3 rotation matrix to RPY (extrinsic xyz) radians.

    Convention: ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``, each angle in [-pi, pi].
    Accepts MuJoCo ``site_xmat`` (flat, 9 elements) or an already shaped matrix.
    """
    rotation = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    pitch = -np.arcsin(np.clip(rotation[2, 0], -1.0, 1.0))
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.array([roll, pitch, yaw], dtype=np.float64)


def euler_to_mat(rpy: np.ndarray) -> np.ndarray:
    """Convert RPY (extrinsic xyz) radians to a row-major 3x3 rotation matrix."""
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def unwrap_rpy(rpy: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Select the equivalent RPY branch nearest to a previous sample.

    This preserves the recorder's Euler convention while preventing an ``atan2``
    branch crossing from appearing as an approximately 2*pi motion.
    """
    values = np.asarray(rpy, dtype=np.float64)
    previous = np.asarray(reference, dtype=np.float64)
    if values.shape != (3,) or previous.shape != (3,):
        raise ValueError("rpy and reference must both have shape (3,)")
    return previous + (values - previous + np.pi) % (2.0 * np.pi) - np.pi


class EefPoseHelper:
    """Compute base-frame TCP poses with the exact recorder convention."""

    def __init__(self, model: mujoco.MjModel, arm: Arm) -> None:
        self.model = model
        self.arm = arm
        self.fk_data = mujoco.MjData(model)
        self.robot_base = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            "base",
        )

    def pose_from_data(self, data: mujoco.MjData, gripper: float) -> np.ndarray:
        """Return TCP `[x,y,z,roll,pitch,yaw,gripper]` in robot-base frame."""
        base_rotation = data.xmat[self.robot_base].reshape(3, 3)
        tcp_position = base_rotation.T @ (
            data.site_xpos[self.arm.tcp] - data.xpos[self.robot_base]
        )
        tcp_rotation = base_rotation.T @ data.site_xmat[self.arm.tcp].reshape(3, 3)
        return np.concatenate(
            (
                tcp_position,
                mat_to_euler(tcp_rotation),
                [gripper],
            )
        ).astype(np.float32)

    def pose_from_joints(self, data: mujoco.MjData, joints: np.ndarray) -> np.ndarray:
        """Run FK for one saved joint vector and return its base-frame EEF pose."""
        self.fk_data.qpos[:] = data.qpos
        self.fk_data.qpos[self.arm.qadr] = np.asarray(joints, dtype=np.float64)
        mujoco.mj_kinematics(self.model, self.fk_data)
        return self.pose_from_data(self.fk_data, float(joints[5]))

    def base_position_to_world(self, data: mujoco.MjData, xyz_base: np.ndarray) -> np.ndarray:
        """Convert a robot-base position to world coordinates."""
        base_rotation = data.xmat[self.robot_base].reshape(3, 3)
        return data.xpos[self.robot_base] + base_rotation @ np.asarray(xyz_base, dtype=np.float64)

    def base_rotation_to_world(self, data: mujoco.MjData, rotation_base: np.ndarray) -> np.ndarray:
        """Convert a robot-base rotation matrix to world coordinates."""
        base_rotation = data.xmat[self.robot_base].reshape(3, 3)
        return base_rotation @ np.asarray(rotation_base, dtype=np.float64).reshape(3, 3)


__all__ = ["EefPoseHelper", "euler_to_mat", "mat_to_euler", "unwrap_rpy"]
