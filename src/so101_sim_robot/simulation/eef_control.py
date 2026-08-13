"""Deterministic base-frame EEF-pose to bounded SO101 joint control."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EefControlResult:
    command: np.ndarray
    converged: bool
    held: bool
    clipped: bool
    solve_ms: float
    position_residual_m: float
    rotation_residual_rad: float


def _rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    return 0.5 * sum(
        np.cross(current[:, index], target[:, index]) for index in range(3)
    )


def _rotation_distance(current: np.ndarray, target: np.ndarray) -> float:
    cosine = np.clip((np.trace(current.T @ target) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


class EefActionController:
    """Solve absolute TCP targets while preserving a continuous joint-space branch."""

    MAX_ITERATIONS = 220
    DAMPING = 0.08
    ROTATION_WEIGHT = 0.05
    POSITION_TOLERANCE_M = 0.0015
    ROTATION_TOLERANCE_RAD = 0.05

    def __init__(self, model: Any, data: Any, arm: Any) -> None:
        import mujoco

        from tasks.common.eef_pose import EefPoseHelper

        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.arm = arm
        self.pose_helper = EefPoseHelper(model, arm)
        self.solve_data = mujoco.MjData(model)
        self.previous_command = np.clip(
            np.asarray(data.qpos[arm.qadr], dtype=np.float64),
            arm.lo,
            arm.hi,
        )

    def _residuals(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        current_position = self.solve_data.site_xpos[self.arm.tcp].copy()
        current_rotation = self.solve_data.site_xmat[self.arm.tcp].reshape(3, 3).copy()
        position_error = target_position - current_position
        rotation_error = _rotation_error(current_rotation, target_rotation)
        return (
            position_error,
            rotation_error,
            float(np.linalg.norm(position_error)),
            _rotation_distance(current_rotation, target_rotation),
        )

    def commit(self, command: np.ndarray) -> None:
        """Use the joint command actually sent after EMA as the next IK seed."""
        value = np.asarray(command, dtype=np.float64).reshape(6)
        if not np.isfinite(value).all():
            raise ValueError("EEF IK seed must contain only finite values")
        self.previous_command = np.clip(value, self.arm.lo, self.arm.hi)

    def solve(self, target: np.ndarray) -> EefControlResult:
        from tasks.common.eef_pose import euler_to_mat

        started = time.perf_counter()
        value = np.asarray(target, dtype=np.float64).reshape(-1)
        if value.shape != (7,) or not np.isfinite(value).all():
            command = self.previous_command.copy()
            return EefControlResult(
                command=command,
                converged=False,
                held=True,
                clipped=False,
                solve_ms=(time.perf_counter() - started) * 1000.0,
                position_residual_m=float("nan"),
                rotation_residual_rad=float("nan"),
            )

        target_position = self.pose_helper.base_position_to_world(self.data, value[:3])
        target_rotation = self.pose_helper.base_rotation_to_world(
            self.data,
            euler_to_mat(value[3:6]),
        )
        gripper = float(np.clip(value[6], self.arm.lo[5], self.arm.hi[5]))
        clipped = not np.isclose(gripper, value[6], atol=1e-8, rtol=0.0)
        q = self.previous_command[:5].copy()
        best_q = q.copy()
        best_score = float("inf")
        best_position = float("inf")
        best_rotation = float("inf")
        converged = False
        jacobian_position = np.zeros((3, self.model.nv), dtype=np.float64)
        jacobian_rotation = np.zeros((3, self.model.nv), dtype=np.float64)

        try:
            self.solve_data.qpos[:] = self.data.qpos
            self.solve_data.qvel[:] = self.data.qvel
            for _ in range(self.MAX_ITERATIONS):
                self.solve_data.qpos[self.arm.qadr[:5]] = q
                self.mujoco.mj_forward(self.model, self.solve_data)
                position_error, rotation_error, position_residual, rotation_residual = (
                    self._residuals(target_position, target_rotation)
                )
                score = position_residual + self.ROTATION_WEIGHT * rotation_residual
                if score < best_score:
                    best_score = score
                    best_q = q.copy()
                    best_position = position_residual
                    best_rotation = rotation_residual
                if (
                    position_residual <= self.POSITION_TOLERANCE_M
                    and rotation_residual <= self.ROTATION_TOLERANCE_RAD
                ):
                    converged = True
                    break
                self.mujoco.mj_jacSite(
                    self.model,
                    self.solve_data,
                    jacobian_position,
                    jacobian_rotation,
                    self.arm.tcp,
                )
                jacobian = np.vstack(
                    (
                        jacobian_position[:, self.arm.dadr[:5]],
                        self.ROTATION_WEIGHT
                        * jacobian_rotation[:, self.arm.dadr[:5]],
                    )
                )
                error = np.concatenate(
                    (position_error, self.ROTATION_WEIGHT * rotation_error)
                )
                system = jacobian @ jacobian.T + self.DAMPING**2 * np.eye(6)
                delta = jacobian.T @ np.linalg.solve(system, error)
                if not np.isfinite(delta).all():
                    raise FloatingPointError("EEF IK produced a non-finite joint update")
                candidate = q + delta
                bounded = np.clip(candidate, self.arm.lo[:5], self.arm.hi[:5])
                clipped = clipped or bool(np.any(np.abs(candidate - bounded) > 1e-8))
                q = bounded
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            command = self.previous_command.copy()
            return EefControlResult(
                command=command,
                converged=False,
                held=True,
                clipped=clipped,
                solve_ms=(time.perf_counter() - started) * 1000.0,
                position_residual_m=best_position,
                rotation_residual_rad=best_rotation,
            )

        command = np.concatenate((best_q, [gripper]))
        if not np.isfinite(command).all():
            command = self.previous_command.copy()
            held = True
            converged = False
        else:
            self.previous_command = command.copy()
            held = False
        return EefControlResult(
            command=command,
            converged=converged,
            held=held,
            clipped=clipped,
            solve_ms=(time.perf_counter() - started) * 1000.0,
            position_residual_m=best_position,
            rotation_residual_rad=best_rotation,
        )


__all__ = ["EefActionController", "EefControlResult"]
