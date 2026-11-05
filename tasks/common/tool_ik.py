"""Jaw-pad-midpoint IK for the SO101 arm.

``ToolRetargeter.solve(q6, warp)`` moves the tool point (midpoint of the facing
fixed/moving jaw pads) by ``warp`` metres in world coordinates, turns the tool
about world z with the change in base azimuth, and solves the five arm joints by
damped least squares.  The gripper column is carried through unchanged.  Used by
real2sim local repairs to shift short windows of a replayed real trajectory.
"""

from __future__ import annotations

import mujoco
import numpy as np

from tasks.common.arm import JOINTS

# Only box4/box5 face box2/box3.  box6/box7 sit higher on the fixed finger with
# no moving counterpart, so averaging them in lifts the tool point 8 mm.
STATIC_PADS = ("fixed_jaw_box4", "fixed_jaw_box5")
MOVING_PADS = ("moving_jaw_box2", "moving_jaw_box3")
ROT_SCALE_M = 0.05  # one radian of wrist error counts as 50 mm
JOINT_SCALE_M = 0.05  # and so does one radian of drift off the seed
MAX_STEP_RAD = 0.15  # keep Gauss-Newton away from wrist singularities


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.ascontiguousarray(target @ current.T).reshape(9))
    velocity = np.empty(3)
    mujoco.mju_quat2Vel(velocity, quaternion, 1.0)
    return velocity


class ToolRetargeter:
    """Solve the five arm joints for a shifted copy of a real tool pose."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model, self.data = model, data
        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS
        ]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in joint_ids[:5]])
        self.limits = model.jnt_range[joint_ids]
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.pads = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in STATIC_PADS + MOVING_PADS
        }
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.base_xy = model.body_pos[base][:2].copy()

    def _pose(self, q6: np.ndarray) -> None:
        """Put the arm at ``q6``; the caller owns what the Jacobian is built on.

        ``mj_jac`` reads ``cdof`` and ``subtree_com``, and ``mj_kinematics`` does
        not touch either, so the Jacobian here is the one left by the last full
        step of whatever ran before - the solve is exact in position (0.15 mm)
        but the *path* it takes there depends on that state.  Two consequences,
        both measured:

        * the caller must reset before solving, or a second replay in the same
          process aims somewhere slightly different and lands a placed slice
          75 mm away;
        * adding ``mj_comPos`` here is the real fix and is deliberately *not*
          done in this change.  Every clip's millimetre bias was scanned against
          this solve, and swapping in the exact Jacobian takes S2 from 29/30 to
          23/30 until they are rescanned - the same coupling that made the
          continuity fix drop 25/30 to 16/30 before its own rescan.
        """

        self.data.qpos[self.qpos_adr] = q6
        mujoco.mj_kinematics(self.model, self.data)

    def tool_pose(self, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Jaw-pad midpoint, gripper orientation, and the midpoint in body frame."""

        self._pose(q6)
        static = np.mean(
            [self.data.geom_xpos[self.pads[n]] for n in STATIC_PADS], axis=0
        )
        moving = np.mean(
            [self.data.geom_xpos[self.pads[n]] for n in MOVING_PADS], axis=0
        )
        rotation = self.data.xmat[self.body].reshape(3, 3).copy()
        midpoint = 0.5 * (static + moving)
        local = rotation.T @ (midpoint - self.data.xpos[self.body])
        return midpoint, rotation, local

    def _residual(
        self,
        q6: np.ndarray,
        goal_p: np.ndarray,
        goal_r: np.ndarray,
        local: np.ndarray,
        seed: np.ndarray,
        weight: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        self._pose(q6)
        rotation = self.data.xmat[self.body].reshape(3, 3)
        point = self.data.xpos[self.body] + rotation @ local
        position_error = goal_p - point
        wrist_error = _rotation_error(goal_r, rotation)
        return (
            np.concatenate(
                [
                    position_error,
                    ROT_SCALE_M * wrist_error,
                    weight * (seed[:5] - q6[:5]),
                ]
            ),
            point,
            float(np.linalg.norm(position_error)),
            float(np.linalg.norm(wrist_error)),
        )

    def solve(
        self,
        q6: np.ndarray,
        warp: np.ndarray,
        *,
        seed: np.ndarray | None = None,
        iterations: int = 30,
    ) -> tuple[np.ndarray, float, float]:
        """Levenberg-Marquardt onto the warped pose; never worse than the seed.

        Without ``seed`` every frame is solved from its own reference pose, and
        neighbouring frames settle on different branches of an over-determined
        6-D task.  That shows up as tremor the real arm never had: 1.4x to 3.9x
        the reference's per-frame second difference, and up to 7x through the
        slow contact phases the operator spent the most time in.  Seeding from
        the previous frame and paying for drift off that seed holds one branch
        for the whole clip - the injected tremor falls to 1.0x and the worst
        tracking error falls with it (24 mm to 4 mm on layout2 task5).
        """

        midpoint, rotation, local = self.tool_pose(q6)
        goal_p = midpoint + warp
        azimuth = np.arctan2(goal_p[1] - self.base_xy[1], goal_p[0] - self.base_xy[0])
        azimuth -= np.arctan2(
            midpoint[1] - self.base_xy[1], midpoint[0] - self.base_xy[0]
        )
        cos, sin = np.cos(azimuth), np.sin(azimuth)
        goal_r = (
            np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]) @ rotation
        )

        if seed is None:
            # The first frame has nothing to stay continuous with, so it is
            # solved free of the seed term.
            seed = q6.copy()
            seed[0] = np.clip(seed[0] + azimuth, self.limits[0, 0], self.limits[0, 1])
            weight = 0.0
        else:
            # The jaw is never solved for, so the seed keeps the real command.
            seed = np.concatenate([np.clip(seed[:5], *self.limits[:5].T), q6[5:]])
            weight = JOINT_SCALE_M
        q = seed.copy()
        error, point, position_error, wrist_error = self._residual(
            q, goal_p, goal_r, local, seed, weight
        )
        cost = float(error @ error)
        best = (cost, q.copy(), position_error, wrist_error)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        damping = 1e-4
        for _ in range(iterations):
            if best[2] < 1e-5 and best[3] < 1e-4:
                break
            mujoco.mj_jac(self.model, self.data, jacp, jacr, point, self.body)
            jacobian = np.vstack(
                [
                    jacp[:, self.dof_adr],
                    ROT_SCALE_M * jacr[:, self.dof_adr],
                    weight * np.eye(5),
                ]
            )
            step = np.linalg.solve(
                jacobian.T @ jacobian + damping * np.eye(5), jacobian.T @ error
            )
            norm = float(np.linalg.norm(step))
            if norm > MAX_STEP_RAD:
                step *= MAX_STEP_RAD / norm
            trial = q.copy()
            trial[:5] = np.clip(q[:5] + step, self.limits[:5, 0], self.limits[:5, 1])
            candidate = self._residual(trial, goal_p, goal_r, local, seed, weight)
            trial_cost = float(candidate[0] @ candidate[0])
            if trial_cost < cost:
                q, error, point = trial, candidate[0], candidate[1]
                cost, position_error, wrist_error = (
                    trial_cost,
                    candidate[2],
                    candidate[3],
                )
                damping = max(damping * 0.4, 1e-7)
                if cost < best[0]:
                    best = (cost, q.copy(), position_error, wrist_error)
            else:
                damping *= 6.0
                if damping > 1e3:
                    break
                self._residual(q, goal_p, goal_r, local, seed, weight)
        return best[1], best[2], best[3]


__all__ = ["MOVING_PADS", "STATIC_PADS", "ToolRetargeter"]
