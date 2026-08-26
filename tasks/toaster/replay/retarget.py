"""Retarget a real toaster_v21 clip onto a numbered simulator layout.

The real motion is kept intact.  Only the object offset between the real scene
and the simulated one is removed, by warping the tool frame::

    p' = p + d(t)                       d(t) is the object offset, held flat
    R' = Rz(dtheta) @ R                 across every grasp, release and press
    dtheta = azimuth(p') - azimuth(p)

Rotating the reference orientation by the azimuth change is what makes the 6-D
target reachable by a 5-DoF arm: the shoulder-pan column of the Jacobian
supplies exactly that rotation, and the remaining shift is radial, which the
three pitch joints cover with no net wrist rotation.  A position-only correction
has no such guarantee and destroys the approach orientation - measured at 8/75
transfers against 37/75 for plain replay.
"""

from __future__ import annotations

import mujoco
import numpy as np

from tasks.assets.toaster.model import ToasterScene
from tasks.common.arm import JOINTS, SUBSTEPS
from tasks.toaster.replay.clips import RealClip

ARM_JOINTS = JOINTS[:5]
# Only box4/box5 face box2/box3.  box6/box7 sit higher on the fixed finger with
# no moving counterpart, so averaging them in lifts the tool point 8 mm and puts
# every measured grasp above the bread's top edge.
STATIC_PADS = ("fixed_jaw_box4", "fixed_jaw_box5")
MOVING_PADS = ("moving_jaw_box2", "moving_jaw_box3")
CONTROL_HZ = 1000.0 / SUBSTEPS
ROT_SCALE_M = 0.05          # one radian of wrist error counts as 50 mm
MAX_STEP_RAD = 0.15         # keep Gauss-Newton away from wrist singularities
PLATEAU_LEAD_FRAMES = 25    # hold the offset flat from ~0.8 s before an anchor
PLATEAU_TRAIL_FRAMES = 12
# Every simulated seat - slot and container alike - holds a slice at +20 deg.
# The real container agrees to within 1.4 deg, but the real toaster slot leans
# its slices at about +49 deg: the 20 deg slot seat was picked to make the
# simulated grasp easy, never measured.  The clips record that angle per anchor
# but the warp deliberately does not correct it: turning the tool about the
# bread's long axis asks a 5-DoF arm for a tool yaw it cannot produce, and
# measured 0.4-1.0 rad of unreachable wrist residual against 0.05 rad without.
# The residual seat difference is absorbed by the slot placement gate instead.
# Evidence: artifacts/tasks/toaster/202608261620_real_retarget/release_tilt.py.
REAL_SLOT_SEAT_TILT_DEG = 49.0


def object_centers_m(scene: ToasterScene) -> dict[str, np.ndarray]:
    """Where the simulated scene puts the two objects the clips are anchored to."""

    return {
        "toaster": np.array([*scene.toaster_center_xy_m, 0.0]),
        "container": np.array([*scene.bread_box_center_m[:2], 0.0]),
    }


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def warp_schedule(clip: RealClip, scene: ToasterScene) -> np.ndarray:
    """Per-frame tool shift, flat across every anchor and zero at both ends.

    Fading to zero at both ends keeps the arm leaving and returning to its real
    rest posture, so the retarget only ever bends the middle of the motion.
    """

    centers = object_centers_m(scene)
    knots: list[tuple[int, np.ndarray]] = [(0, np.zeros(3))]
    for anchor in clip.anchors:
        warp = (
            centers[anchor.owner]
            - np.array([*anchor.object_xy_m, 0.0])
            + clip.bias_m[anchor.owner]
        )
        knots.append((anchor.frame - PLATEAU_LEAD_FRAMES, warp))
        knots.append((anchor.frame + PLATEAU_TRAIL_FRAMES, warp))
    knots.append((clip.frame_count - 1, np.zeros(3)))

    times: list[int] = []
    for index, (time, _) in enumerate(knots):
        times.append(time if index == 0 else max(time, times[-1] + 1))

    out = np.zeros((clip.frame_count, 3))
    for index in range(len(knots) - 1):
        start, end = times[index], times[index + 1]
        low, high = max(start, 0), min(end, clip.frame_count - 1)
        if high < low:
            continue
        blend = _smoothstep((np.arange(low, high + 1) - start) / max(end - start, 1))
        out[low : high + 1] = (
            knots[index][1] + blend[:, None] * (knots[index + 1][1] - knots[index][1])
        )
    out[: max(times[0], 0)] = knots[0][1]
    if times[-1] < clip.frame_count - 1:
        out[times[-1] :] = knots[-1][1]
    return out


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(
        quaternion, np.ascontiguousarray(target @ current.T).reshape(9)
    )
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

    def tool_pose(self, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Jaw-pad midpoint, gripper orientation, and the midpoint in body frame."""

        self.data.qpos[self.qpos_adr] = q6
        mujoco.mj_kinematics(self.model, self.data)
        static = np.mean([self.data.geom_xpos[self.pads[n]] for n in STATIC_PADS], axis=0)
        moving = np.mean([self.data.geom_xpos[self.pads[n]] for n in MOVING_PADS], axis=0)
        rotation = self.data.xmat[self.body].reshape(3, 3).copy()
        midpoint = 0.5 * (static + moving)
        local = rotation.T @ (midpoint - self.data.xpos[self.body])
        return midpoint, rotation, local

    def _residual(
        self, q6: np.ndarray, goal_p: np.ndarray, goal_r: np.ndarray, local: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        self.data.qpos[self.qpos_adr] = q6
        mujoco.mj_kinematics(self.model, self.data)
        rotation = self.data.xmat[self.body].reshape(3, 3)
        point = self.data.xpos[self.body] + rotation @ local
        position_error = goal_p - point
        wrist_error = _rotation_error(goal_r, rotation)
        return (
            np.concatenate([position_error, ROT_SCALE_M * wrist_error]),
            point,
            float(np.linalg.norm(position_error)),
            float(np.linalg.norm(wrist_error)),
        )

    def solve(
        self, q6: np.ndarray, warp: np.ndarray, iterations: int = 30
    ) -> tuple[np.ndarray, float, float]:
        """Levenberg-Marquardt onto the warped pose; never worse than the seed."""

        midpoint, rotation, local = self.tool_pose(q6)
        goal_p = midpoint + warp
        azimuth = np.arctan2(goal_p[1] - self.base_xy[1], goal_p[0] - self.base_xy[0])
        azimuth -= np.arctan2(
            midpoint[1] - self.base_xy[1], midpoint[0] - self.base_xy[0]
        )
        cos, sin = np.cos(azimuth), np.sin(azimuth)
        goal_r = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]) @ rotation

        q = q6.copy()
        q[0] = np.clip(q[0] + azimuth, self.limits[0, 0], self.limits[0, 1])
        error, point, position_error, wrist_error = self._residual(q, goal_p, goal_r, local)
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
                [jacp[:, self.dof_adr], ROT_SCALE_M * jacr[:, self.dof_adr]]
            )
            step = np.linalg.solve(
                jacobian.T @ jacobian + damping * np.eye(5), jacobian.T @ error
            )
            norm = float(np.linalg.norm(step))
            if norm > MAX_STEP_RAD:
                step *= MAX_STEP_RAD / norm
            trial = q.copy()
            trial[:5] = np.clip(q[:5] + step, self.limits[:5, 0], self.limits[:5, 1])
            candidate = self._residual(trial, goal_p, goal_r, local)
            trial_cost = float(candidate[0] @ candidate[0])
            if trial_cost < cost:
                q, error, point = trial, candidate[0], candidate[1]
                cost, position_error, wrist_error = trial_cost, candidate[2], candidate[3]
                damping = max(damping * 0.4, 1e-7)
                if cost < best[0]:
                    best = (cost, q.copy(), position_error, wrist_error)
            else:
                damping *= 6.0
                if damping > 1e3:
                    break
                self._residual(q, goal_p, goal_r, local)
        return best[1], best[2], best[3]


def resample(traj: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    times_in = np.arange(traj.shape[0]) / fps_in
    times_out = np.arange(0.0, times_in[-1] + 1e-9, 1.0 / fps_out)
    return np.stack(
        [np.interp(times_out, times_in, traj[:, j]) for j in range(traj.shape[1])],
        axis=1,
    )


def retarget_clip(
    clip: RealClip, scene: ToasterScene, model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[np.ndarray, dict[str, float]]:
    """Return control-rate joint targets plus the worst residual of the solve."""

    solver = ToolRetargeter(model, data)
    # The real servos fold further than the MuJoCo model allows (shoulder_lift
    # reaches -1.87 rad against a -1.75 rad limit).  Clamp the reference pose so
    # the retarget aims at something the simulated arm can actually hold.
    reference = np.clip(clip.joints_rad, solver.limits[:, 0], solver.limits[:, 1])
    warps = warp_schedule(clip, scene)
    solved = np.empty_like(reference)
    worst_position = worst_wrist = 0.0
    for index, (q6, warp) in enumerate(zip(reference, warps)):
        solved[index], position_error, wrist_error = solver.solve(q6, warp)
        worst_position = max(worst_position, position_error)
        worst_wrist = max(worst_wrist, wrist_error)
    # A rigid 11 mm bread held by a position-controlled jaw commanded to exactly
    # its own thickness carries almost no normal force and pivots out of the
    # pads.  Closing further past the real command restores the squeeze the real
    # compliant bread produced; the open end of the stroke barely moves.
    solved[:, 5] = np.clip(
        solved[:, 5] - clip.grip_bias_rad, solver.limits[5, 0], solver.limits[5, 1]
    )
    targets = resample(solved, clip.fps, CONTROL_HZ)
    diagnostics = {
        "worst_position_error_mm": worst_position * 1000.0,
        "worst_wrist_error_mrad": worst_wrist * 1000.0,
        "max_shift_mm": float(np.abs(warps).max() * 1000.0),
    }
    return targets, diagnostics


__all__ = [
    "ARM_JOINTS",
    "CONTROL_HZ",
    "ToolRetargeter",
    "object_centers_m",
    "REAL_SLOT_SEAT_TILT_DEG",
    "resample",
    "retarget_clip",
    "warp_schedule",
]
