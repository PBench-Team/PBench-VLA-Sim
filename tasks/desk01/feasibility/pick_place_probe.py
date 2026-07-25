"""desk01 的 S2 物理抓放探针。

阶段名与几何偏移都是 desk 抓放语义（``l_block`` 的竖边中心偏移、按形状取的夹持半宽、
``lower_into_box`` 等），因此归属任务而非 ``tasks/common/``。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import imageio
import mujoco
import numpy as np

from tasks.common.arm import Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, TaskCameraRenderer

if TYPE_CHECKING:
    from pathlib import Path

INITIAL_POSE = ROBOT_INITIAL_QPOS_RAD.copy()
PARK = np.array([0.0, -1.5707963, 1.5707963, 0.66, -1.58, -1.1])
VIEWS = (
    {"lookat": (0.0, 0.23, 0.08), "distance": 0.72, "azimuth": 125, "elevation": -24},
    {"lookat": (0.0, 0.23, 0.08), "distance": 0.72, "azimuth": 55, "elevation": -24},
    {"lookat": (0.0, 0.24, 0.04), "distance": 0.72, "azimuth": 90, "elevation": -78},
    {"lookat": (0.0, 0.28, 0.07), "distance": 0.45, "azimuth": 90, "elevation": -22},
)


@dataclass(frozen=True)
class DirectPickPlaceMotion:
    """Minimal direct path with only small safe-envelope variations."""

    carry_height_m: float = 0.115
    release_height_m: float = 0.030
    retreat_height_m: float = 0.145
    release_gripper_pct: float = 45.0
    duration_scale: float = 1.0

    def frames(self, base: int) -> int:
        """Scale a validated stage duration while keeping at least one tick."""
        return max(1, round(base * self.duration_scale))


class SynchronizedRecorders:
    """Stream diagnostic and dataset-camera videos from identical states."""

    def __init__(self, model: mujoco.MjModel, prefix: Path, every: int = 2):
        self.renderer = mujoco.Renderer(model, height=360, width=480)
        self.cameras = []
        for view in VIEWS:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = view["lookat"]
            camera.distance = view["distance"]
            camera.azimuth = view["azimuth"]
            camera.elevation = view["elevation"]
            self.cameras.append(camera)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.dataset_renderer = TaskCameraRenderer(model)
        self.every = every
        self.index = 0
        self.frame_count = 0
        self.multiview_path = prefix.with_suffix(".mp4")
        self.dataset_path = prefix.with_name(
            f"{prefix.name}_dataset_views"
        ).with_suffix(".mp4")
        self.multiview_writer = imageio.get_writer(
            self.multiview_path, fps=25, codec="libx264", quality=7
        )
        self.dataset_writer = imageio.get_writer(
            self.dataset_path, fps=25, codec="libx264", quality=7
        )

    def _multiview_frame(self, data: mujoco.MjData) -> np.ndarray:
        images = []
        for camera in self.cameras:
            self.renderer.update_scene(data, camera=camera, scene_option=self.option)
            images.append(self.renderer.render())
        return np.vstack([np.hstack(images[:2]), np.hstack(images[2:])])

    def capture(self, data: mujoco.MjData) -> None:
        if self.index % self.every == 0:
            self.multiview_writer.append_data(self._multiview_frame(data))
            dataset = self.dataset_renderer.render(data)
            self.dataset_writer.append_data(
                np.hstack([
                    dataset["wrist_camera"],
                    dataset["overhead_left_camera"],
                    dataset["overhead_right_camera"],
                ])
            )
            self.frame_count += 1
        self.index += 1

    def close(self) -> dict[str, str]:
        self.multiview_writer.close()
        self.dataset_writer.close()
        self.renderer.close()
        self.dataset_renderer.close()
        print(f"saved {self.multiview_path} ({self.frame_count} frames)")
        print(f"saved {self.dataset_path} ({self.frame_count} frames)")
        return {
            "multiview": str(self.multiview_path),
            "dataset_views": str(self.dataset_path),
        }


class DeskPickPlaceProbe:
    """Physical top-grasp and box-placement probe for one compiled task scene."""

    def __init__(self, env, output_prefix: Path | None = None, recorder=None):
        self.env = env
        self.model, self.data = env.model, env.data
        if recorder is None:
            if output_prefix is None:
                raise ValueError("output_prefix is required without a custom recorder")
            recorder = SynchronizedRecorders(self.model, output_prefix)
        self.recorder = recorder
        self.arm = Arm(self.model, self.data, self.recorder)
        self.grasp_refs = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("fixed_jaw_box4", "moving_jaw_box2")
        )
        self.results: list[dict] = []

    def initialize(self) -> None:
        self.arm.init_rest(settle=25, pose=INITIAL_POSE)

    def _set_stage(
        self,
        stage: str,
        target: np.ndarray | None = None,
        body_name: str | None = None,
    ) -> None:
        setter = getattr(self.recorder, "set_stage", None)
        if setter is not None:
            setter(stage, target=target, body_name=body_name)

    def prepare_for_next(self, motion: DirectPickPlaceMotion | None = None) -> None:
        """Return to a short, collision-free observation pose between objects."""
        motion = DirectPickPlaceMotion() if motion is None else motion
        self._set_stage("prepare_next")
        control = np.array([*PARK[:5], self.arm.grip_rad(45.0)])
        self.arm.move_ctrl(control, frames=motion.frames(30))

    def grasp_center(self) -> np.ndarray:
        return np.mean([self.data.geom_xpos[geom] for geom in self.grasp_refs], axis=0)

    def grasp_axis(self) -> np.ndarray:
        vector = (
            self.data.geom_xpos[self.grasp_refs[1]]
            - self.data.geom_xpos[self.grasp_refs[0]]
        )
        return vector / np.linalg.norm(vector)

    def move_grasp_center(
        self,
        target: np.ndarray,
        roll: float,
        grip_pct: float | None,
        frames: int,
    ) -> float:
        """Move the midpoint of the two physical reference pads."""
        target = np.asarray(target, dtype=float)
        grip = (
            self.data.ctrl[self.arm.aids][5]
            if grip_pct is None
            else self.arm.grip_rad(grip_pct)
        )
        saved = (self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy())
        tcp_target = target.copy()
        solution = None
        seed = self.arm.qpos()
        try:
            for _ in range(4):
                solution, _ = self.arm.solve_ik(tcp_target, seed, roll)
                solution[4] = np.clip(roll, self.arm.lo[4], self.arm.hi[4])
                self.data.qpos[self.arm.qadr[:5]] = solution
                self.data.qpos[self.arm.qadr[5]] = grip
                mujoco.mj_forward(self.model, self.data)
                tcp_target = target - (self.grasp_center() - self.arm.tcp_pos())
                seed = solution
        finally:
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = saved
            mujoco.mj_forward(self.model, self.data)
        if solution is None:
            raise RuntimeError(f"no grasp-center pose for {np.round(target, 3)}")
        self.arm.move_ctrl(np.array([*solution, grip]), frames)
        return float(np.linalg.norm(self.grasp_center() - target))

    def move_static_pad(
        self,
        target: np.ndarray,
        roll: float,
        grip_pct: float | None,
        frames: int,
    ) -> float:
        """Move the fixed reference pad to one object face before closing."""
        target = np.asarray(target, dtype=float)
        grip = (
            self.data.ctrl[self.arm.aids][5]
            if grip_pct is None
            else self.arm.grip_rad(grip_pct)
        )
        saved = (self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy())
        tcp_target = target.copy()
        solution = None
        seed = self.arm.qpos()
        try:
            for _ in range(4):
                solution, _ = self.arm.solve_ik(tcp_target, seed, roll)
                solution[4] = np.clip(roll, self.arm.lo[4], self.arm.hi[4])
                self.data.qpos[self.arm.qadr[:5]] = solution
                self.data.qpos[self.arm.qadr[5]] = grip
                mujoco.mj_forward(self.model, self.data)
                static_pad = self.data.geom_xpos[self.grasp_refs[0]]
                tcp_target = target - (static_pad - self.arm.tcp_pos())
                seed = solution
        finally:
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = saved
            mujoco.mj_forward(self.model, self.data)
        if solution is None:
            raise RuntimeError(f"no fixed-pad pose for {np.round(target, 3)}")
        self.arm.move_ctrl(np.array([*solution, grip]), frames)
        return float(
            np.linalg.norm(self.data.geom_xpos[self.grasp_refs[0]] - target)
        )

    def _pad_contacts(self, body_name: str) -> tuple[bool, bool]:
        target_geoms = self.arm.body_geoms(body_name)
        fixed = moving = False
        for contact in self.data.contact:
            pair = {contact.geom1, contact.geom2}
            if not pair & target_geoms:
                continue
            fixed |= bool(pair & set(self.arm.pads["static"]))
            moving |= bool(pair & set(self.arm.pads["moving"]))
        return fixed, moving

    def _move_body_center(
        self,
        body_id: int,
        target: np.ndarray,
        roll: float,
        frames: int,
    ) -> float:
        offset = self.data.xpos[body_id] - self.grasp_center()
        return self.move_grasp_center(
            np.asarray(target, dtype=float) - offset,
            roll,
            grip_pct=None,
            frames=frames,
        )

    @staticmethod
    def _grasp_offset(shape: str) -> np.ndarray:
        if shape == "l_block":
            # Center of the 20 x 60 mm vertical leg, away from the concave corner.
            return np.array([-0.020, 0.010, 0.0])
        return np.zeros(3)

    @staticmethod
    def _pinch_half_width(shape: str) -> float:
        return 0.010 if shape == "l_block" else 0.015

    def place(
        self,
        body_name: str,
        shape: str,
        target_center: np.ndarray,
        motion: DirectPickPlaceMotion | None = None,
    ) -> dict:
        """Pick one block, place it at a box-floor target, and retreat."""
        motion = DirectPickPlaceMotion() if motion is None else motion
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        initial_center = self.data.xpos[body_id].copy()
        rotation = self.data.xmat[body_id].reshape(3, 3)
        grasp_point = initial_center + rotation @ self._grasp_offset(shape)
        above = grasp_point + np.array([0.0, 0.0, 0.080])
        q_probe, _ = self.arm.solve_ik(above, self.arm.qpos(), self.arm.qpos()[4])
        roll, axis_score = self.arm.roll_for_axis(
            np.array([1.0, 0.0, 0.0]), q_probe, signed=True
        )
        print(
            f"[{body_name}] grasp={np.round(grasp_point, 3)} "
            f"roll={roll:+.3f} axis={axis_score:.3f}"
        )

        self._set_stage("approach_above", above, body_name)
        above_residual = self.move_grasp_center(
            above,
            roll,
            grip_pct=40.0,
            frames=motion.frames(30),
        )
        axis = self.grasp_axis()
        face_offset = self._pinch_half_width(shape) + 0.001
        static_above = above - face_offset * axis
        static_grasp = grasp_point - face_offset * axis
        self._set_stage("align_fixed_pad", static_above, body_name)
        self.move_static_pad(
            static_above,
            roll,
            grip_pct=40.0,
            frames=motion.frames(12),
        )
        self._set_stage("descend", static_grasp, body_name)
        grasp_residual = self.move_static_pad(
            static_grasp,
            roll,
            grip_pct=40.0,
            frames=motion.frames(24),
        )
        self._set_stage("close_gripper", grasp_point, body_name)
        contacted = self.arm.close_until_contact(
            [body_name],
            min_pct=2.0,
            start_pct=40.0,
            squeeze_pct=2.0,
            max_frames=motion.frames(60),
        )
        fixed, moving = self._pad_contacts(body_name)
        grip_pct = float(
            (self.data.ctrl[self.arm.aids][5] - self.arm.lo[5])
            / (self.arm.hi[5] - self.arm.lo[5])
            * 100.0
        )
        print(
            f"[{body_name}] contact={contacted} pads={fixed}/{moving} "
            f"grip={grip_pct:.1f}% residual={grasp_residual * 1000:.1f}mm"
        )
        if not (contacted and fixed and moving):
            result = {
                "body": body_name,
                "shape": shape,
                "picked": False,
                "placed": False,
                "failure": "dual_pad_grasp_failed",
                "above_residual_m": above_residual,
                "grasp_residual_m": grasp_residual,
            }
            self.results.append(result)
            return result

        maintained = True
        high_center = initial_center.copy()
        high_center[2] = motion.carry_height_m
        self._set_stage("lift", high_center, body_name)
        self._move_body_center(
            body_id,
            high_center,
            roll,
            frames=motion.frames(30),
        )
        fixed, moving = self._pad_contacts(body_name)
        maintained &= fixed and moving
        lift = float(self.data.xpos[body_id][2] - initial_center[2])

        start_xy = self.data.xpos[body_id][:2].copy()
        carry_target = np.asarray(target_center, dtype=float).copy()
        carry_target[2] = motion.carry_height_m
        self._set_stage("carry_direct", carry_target, body_name)
        for alpha in np.linspace(0.2, 1.0, 5):
            waypoint = carry_target.copy()
            waypoint[:2] = (1.0 - alpha) * start_xy + alpha * carry_target[:2]
            self._move_body_center(
                body_id,
                waypoint,
                roll,
                frames=motion.frames(10),
            )
            fixed, moving = self._pad_contacts(body_name)
            maintained &= fixed and moving

        release_center = np.asarray(target_center, dtype=float).copy()
        release_center[2] = motion.release_height_m
        self._set_stage("lower_into_box", release_center, body_name)
        lower_residual = self._move_body_center(
            body_id,
            release_center,
            roll,
            frames=motion.frames(30),
        )
        fixed, moving = self._pad_contacts(body_name)
        maintained &= fixed and moving

        control = self.data.ctrl[self.arm.aids].copy()
        control[5] = self.arm.grip_rad(motion.release_gripper_pct)
        self._set_stage("release", release_center, body_name)
        self.arm.move_ctrl(control, frames=motion.frames(14))
        self.arm.step_frames(motion.frames(12))
        release_gripper_pct = motion.release_gripper_pct
        fixed, moving = self._pad_contacts(body_name)
        while (fixed or moving) and release_gripper_pct < 70.0:
            release_gripper_pct = min(70.0, release_gripper_pct + 6.0)
            control[5] = self.arm.grip_rad(float(release_gripper_pct))
            self.arm.move_ctrl(control, frames=motion.frames(6))
            fixed, moving = self._pad_contacts(body_name)
        release_clearance_m = 0.0
        if fixed or moving:
            axis = self.grasp_axis()
            direction = -axis if fixed else axis
            clear_target = self.grasp_center() + 0.006 * direction
            self._set_stage("release_clear", clear_target, body_name)
            self.move_grasp_center(
                clear_target,
                roll,
                grip_pct=float(release_gripper_pct),
                frames=motion.frames(8),
            )
            release_clearance_m = 0.006
        retreat = self.grasp_center().copy()
        retreat[2] = motion.retreat_height_m
        self._set_stage("retreat", retreat, body_name)
        self.move_grasp_center(
            retreat,
            roll,
            grip_pct=float(release_gripper_pct),
            frames=motion.frames(26),
        )
        self._set_stage("settle", target_center, body_name)
        self.arm.step_frames(motion.frames(35))
        released_fixed, released_moving = self._pad_contacts(body_name)

        final_center = self.data.xpos[body_id].copy()
        result = {
            "body": body_name,
            "shape": shape,
            "picked": True,
            "dual_pad_contact_maintained": bool(maintained),
            "released": bool(not released_fixed and not released_moving),
            "release_gripper_pct": float(release_gripper_pct),
            "release_clearance_m": release_clearance_m,
            "lift_m": lift,
            "target_center_m": np.asarray(target_center, dtype=float).tolist(),
            "final_center_m": final_center.tolist(),
            "target_error_m": float(np.linalg.norm(final_center[:2] - target_center[:2])),
            "lower_residual_m": lower_residual,
            "placed": bool(
                maintained
                and not released_fixed
                and not released_moving
                and lift >= 0.060
            ),
        }
        print(
            f"[{body_name}] lift={lift * 1000:.1f}mm maintained={maintained} "
            f"released={result['released']} final={np.round(final_center, 3)}"
        )
        self.results.append(result)
        return result

    def close(self) -> dict[str, str]:
        return self.recorder.close()
