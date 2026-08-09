"""Direct single-cube pick/place probe for S2 reachability validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import imageio
import mujoco
import numpy as np

from tasks.common.arm import SUBSTEPS, Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, TaskCameraRenderer
from tasks.tic_tac_toe.environment import TicTacToeEnv
from tasks.tic_tac_toe.expert.quality import (
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PRE_RELEASE_LOSS_GAP_FRAMES,
    acquisition_failure_reason,
    observe_acquisition,
)
from tasks.tic_tac_toe.layout import board_to_world_xy, cell_local_center

GraspAxis = Literal["x", "y"]

CARRY_OBJECT_CENTER_Z_M = 0.120
RELEASE_OBJECT_CENTER_Z_M = 0.034
RETURN_CLEARANCE_FIXED_PAD_Z_M = 0.145
RETURN_TRANSIT_FIXED_PAD_M = (0.0, 0.110, 0.150)
# Direct return grazes the board's near wall only from the middle-left/right cells.
CENTERED_RETURN_CELLS = frozenset({3, 5})
# A pre-existing cube in the near-middle cell lies under the direct home sweep,
# even when the newly placed target itself is elsewhere.
CENTERED_RETURN_BLOCKING_CELLS = frozenset({7})
RETURN_MAX_JOINT_DELTA_PER_FRAME_RAD = 0.020
RETURN_CLEARANCE_MINIMUM_FRAMES = 16
RETURN_TRANSIT_MINIMUM_FRAMES = 28
RETURN_HOME_MINIMUM_FRAMES = 45
OPEN_GRIPPER_PCT = 45.0
RELEASE_GRIPPER_PCT = 30.0
PLACE_PINCH_AXIS_DEG = 30.0
CELL_PLACE_PINCH_AXIS_DEG = {3: 75.0, 7: 0.0}
CELL_TARGET_OFFSET_LOCAL_M = {
    0: (0.0, -0.012),
    1: (0.0, -0.012),
    2: (0.0, -0.012),
    7: (0.0, 0.014),
}


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    result: set[int] = set()
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == base:
                result.add(body)
                break
            cursor = int(model.body_parentid[cursor])
    return result


class S2Recorder:
    """Capture the three policy cameras and transport/contact diagnostics."""

    def __init__(self, env: TicTacToeEnv, output_path: Path | None, every: int = 2):
        self.env = env
        self.model = env.model
        self.output_path = output_path
        self.every = every
        self.index = 0
        self.frame_count = 0
        self.stage = "initial"
        self.active_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, env.instance.active_piece.name
        )
        self.robot_bodies = _robot_body_ids(self.model)
        self.maximum_penetration_m = 0.0
        self.unexpected_contacts: list[dict[str, Any]] = []
        self.retention_enabled = False
        self.contact_gap_frames = 0
        self.maximum_contact_gap_frames = 0
        self.pre_release_loss = False
        self.pre_release_loss_stage: str | None = None
        self._unexpected_contact_keys: set[tuple[str, str, str]] = set()
        self.renderer = None
        self.writer = None
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self.renderer = TaskCameraRenderer(self.model)
            self.writer = imageio.get_writer(
                output_path,
                fps=25,
                codec="libx264",
                quality=7,
            )

    def set_stage(self, stage: str, **_: Any) -> None:
        self.stage = stage

    def begin_retention(self) -> None:
        self.retention_enabled = True
        self.contact_gap_frames = 0

    def end_retention(self) -> None:
        self.retention_enabled = False

    def before_step(self, _data: mujoco.MjData) -> None:
        return

    def _observe_contacts(self, data: mujoco.MjData) -> None:
        active_robot_contact = False
        for contact in data.contact:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            bodies = {body1, body2}
            has_robot = bool(bodies & self.robot_bodies)
            has_active = self.active_body in bodies
            if has_robot and has_active:
                active_robot_contact = True
                self.maximum_penetration_m = max(
                    self.maximum_penetration_m,
                    max(0.0, -float(contact.dist)),
                )
            elif has_robot and (body1 in self.robot_bodies) != (body2 in self.robot_bodies):
                geom1_name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1
                )
                geom2_name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2
                )
                key = (self.stage, geom1_name or "", geom2_name or "")
                row = {
                    "stage": self.stage,
                    "geom1": geom1_name,
                    "geom2": geom2_name,
                    "distance_m": float(contact.dist),
                }
                if key not in self._unexpected_contact_keys:
                    self._unexpected_contact_keys.add(key)
                    self.unexpected_contacts.append(row)
        if not self.retention_enabled:
            return
        if active_robot_contact:
            self.contact_gap_frames = 0
            return
        self.contact_gap_frames += 1
        self.maximum_contact_gap_frames = max(
            self.maximum_contact_gap_frames,
            self.contact_gap_frames,
        )
        if (
            not self.pre_release_loss
            and self.contact_gap_frames >= PRE_RELEASE_LOSS_GAP_FRAMES
        ):
            self.pre_release_loss = True
            self.pre_release_loss_stage = self.stage

    def capture(self, data: mujoco.MjData) -> None:
        self._observe_contacts(data)
        if self.writer is not None and self.index % self.every == 0:
            assert self.renderer is not None
            images = self.renderer.render(data)
            self.writer.append_data(
                np.hstack(
                    [
                        images["wrist_camera"],
                        images["overhead_left_camera"],
                        images["overhead_right_camera"],
                    ]
                )
            )
            self.frame_count += 1
        self.index += 1

    def close(self) -> dict[str, Any]:
        if self.writer is not None:
            self.writer.close()
        if self.renderer is not None:
            self.renderer.close()
        return {
            "dataset_views": None if self.output_path is None else str(self.output_path),
            "video_frames": self.frame_count,
            "maximum_penetration_m": self.maximum_penetration_m,
            "unexpected_contacts": self.unexpected_contacts,
            "maximum_contact_gap_frames": self.maximum_contact_gap_frames,
            "pre_release_loss": self.pre_release_loss,
            "pre_release_loss_stage": self.pre_release_loss_stage,
        }


class TicTacToePickPlaceProbe:
    def __init__(self, env: TicTacToeEnv, recorder: S2Recorder):
        self.env = env
        self.model, self.data = env.model, env.data
        self.recorder = recorder
        self.arm = Arm(self.model, self.data, recorder)
        self.grasp_refs = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("fixed_jaw_box4", "moving_jaw_box2")
        )

    def initialize(self) -> None:
        self.arm.init_rest(settle=25, pose=ROBOT_INITIAL_QPOS_RAD)

    def grasp_center(self) -> np.ndarray:
        return np.mean([self.data.geom_xpos[geom] for geom in self.grasp_refs], axis=0)

    def grasp_axis(self) -> np.ndarray:
        axis = (
            self.data.geom_xpos[self.grasp_refs[1]]
            - self.data.geom_xpos[self.grasp_refs[0]]
        )
        return axis / np.linalg.norm(axis)

    def _solve_reference_pose(
        self,
        target: np.ndarray,
        pinch_axis: np.ndarray,
        *,
        grip_pct: float,
        start_q: np.ndarray,
        fixed_pad: bool = True,
    ) -> tuple[np.ndarray, float, float, float]:
        """Solve a near-vertical pose for the physical pad reference."""
        target = np.asarray(target, dtype=float)
        pinch_axis = np.asarray(pinch_axis, dtype=float)
        pinch_axis /= np.linalg.norm(pinch_axis)
        saved = (self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy())
        tcp_target = target.copy()
        seed = np.asarray(start_q, dtype=float)[:5]
        solution = None
        roll = None
        try:
            for _ in range(5):
                q_arm, _ = self.arm.solve_ik(
                    tcp_target,
                    seed,
                    roll=seed[4],
                    approach=np.array([0.0, 0.0, -1.0]),
                    w_rot=0.08,
                )
                if roll is None:
                    roll, _ = self.arm.roll_for_axis(
                        pinch_axis,
                        q_arm,
                        signed=True,
                    )
                q_arm[4] = np.clip(roll, self.arm.lo[4], self.arm.hi[4])
                self.data.qpos[self.arm.qadr[:5]] = q_arm
                self.data.qpos[self.arm.qadr[5]] = self.arm.grip_rad(grip_pct)
                mujoco.mj_forward(self.model, self.data)
                reference = (
                    self.data.geom_xpos[self.grasp_refs[0]]
                    if fixed_pad
                    else self.grasp_center()
                )
                tcp_target += target - reference
                seed = q_arm
                solution = q_arm
            assert solution is not None
            self.data.qpos[self.arm.qadr[:5]] = solution
            self.data.qpos[self.arm.qadr[5]] = self.arm.grip_rad(grip_pct)
            mujoco.mj_forward(self.model, self.data)

            reference = (
                self.data.geom_xpos[self.grasp_refs[0]]
                if fixed_pad
                else self.grasp_center()
            )
            residual = float(np.linalg.norm(reference - target))
            axis_score = float(np.dot(self.arm.pad_axis(), pinch_axis))
            approach_world = (
                np.asarray(self.data.site_xmat[self.arm.tcp], dtype=float).reshape(3, 3)
                @ self.arm.approach_axis_local()
            )
            approach_error = float(
                math.acos(
                    np.clip(np.dot(approach_world, [0.0, 0.0, -1.0]), -1.0, 1.0)
                )
            )
            if residual > 0.006 or axis_score < 0.85 or approach_error > math.radians(55.0):
                raise RuntimeError(
                    "reference pose violates constraints: "
                    f"residual={residual:.4f} axis={axis_score:.3f} "
                    f"approach={math.degrees(approach_error):.1f}deg"
                )
            return (
                np.array([*solution, self.arm.grip_rad(grip_pct)], dtype=float),
                residual,
                axis_score,
                approach_error,
            )
        finally:
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = saved
            mujoco.mj_forward(self.model, self.data)

    def _placement_target(self) -> np.ndarray:
        cell = self.env.state["optimal_cell"]
        local = cell_local_center(cell) + np.asarray(
            CELL_TARGET_OFFSET_LOCAL_M.get(cell, (0.0, 0.0)), dtype=float
        )
        target = self.env.target_center(cell)
        target[:2] = board_to_world_xy(self.env.instance.board, local)
        return target

    def _home_open_q(self) -> np.ndarray:
        home = ROBOT_INITIAL_QPOS_RAD.copy()
        home[5] = self.arm.grip_rad(OPEN_GRIPPER_PCT)
        return home

    def _requires_centered_return(self) -> bool:
        target_cell = self.env.state["optimal_cell"]
        occupied_cells = {
            cell for cell, side in enumerate(self.env.state["board"]) if side is not None
        }
        return bool(
            target_cell in CENTERED_RETURN_CELLS
            or occupied_cells & CENTERED_RETURN_BLOCKING_CELLS
        )

    def _move_return_target(
        self,
        target_q: np.ndarray,
        *,
        minimum_frames: int,
    ) -> int:
        max_delta = float(
            np.max(
                np.abs(
                    self.data.ctrl[self.arm.aids]
                    - np.asarray(target_q, dtype=float)
                )
            )
        )
        frames = max(
            minimum_frames,
            math.ceil(max_delta / RETURN_MAX_JOINT_DELTA_PER_FRAME_RAD),
        )
        self.arm.move_ctrl(target_q, frames=frames)
        return frames

    def _return_home(
        self,
        *,
        close_before_home: bool = False,
    ) -> tuple[float, float, dict[str, int]]:
        current = self.data.ctrl[self.arm.aids].copy()
        current[5] = (
            ROBOT_INITIAL_QPOS_RAD[5]
            if close_before_home
            else self.arm.grip_rad(OPEN_GRIPPER_PCT)
        )
        self.recorder.set_stage(
            "return_close_before_home" if close_before_home else "return_open_hold"
        )
        self.arm.move_ctrl(current, frames=12)
        home_target = ROBOT_INITIAL_QPOS_RAD if close_before_home else self._home_open_q()
        self.recorder.set_stage("return_home_move")
        home_frames = self._move_return_target(
            home_target,
            minimum_frames=RETURN_HOME_MINIMUM_FRAMES,
        )
        close_frames = 0
        if not close_before_home:
            self.recorder.set_stage("return_close_at_home")
            self.arm.move_ctrl(ROBOT_INITIAL_QPOS_RAD, frames=12)
            close_frames = 12
        self.recorder.set_stage("return_settle")
        self.arm.step_frames(20)
        return (
            float(np.max(np.abs(self.arm.qpos() - ROBOT_INITIAL_QPOS_RAD))),
            float(
                np.max(
                    np.abs(
                        self.data.ctrl[self.arm.aids] - ROBOT_INITIAL_QPOS_RAD
                    )
                )
            ),
            {
                "prehome_gripper": 12,
                "home": home_frames,
                "close_at_home": close_frames,
                "settle": 20,
            },
        )

    def execute(self, grasp_axis: GraspAxis) -> dict[str, Any]:
        body_name = self.env.instance.active_piece.name
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        initial_center = self.data.xpos[body].copy()
        grasp_point = initial_center + np.array([0.0, 0.0, 0.004])
        pick_axis = (
            np.array([1.0, 0.0, 0.0])
            if grasp_axis == "x"
            else np.array([0.0, 1.0, 0.0])
        )
        place_axis_deg = CELL_PLACE_PINCH_AXIS_DEG.get(
            self.env.state["optimal_cell"], PLACE_PINCH_AXIS_DEG
        )
        place_angle = math.radians(place_axis_deg)
        place_axis = np.array([math.cos(place_angle), math.sin(place_angle), 0.0])
        pick_pad_offset_m = 0.016 if grasp_axis == "x" else 0.018
        pick_fixed_pad = grasp_point - pick_pad_offset_m * pick_axis
        pregrasp_q, above_residual, axis_score, _ = self._solve_reference_pose(
            pick_fixed_pad + np.array([0.0, 0.0, 0.080]),
            pick_axis,
            grip_pct=40.0,
            start_q=self.arm.qpos(),
        )
        grasp_q, grasp_residual, _, _ = self._solve_reference_pose(
            pick_fixed_pad,
            pick_axis,
            grip_pct=40.0,
            start_q=pregrasp_q,
        )
        self.recorder.set_stage("approach_above")
        self.arm.move_ctrl(pregrasp_q, frames=40)
        self.arm.step_frames(10)
        self.recorder.set_stage("descend")
        self.arm.move_ctrl(grasp_q, frames=40)
        self.arm.step_frames(10)
        axis = self.grasp_axis()
        self.recorder.set_stage("close_gripper")
        contacted = self.arm.close_until_contact(
            [body_name],
            min_pct=2.0,
            start_pct=40.0,
            squeeze_pct=2.0,
            max_frames=60,
            pinch_axis=axis,
            minimum_contact_force_n=MINIMUM_INITIAL_CONTACT_FORCE_N,
            minimum_normal_alignment=MINIMUM_CONTACT_NORMAL_ALIGNMENT,
        )
        acquisition = observe_acquisition(
            self.arm,
            body_name,
            axis,
            contact_close_succeeded=contacted,
            maximum_penetration_m=self.recorder.maximum_penetration_m,
        )
        acquisition_failure = acquisition_failure_reason(acquisition)
        if acquisition_failure is not None:
            self.recorder.set_stage("failed_grasp_retreat")
            retreat_q = pregrasp_q.copy()
            retreat_q[5] = self.arm.grip_rad(OPEN_GRIPPER_PCT)
            self.arm.move_ctrl(retreat_q, frames=30)
            home_qpos_error, home_ctrl_error, return_frames = self._return_home()
            return {
                "success": False,
                "grasp_axis": grasp_axis,
                "axis_score": axis_score,
                "above_residual_m": above_residual,
                "grasp_residual_m": grasp_residual,
                "acquisition": acquisition.__dict__,
                "acquisition_failure": acquisition_failure,
                "pre_release_loss": False,
                "final_evaluation": self.env.evaluate(),
                "home_qpos_error_rad": home_qpos_error,
                "home_ctrl_error_rad": home_ctrl_error,
                "return_segment_frames": return_frames,
            }

        self.recorder.begin_retention()
        closed_pct = float(
            (self.data.ctrl[self.arm.aids][5] - self.arm.lo[5])
            / (self.arm.hi[5] - self.arm.lo[5])
            * 100.0
        )
        lift_fixed_pad = pick_fixed_pad.copy()
        lift_fixed_pad[2] = CARRY_OBJECT_CENTER_Z_M + 0.004
        lift_q, _, _, _ = self._solve_reference_pose(
            lift_fixed_pad,
            pick_axis,
            grip_pct=closed_pct,
            start_q=self.arm.qpos(),
        )
        self.recorder.set_stage("lift")
        self.arm.move_ctrl(lift_q, frames=40)
        self.arm.step_frames(10)
        rotate_fixed_pad = self.data.xpos[body].copy()
        rotate_fixed_pad[2] = CARRY_OBJECT_CENTER_Z_M + 0.004
        rotate_fixed_pad -= 0.016 * place_axis
        rotate_q, _, _, _ = self._solve_reference_pose(
            rotate_fixed_pad,
            place_axis,
            grip_pct=closed_pct,
            start_q=lift_q,
        )
        self.recorder.set_stage("rotate_at_clearance")
        self.arm.move_ctrl(rotate_q, frames=25)
        self.arm.step_frames(5)
        target_center = self._placement_target()
        place_fixed_pad = target_center + np.array([0.0, 0.0, 0.004]) - 0.016 * place_axis
        hover_fixed_pad = place_fixed_pad.copy()
        hover_fixed_pad[2] = CARRY_OBJECT_CENTER_Z_M + 0.004
        start_fixed_xy = rotate_fixed_pad[:2].copy()
        previous_q = rotate_q
        self.recorder.set_stage("carry")
        for alpha in np.linspace(0.2, 1.0, 5):
            waypoint = hover_fixed_pad.copy()
            waypoint[:2] = (
                (1.0 - alpha) * start_fixed_xy + alpha * hover_fixed_pad[:2]
            )
            waypoint_q, _, _, _ = self._solve_reference_pose(
                waypoint,
                place_axis,
                grip_pct=closed_pct,
                start_q=previous_q,
            )
            self.arm.move_ctrl(waypoint_q, frames=16)
            previous_q = waypoint_q
        drop_fixed_pad = place_fixed_pad.copy()
        drop_fixed_pad[2] = RELEASE_OBJECT_CENTER_Z_M + 0.004
        drop_q, lower_residual, _, _ = self._solve_reference_pose(
            drop_fixed_pad,
            place_axis,
            grip_pct=closed_pct,
            start_q=previous_q,
        )
        self.recorder.set_stage("lower")
        self.arm.move_ctrl(drop_q, frames=40)
        self.arm.step_frames(10)

        control = drop_q.copy()
        control[5] = self.arm.grip_rad(RELEASE_GRIPPER_PCT)
        self.recorder.end_retention()
        self.recorder.set_stage("release")
        self.arm.move_ctrl(control, frames=14)
        self.arm.step_frames(12)
        retreat_q, _, _, _ = self._solve_reference_pose(
            hover_fixed_pad,
            place_axis,
            grip_pct=RELEASE_GRIPPER_PCT,
            start_q=control,
        )
        self.recorder.set_stage("retreat")
        self.arm.move_ctrl(retreat_q, frames=35)
        return_path = "direct"
        return_frames: dict[str, int] = {}
        if self._requires_centered_return():
            return_clearance_pad = hover_fixed_pad.copy()
            return_clearance_pad[2] = RETURN_CLEARANCE_FIXED_PAD_Z_M
            return_clearance_q, _, _, _ = self._solve_reference_pose(
                return_clearance_pad,
                place_axis,
                grip_pct=OPEN_GRIPPER_PCT,
                start_q=retreat_q,
            )
            return_axis = np.array([1.0, 0.0, 0.0])
            return_transit_q, _, _, _ = self._solve_reference_pose(
                np.asarray(RETURN_TRANSIT_FIXED_PAD_M, dtype=float),
                return_axis,
                grip_pct=OPEN_GRIPPER_PCT,
                start_q=return_clearance_q,
            )
            self.recorder.set_stage("return_clearance")
            return_frames["clearance"] = self._move_return_target(
                return_clearance_q,
                minimum_frames=RETURN_CLEARANCE_MINIMUM_FRAMES,
            )
            self.recorder.set_stage("return_transit")
            return_frames["transit"] = self._move_return_target(
                return_transit_q,
                minimum_frames=RETURN_TRANSIT_MINIMUM_FRAMES,
            )
            return_path = "centered_clearance"
        home_qpos_error, home_ctrl_error, home_frames = self._return_home(
            close_before_home=return_path == "centered_clearance"
        )
        return_frames.update(home_frames)
        return_duration_s = (
            sum(return_frames.values()) * float(self.model.opt.timestep) * SUBSTEPS
        )
        final_evaluation = self.env.evaluate()
        success = bool(
            acquisition_failure is None
            and not self.recorder.pre_release_loss
            and not self.recorder.unexpected_contacts
            and home_qpos_error <= 0.020
            and home_ctrl_error <= 1e-9
            and final_evaluation["task_success"]
        )
        return {
            "success": success,
            "grasp_axis": grasp_axis,
            "place_pinch_axis_deg": place_axis_deg,
            "placement_target_m": target_center.tolist(),
            "return_path": return_path,
            "return_segment_frames": return_frames,
            "return_duration_s": return_duration_s,
            "axis_score": axis_score,
            "above_residual_m": above_residual,
            "grasp_residual_m": grasp_residual,
            "lower_residual_m": lower_residual,
            "acquisition": acquisition.__dict__,
            "acquisition_failure": acquisition_failure,
            "pre_release_loss": self.recorder.pre_release_loss,
            "pre_release_loss_stage": self.recorder.pre_release_loss_stage,
            "final_evaluation": final_evaluation,
            "home_qpos_error_rad": home_qpos_error,
            "home_ctrl_error_rad": home_ctrl_error,
        }


def execute_pick_place(
    env: TicTacToeEnv,
    *,
    grasp_axis: GraspAxis,
    output_path: Path | None = None,
) -> dict[str, Any]:
    recorder = S2Recorder(env, output_path)
    probe = TicTacToePickPlaceProbe(env, recorder)
    caught: Exception | None = None
    result: dict[str, Any]
    try:
        probe.initialize()
        result = probe.execute(grasp_axis)
    except Exception as error:
        caught = error
        result = {
            "success": False,
            "grasp_axis": grasp_axis,
            "error": f"{type(error).__name__}: {error}",
        }
    video = recorder.close()
    result["diagnostics"] = video
    if caught is not None:
        result["exception"] = repr(caught)
    return result


__all__ = ["GraspAxis", "S2Recorder", "TicTacToePickPlaceProbe", "execute_pick_place"]
