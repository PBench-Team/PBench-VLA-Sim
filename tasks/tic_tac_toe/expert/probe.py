"""Direct single-cube pick/place probe for S2 reachability validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio
import mujoco
import numpy as np

from tasks.assets.tic_tac_toe.model import CUBE_HALF_M
from tasks.common.arm import Arm
from tasks.common.cadence import BASE_CONTROL_HZ, CONTROL_TICKS_PER_SAMPLE, frames
from tasks.common.scene_base import TaskCameraRenderer
from tasks.tic_tac_toe.environment import TicTacToeEnv
from tasks.tic_tac_toe.expert.quality import (
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PRE_RELEASE_LOSS_GAP_FRAMES,
    acquisition_failure_reason,
    observe_acquisition,
)
from tasks.tic_tac_toe.layout import board_to_world_xy, cell_local_center

CARRY_OBJECT_CENTER_Z_M = 0.120
RELEASE_OBJECT_CENTER_Z_M = 0.028
RETURN_CLEARANCE_FIXED_PAD_Z_M = 0.145
# Segment length follows the joint distance to cover, the same way
# ``desk01_v2.expert.execution`` derives it, so that a far cell costs more
# control ticks than a near one instead of every cell costing the same.
# Joint speed caps: 1 rad/s, 0.5 rad/s near the cube.
MAX_JOINT_DELTA_PER_FRAME_RAD = 1.0 / BASE_CONTROL_HZ
GRASP_MAX_JOINT_DELTA_PER_FRAME_RAD = 0.5 / BASE_CONTROL_HZ
MINIMUM_SEGMENT_FRAMES = frames(0.24)
RETURN_CLEARANCE_MINIMUM_FRAMES = frames(0.32)
RETURN_HOME_MINIMUM_FRAMES = frames(0.9)
PLACE_PINCH_AXIS_DEGREES = tuple(float(value) for value in range(0, 180, 10))
MAX_PAIR_CHECKS = 36
MAX_CUBE_FACE_ANGLE_ERROR_DEG = 10.0
MAXIMUM_APPROACH_ERROR_DEG = 65.0
MINIMUM_PLACE_AXIS_SCORE = 0.90
NEAR_ROW_LOW_ANGLE_EXTRA_M = 0.001
NEAR_ROW_HIGH_ANGLE_ADJUSTMENT_M = -0.002
TRANSPORT_MAXIMUM_RESIDUAL_M = 0.013
NOMINAL_PLACE_CENTER_OFFSET_M = 0.016
GRASP_SQUEEZE_PCT = 4.0
OPEN_GRIPPER_PCT = 45.0
RELEASE_GRIPPER_PCT = 28.0
CELL_TARGET_OFFSET_LOCAL_M = {
    0: (0.0, -0.008),
    1: (0.0, -0.008),
    2: (0.0, -0.008),
    6: (0.0, 0.005),
    7: (0.0, 0.005),
    8: (0.0, 0.005),
}


def _align_action_frames(frames: int) -> int:
    """Round a control-tick budget up to the dataset sampling cadence."""
    every = CONTROL_TICKS_PER_SAMPLE
    return ((frames + every - 1) // every) * every


@dataclass(frozen=True)
class ExpertCandidate:
    name: str
    grasp_angle_deg: float
    place_angle_deg: float
    pick_pad_offset_m: float
    planning_score: float = 0.0
    planning_metrics: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "grasp_angle_deg": self.grasp_angle_deg,
            "place_angle_deg": self.place_angle_deg,
            "pick_pad_offset_m": self.pick_pad_offset_m,
            "planning_score": self.planning_score,
            "planning_metrics": dict(self.planning_metrics),
        }


def _undirected_axis_distance_deg(first: float, second: float) -> float:
    return abs((first - second + 90.0) % 180.0 - 90.0)


def _select_grasp_diverse_candidates(
    ranked: list[ExpertCandidate],
    max_candidates: int,
) -> list[ExpertCandidate]:
    if not ranked or max_candidates == 0:
        return []
    primary = ranked[0]
    selected = [primary]
    if max_candidates == 1:
        return selected
    different_grasp = [
        candidate
        for candidate in ranked[1:]
        if candidate.grasp_angle_deg != primary.grasp_angle_deg
        and candidate.place_angle_deg == primary.place_angle_deg
    ]
    if different_grasp:
        alternate = min(
            different_grasp,
            key=lambda candidate: (
                candidate.planning_score,
                candidate.grasp_angle_deg,
            ),
        )
    else:
        alternate = min(
            ranked[1:],
            key=lambda candidate: (
                _undirected_axis_distance_deg(
                    candidate.place_angle_deg,
                    candidate.grasp_angle_deg,
                ),
                candidate.planning_score,
                candidate.grasp_angle_deg,
                candidate.place_angle_deg,
            ),
            default=None,
        )
    if alternate is not None:
        selected.append(alternate)
    if max_candidates >= 3:
        different_place_pool = [
            candidate
            for candidate in ranked[1:]
            if candidate not in selected
            and candidate.grasp_angle_deg == primary.grasp_angle_deg
            and candidate.place_angle_deg != primary.place_angle_deg
        ]
        if not different_place_pool:
            different_place_pool = [
                candidate
                for candidate in ranked[1:]
                if candidate not in selected
                and candidate.place_angle_deg != primary.place_angle_deg
            ]
        different_place = max(
            different_place_pool,
            key=lambda candidate: (
                _undirected_axis_distance_deg(
                    candidate.place_angle_deg,
                    primary.place_angle_deg,
                ),
                -candidate.planning_score,
                -candidate.grasp_angle_deg,
                -candidate.place_angle_deg,
            ),
            default=None,
        )
        if different_place is not None:
            selected.insert(0, different_place)
    represented_places = {candidate.place_angle_deg for candidate in selected}
    best_by_remaining_place: dict[float, ExpertCandidate] = {}
    for candidate in ranked:
        if (
            candidate not in selected
            and candidate.place_angle_deg not in represented_places
        ):
            best_by_remaining_place.setdefault(candidate.place_angle_deg, candidate)
    for candidate in best_by_remaining_place.values():
        if len(selected) >= max_candidates:
            break
        selected.append(candidate)
    for candidate in ranked:
        if len(selected) >= max_candidates:
            break
        if candidate not in selected:
            selected.append(candidate)
    return selected[:max_candidates]


def pick_pad_offset_m(angle_deg: float) -> float:
    axis = TicTacToePickPlaceProbe._axis_from_degrees(angle_deg)
    return float(
        CUBE_HALF_M * (abs(axis[0]) + abs(axis[1]))
        + (0.003 if abs(axis[1]) >= abs(axis[0]) else 0.001)
    )


def grasp_axis_degrees(active_yaw_rad: float) -> tuple[float, ...]:
    """Return a 10-degree undirected grid anchored to the cube's local axes."""
    yaw_deg = math.degrees(active_yaw_rad) % 180.0
    return tuple((yaw_deg + offset) % 180.0 for offset in range(0, 180, 10))


def grasp_face_error_deg(angle_deg: float, active_yaw_rad: float) -> float:
    yaw_deg = math.degrees(active_yaw_rad) % 180.0
    delta = (angle_deg - yaw_deg) % 90.0
    return min(delta, 90.0 - delta)


def grasp_precheck_axis_degrees(active_yaw_rad: float) -> tuple[float, ...]:
    return tuple(
        angle
        for angle in grasp_axis_degrees(active_yaw_rad)
        if grasp_face_error_deg(angle, active_yaw_rad)
        <= MAX_CUBE_FACE_ANGLE_ERROR_DEG + 1e-12
    )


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

    def __init__(
        self,
        env: TicTacToeEnv,
        output_path: Path | None,
        every: int = 1,
        *,
        save_individual_views: bool = False,
    ):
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
        self.view_writers: dict[str, Any] = {}
        self.video_paths: dict[str, str] = {}
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self.renderer = TaskCameraRenderer(self.model)
            self.writer = imageio.get_writer(
                output_path,
                fps=BASE_CONTROL_HZ,
                codec="libx264",
                quality=7,
            )
            self.video_paths["preview"] = str(output_path)
            if save_individual_views:
                for role in ("wrist", "left_rear", "right_rear"):
                    path = output_path.with_name(f"{output_path.stem}_{role}.mp4")
                    self.view_writers[role] = imageio.get_writer(
                        path,
                        fps=BASE_CONTROL_HZ,
                        codec="libx264",
                        quality=7,
                    )
                    self.video_paths[role] = str(path)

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
            elif has_robot and (body1 in self.robot_bodies) != (
                body2 in self.robot_bodies
            ):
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
            for role, image_key in (
                ("wrist", "wrist_camera"),
                ("left_rear", "overhead_left_camera"),
                ("right_rear", "overhead_right_camera"),
            ):
                if role in self.view_writers:
                    self.view_writers[role].append_data(images[image_key])
            self.frame_count += 1
        self.index += 1

    def close(self) -> dict[str, Any]:
        if self.writer is not None:
            self.writer.close()
        for writer in self.view_writers.values():
            writer.close()
        if self.renderer is not None:
            self.renderer.close()
        return {
            "dataset_views": None
            if self.output_path is None
            else str(self.output_path),
            "video_paths": dict(self.video_paths),
            "video_frames": self.frame_count,
            "maximum_penetration_m": self.maximum_penetration_m,
            "unexpected_contacts": self.unexpected_contacts,
            "maximum_contact_gap_frames": self.maximum_contact_gap_frames,
            "pre_release_loss": self.pre_release_loss,
            "pre_release_loss_stage": self.pre_release_loss_stage,
        }


class TicTacToePickPlaceProbe:
    def __init__(
        self,
        env: TicTacToeEnv,
        recorder: S2Recorder,
        *,
        action_hold_frames: int = 1,
    ):
        self.env = env
        self.model, self.data = env.model, env.data
        self.recorder = recorder
        self.arm = Arm(
            self.model,
            self.data,
            recorder,
            action_hold_frames=action_hold_frames,
        )
        self.grasp_refs = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("fixed_jaw_box4", "moving_jaw_box2")
        )

    def initialize(self) -> None:
        self.arm.init_rest(settle=frames(0.5), pose=self.env.initial_qpos())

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
        minimum_axis_score: float = 0.85,
        maximum_residual_m: float = 0.006,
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
                math.acos(np.clip(np.dot(approach_world, [0.0, 0.0, -1.0]), -1.0, 1.0))
            )
            if (
                residual > maximum_residual_m
                or axis_score < minimum_axis_score
                or approach_error > math.radians(MAXIMUM_APPROACH_ERROR_DEG)
            ):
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

    def _placement_target(self, place_angle_deg: float | None = None) -> np.ndarray:
        cell = self.env.state["optimal_cell"]
        offset = np.asarray(
            CELL_TARGET_OFFSET_LOCAL_M.get(cell, (0.0, 0.0)),
            dtype=float,
        )
        if (
            cell >= 6
            and place_angle_deg is not None
            and min(place_angle_deg, 180.0 - place_angle_deg) <= 30.0
        ):
            offset[1] += NEAR_ROW_LOW_ANGLE_EXTRA_M
        elif (
            cell >= 6
            and place_angle_deg is not None
            and 100.0 <= place_angle_deg <= 140.0
        ):
            offset[1] += NEAR_ROW_HIGH_ANGLE_ADJUSTMENT_M
        local = cell_local_center(cell) + np.asarray(offset, dtype=float)
        target = self.env.target_center(cell)
        target[:2] = board_to_world_xy(self.env.instance.board, local)
        return target

    @staticmethod
    def _axis_from_degrees(angle_deg: float) -> np.ndarray:
        angle = math.radians(angle_deg)
        return np.array([math.cos(angle), math.sin(angle), 0.0])

    def _pose_has_unexpected_contact(
        self,
        q: np.ndarray,
        *,
        allow_active_piece: bool,
    ) -> bool:
        saved = (self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy())
        robot_bodies = _robot_body_ids(self.model)
        active_body = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            self.env.instance.active_piece.name,
        )
        try:
            self.data.qpos[self.arm.qadr] = np.asarray(q, dtype=float)
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            for contact in self.data.contact:
                body1 = int(self.model.geom_bodyid[int(contact.geom1)])
                body2 = int(self.model.geom_bodyid[int(contact.geom2)])
                if (body1 in robot_bodies) == (body2 in robot_bodies):
                    continue
                if allow_active_piece and active_body in {body1, body2}:
                    continue
                return True
            return False
        finally:
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = saved
            mujoco.mj_forward(self.model, self.data)

    def has_initial_robot_contact(self) -> bool:
        return self._pose_has_unexpected_contact(
            self.arm.qpos(),
            allow_active_piece=False,
        )

    def _near_base_pick(self) -> bool:
        return bool(np.linalg.norm(self.env.instance.active_piece.center_m[:2]) < 0.120)

    def _pick_pregrasp(self, fixed_pad: np.ndarray) -> np.ndarray:
        # A tall vertical approach above the newly included inner corner folds
        # the arm past its reachable workspace. Approach lower, then lift out.
        height = 0.040 if self._near_base_pick() else 0.080
        return fixed_pad + np.array([0.0, 0.0, height])

    def _pick_clearance(self, position: np.ndarray) -> np.ndarray:
        target = position.copy()
        target[2] = CARRY_OBJECT_CENTER_Z_M + 0.004
        if self._near_base_pick():
            target[1] = max(target[1], 0.140)
        return target

    def plan_candidates(
        self,
        *,
        max_candidates: int = 6,
        allowed_grasp_angles: set[float] | None = None,
        grasp_closed_pct_by_angle: dict[float, float] | None = None,
    ) -> tuple[list[ExpertCandidate], dict[str, Any]]:
        if not 1 <= max_candidates <= 6:
            raise ValueError("tic-tac-toe supports one to six dynamic candidates")
        body = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            self.env.instance.active_piece.name,
        )
        current_q = self.arm.qpos()
        grasp_point = self.data.xpos[body].copy() + np.array([0.0, 0.0, 0.004])
        pick_options = []
        pick_rejections: dict[str, str] = {}
        active_yaw_rad = self.env.instance.active_yaw_rad
        pick_angle_grid = grasp_axis_degrees(active_yaw_rad)
        for angle_deg in pick_angle_grid:
            if (
                allowed_grasp_angles is not None
                and angle_deg not in allowed_grasp_angles
            ):
                pick_rejections[str(int(angle_deg))] = "dynamic grasp precheck rejected"
                continue
            face_error = grasp_face_error_deg(angle_deg, active_yaw_rad)
            if face_error > MAX_CUBE_FACE_ANGLE_ERROR_DEG:
                pick_rejections[f"{angle_deg:.3f}"] = (
                    "cube face-normal alignment exceeds 10 degrees"
                )
                continue
            axis = self._axis_from_degrees(angle_deg)
            candidate_pick_pad_offset_m = pick_pad_offset_m(angle_deg)
            carry_grip_pct = (
                20.0
                if grasp_closed_pct_by_angle is None
                else grasp_closed_pct_by_angle[angle_deg]
            )
            fixed_pad = grasp_point - candidate_pick_pad_offset_m * axis
            try:
                pregrasp_q, above_residual, axis_score, approach_error = (
                    self._solve_reference_pose(
                        self._pick_pregrasp(fixed_pad),
                        axis,
                        grip_pct=40.0,
                        start_q=current_q,
                    )
                )
                grasp_q, grasp_residual, _, _ = self._solve_reference_pose(
                    fixed_pad,
                    axis,
                    grip_pct=40.0,
                    start_q=pregrasp_q,
                )
                lift_pad = self._pick_clearance(fixed_pad)
                lift_q, lift_residual, _, _ = self._solve_reference_pose(
                    lift_pad,
                    axis,
                    grip_pct=carry_grip_pct,
                    start_q=grasp_q,
                )
                if (
                    self._pose_has_unexpected_contact(
                        pregrasp_q, allow_active_piece=False
                    )
                    or self._pose_has_unexpected_contact(
                        grasp_q, allow_active_piece=True
                    )
                    or self._pose_has_unexpected_contact(
                        lift_q, allow_active_piece=False
                    )
                ):
                    raise RuntimeError("scratch pose has unexpected contact")
            except Exception as error:
                pick_rejections[str(int(angle_deg))] = (
                    f"{type(error).__name__}: {error}"
                )
                continue
            joint_travel = float(
                np.linalg.norm(pregrasp_q - current_q)
                + np.linalg.norm(grasp_q - pregrasp_q)
                + np.linalg.norm(lift_q - grasp_q)
            )
            pick_options.append(
                {
                    "angle_deg": angle_deg,
                    "joint_travel": joint_travel,
                    "above_residual": above_residual,
                    "grasp_residual": grasp_residual,
                    "lift_residual": lift_residual,
                    "axis_score": axis_score,
                    "approach_error": approach_error,
                    "lift_q": lift_q,
                    "pick_pad_offset_m": candidate_pick_pad_offset_m,
                    "carry_grip_pct": carry_grip_pct,
                }
            )

        place_options = []
        place_rejections: dict[str, str] = {}
        for angle_deg in PLACE_PINCH_AXIS_DEGREES:
            target_center = self._placement_target(angle_deg)
            axis = self._axis_from_degrees(angle_deg)
            fixed_pad = (
                target_center
                + np.array([0.0, 0.0, 0.004])
                - NOMINAL_PLACE_CENTER_OFFSET_M * axis
            )
            hover_pad = fixed_pad.copy()
            hover_pad[2] = CARRY_OBJECT_CENTER_Z_M + 0.004
            drop_pad = fixed_pad.copy()
            drop_pad[2] = RELEASE_OBJECT_CENTER_Z_M + 0.004
            try:
                hover_q, hover_residual, axis_score, approach_error = (
                    self._solve_reference_pose(
                        hover_pad,
                        axis,
                        grip_pct=20.0,
                        start_q=current_q,
                    )
                )
                drop_q, drop_residual, _, _ = self._solve_reference_pose(
                    drop_pad,
                    axis,
                    grip_pct=20.0,
                    start_q=hover_q,
                )
                if axis_score < MINIMUM_PLACE_AXIS_SCORE:
                    raise RuntimeError(
                        f"place axis score {axis_score:.3f} is below "
                        f"{MINIMUM_PLACE_AXIS_SCORE:.2f}"
                    )
                if self._pose_has_unexpected_contact(
                    hover_q, allow_active_piece=False
                ) or self._pose_has_unexpected_contact(
                    drop_q, allow_active_piece=False
                ):
                    raise RuntimeError("scratch pose has unexpected contact")
            except Exception as error:
                place_rejections[str(int(angle_deg))] = (
                    f"{type(error).__name__}: {error}"
                )
                continue
            joint_travel = float(
                np.linalg.norm(hover_q - current_q) + np.linalg.norm(drop_q - hover_q)
            )
            place_options.append(
                {
                    "angle_deg": angle_deg,
                    "joint_travel": joint_travel,
                    "hover_residual": hover_residual,
                    "drop_residual": drop_residual,
                    "axis_score": axis_score,
                    "approach_error": approach_error,
                    "target_center": target_center,
                }
            )

        preliminary_pairs = sorted(
            (
                (
                    (
                        float(pick["joint_travel"] + place["joint_travel"]),
                        float(pick["angle_deg"]),
                        float(place["angle_deg"]),
                    ),
                    pick,
                    place,
                )
                for pick in pick_options
                for place in place_options
            ),
            key=lambda row: row[0],
        )
        ranked: list[tuple[tuple[float, ...], ExpertCandidate]] = []
        pair_rejections: dict[str, str] = {}
        pair_rejection_count = 0
        pair_checks = 0
        primary_candidate: ExpertCandidate | None = None
        for _, pick, place in preliminary_pairs[:MAX_PAIR_CHECKS]:
            pair_checks += 1
            target_center = np.asarray(place["target_center"], dtype=float)
            place_axis = self._axis_from_degrees(float(place["angle_deg"]))
            rotate_pad = self._pick_clearance(grasp_point)
            rotate_pad -= NOMINAL_PLACE_CENTER_OFFSET_M * place_axis
            place_pad = (
                target_center
                + np.array([0.0, 0.0, 0.004])
                - NOMINAL_PLACE_CENTER_OFFSET_M * place_axis
            )
            hover_pad = place_pad.copy()
            hover_pad[2] = CARRY_OBJECT_CENTER_Z_M + 0.004
            drop_pad = place_pad.copy()
            drop_pad[2] = RELEASE_OBJECT_CENTER_Z_M + 0.004
            pair_name = f"g{int(pick['angle_deg']):03d}_p{int(place['angle_deg']):03d}"
            try:
                carry_grip_pct = float(pick["carry_grip_pct"])
                rotate_q, rotate_residual, _, _ = self._solve_reference_pose(
                    rotate_pad,
                    place_axis,
                    grip_pct=carry_grip_pct,
                    start_q=pick["lift_q"],
                )
                if self._pose_has_unexpected_contact(
                    rotate_q, allow_active_piece=False
                ):
                    raise RuntimeError("rotate pose has unexpected contact")
                previous_q = rotate_q
                start_xy = rotate_pad[:2].copy()
                carry_travel = 0.0
                carry_residual = 0.0
                for alpha in np.linspace(0.2, 1.0, 5):
                    waypoint = hover_pad.copy()
                    waypoint[:2] = (1.0 - alpha) * start_xy + alpha * hover_pad[:2]
                    waypoint_q, waypoint_residual, _, _ = self._solve_reference_pose(
                        waypoint,
                        place_axis,
                        grip_pct=carry_grip_pct,
                        start_q=previous_q,
                    )
                    if self._pose_has_unexpected_contact(
                        waypoint_q, allow_active_piece=False
                    ):
                        raise RuntimeError("carry pose has unexpected contact")
                    carry_travel += float(np.linalg.norm(waypoint_q - previous_q))
                    carry_residual += waypoint_residual
                    previous_q = waypoint_q
                drop_q, drop_residual, _, _ = self._solve_reference_pose(
                    drop_pad,
                    place_axis,
                    grip_pct=carry_grip_pct,
                    start_q=previous_q,
                )
                if self._pose_has_unexpected_contact(drop_q, allow_active_piece=False):
                    raise RuntimeError("drop pose has unexpected contact")
                release_q = drop_q.copy()
                release_q[5] = self.arm.grip_rad(RELEASE_GRIPPER_PCT)
                if self._pose_has_unexpected_contact(
                    release_q, allow_active_piece=False
                ):
                    raise RuntimeError("release pose has unexpected contact")
                if not self._joint_path_is_clear(drop_q, release_q):
                    raise RuntimeError("release path has unexpected contact")
                retreat_q, retreat_residual, _, _ = self._solve_reference_pose(
                    hover_pad,
                    place_axis,
                    grip_pct=RELEASE_GRIPPER_PCT,
                    start_q=release_q,
                    minimum_axis_score=0.0,
                )
                if self._pose_has_unexpected_contact(
                    retreat_q, allow_active_piece=False
                ):
                    raise RuntimeError("retreat pose has unexpected contact")
                if not self._joint_path_is_clear(drop_q, retreat_q):
                    raise RuntimeError("retreat path has unexpected contact")
            except Exception as error:
                pair_rejection_count += 1
                if len(pair_rejections) < 40:
                    pair_rejections[pair_name] = f"{type(error).__name__}: {error}"
                continue
            residual = float(
                pick["above_residual"]
                + pick["grasp_residual"]
                + pick["lift_residual"]
                + rotate_residual
                + carry_residual
                + drop_residual
                + retreat_residual
            )
            joint_travel = float(
                pick["joint_travel"]
                + np.linalg.norm(rotate_q - pick["lift_q"])
                + carry_travel
                + np.linalg.norm(drop_q - previous_q)
                + np.linalg.norm(release_q - drop_q)
                + np.linalg.norm(retreat_q - release_q)
            )
            score = joint_travel + 10.0 * residual
            candidate = ExpertCandidate(
                name=(f"g{pick['angle_deg']:06.2f}_p{place['angle_deg']:06.2f}"),
                grasp_angle_deg=float(pick["angle_deg"]),
                place_angle_deg=float(place["angle_deg"]),
                pick_pad_offset_m=float(pick["pick_pad_offset_m"]),
                planning_score=score,
                planning_metrics=(
                    ("joint_travel_rad", joint_travel),
                    ("pose_residual_sum_m", residual),
                    ("pick_axis_score", float(pick["axis_score"])),
                    ("place_axis_score", float(place["axis_score"])),
                    ("planned_closed_gripper_pct", carry_grip_pct),
                ),
            )
            ranked.append(
                (
                    (
                        score,
                        residual,
                        float(pick["angle_deg"]),
                        float(place["angle_deg"]),
                    ),
                    candidate,
                )
            )
            if primary_candidate is None and len(ranked) >= max_candidates:
                primary_candidate = min(ranked, key=lambda row: row[0])[1]
            if max_candidates == 1:
                break
            if primary_candidate is not None:
                different_grasp = any(
                    alternate.grasp_angle_deg != primary_candidate.grasp_angle_deg
                    for _, alternate in ranked
                )
                if max_candidates == 2 and different_grasp:
                    break
                same_grasp_different_place = any(
                    alternate.grasp_angle_deg == primary_candidate.grasp_angle_deg
                    and _undirected_axis_distance_deg(
                        alternate.place_angle_deg,
                        primary_candidate.place_angle_deg,
                    )
                    >= 20.0
                    for _, alternate in ranked
                )
                if (
                    max_candidates <= 3
                    and same_grasp_different_place
                    and (len(pick_options) == 1 or different_grasp)
                ):
                    break
        ranked.sort(key=lambda row: row[0])
        if primary_candidate is None and ranked:
            primary_candidate = ranked[0][1]
        ordered_candidates = (
            []
            if primary_candidate is None
            else [primary_candidate]
            + [
                candidate
                for _, candidate in ranked
                if candidate.name != primary_candidate.name
            ]
        )
        candidates = _select_grasp_diverse_candidates(
            ordered_candidates,
            max_candidates,
        )
        return candidates, {
            "grasp_angle_grid_deg": list(pick_angle_grid),
            "place_angle_grid_deg": list(PLACE_PINCH_AXIS_DEGREES),
            "pick_feasible": len(pick_options),
            "place_feasible": len(place_options),
            "pick_rejections": pick_rejections,
            "place_rejections": place_rejections,
            "pair_rejection_count": pair_rejection_count,
            "pair_checks": pair_checks,
            "pair_search_truncated": pair_checks < len(preliminary_pairs),
            "pair_rejection_examples": pair_rejections,
            "selected_candidates": [candidate.to_dict() for candidate in candidates],
        }

    def validate_grasp_candidate(self, candidate: ExpertCandidate) -> dict[str, Any]:
        body_name = self.env.instance.active_piece.name
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        grasp_point = self.data.xpos[body].copy() + np.array([0.0, 0.0, 0.004])
        pick_axis = self._axis_from_degrees(candidate.grasp_angle_deg)
        pick_fixed_pad = grasp_point - candidate.pick_pad_offset_m * pick_axis
        pregrasp_q, above_residual, axis_score, _ = self._solve_reference_pose(
            self._pick_pregrasp(pick_fixed_pad),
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
        self.recorder.set_stage("grasp_validation_approach")
        self._move_capped(
            pregrasp_q, max_delta_per_frame=GRASP_MAX_JOINT_DELTA_PER_FRAME_RAD
        )
        self.arm.step_frames(frames(0.2))
        self.recorder.set_stage("grasp_validation_descend")
        self._move_capped(
            grasp_q, max_delta_per_frame=GRASP_MAX_JOINT_DELTA_PER_FRAME_RAD
        )
        self.arm.step_frames(frames(0.2))
        axis = self.grasp_axis()
        self.recorder.set_stage("grasp_validation_close")
        contacted = self.arm.close_until_contact(
            [body_name],
            min_pct=2.0,
            start_pct=40.0,
            squeeze_pct=GRASP_SQUEEZE_PCT,
            max_frames=frames(1.2),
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
        failure = acquisition_failure_reason(acquisition)
        closed_pct = float(
            (self.data.ctrl[self.arm.aids][5] - self.arm.lo[5])
            / (self.arm.hi[5] - self.arm.lo[5])
            * 100.0
        )
        if failure is None:
            self.recorder.begin_retention()
            lift_pad = self._pick_clearance(pick_fixed_pad)
            lift_q, _, _, _ = self._solve_reference_pose(
                lift_pad,
                pick_axis,
                grip_pct=closed_pct,
                start_q=self.arm.qpos(),
            )
            self.recorder.set_stage("grasp_validation_lift")
            self._move_capped(
                lift_q, max_delta_per_frame=GRASP_MAX_JOINT_DELTA_PER_FRAME_RAD
            )
            self.arm.step_frames(frames(0.2))
            if self.recorder.pre_release_loss:
                failure = "pre_release_loss"
        return {
            "success": failure is None and not self.recorder.unexpected_contacts,
            "failure_reason": failure,
            "above_residual_m": above_residual,
            "grasp_residual_m": grasp_residual,
            "axis_score": axis_score,
            "closed_gripper_pct": closed_pct,
            "acquisition": acquisition.__dict__,
            "pre_release_loss": self.recorder.pre_release_loss,
            "unexpected_contacts": list(self.recorder.unexpected_contacts),
        }

    def _home_open_q(self) -> np.ndarray:
        home = self.env.initial_qpos()
        home[5] = self.arm.grip_rad(OPEN_GRIPPER_PCT)
        return home

    def _joint_path_is_clear(self, start_q: np.ndarray, target_q: np.ndarray) -> bool:
        start = np.asarray(start_q, dtype=float)
        target = np.asarray(target_q, dtype=float)
        steps = max(
            2,
            math.ceil(
                float(np.max(np.abs(target - start))) / MAX_JOINT_DELTA_PER_FRAME_RAD
            ),
        )
        return all(
            not self._pose_has_unexpected_contact(
                (1.0 - alpha) * start + alpha * target,
                allow_active_piece=False,
            )
            for alpha in np.linspace(0.0, 1.0, steps + 1)
        )

    def _move_capped(
        self,
        target_q: np.ndarray,
        *,
        max_delta_per_frame: float = MAX_JOINT_DELTA_PER_FRAME_RAD,
        minimum_frames: int = MINIMUM_SEGMENT_FRAMES,
    ) -> int:
        """Move to ``target_q`` no faster than ``max_delta_per_frame`` per tick."""
        max_delta = float(
            np.max(
                np.abs(
                    self.data.ctrl[self.arm.aids] - np.asarray(target_q, dtype=float)
                )
            )
        )
        frames = _align_action_frames(
            max(minimum_frames, math.ceil(max_delta / max_delta_per_frame))
        )
        self.arm.move_ctrl(target_q, frames=frames)
        return frames

    def _return_home(
        self,
        *,
        close_before_home: bool = False,
    ) -> tuple[float, float, dict[str, int]]:
        home_q = self.env.initial_qpos()
        current = self.data.ctrl[self.arm.aids].copy()
        current[5] = (
            home_q[5] if close_before_home else self.arm.grip_rad(OPEN_GRIPPER_PCT)
        )
        self.recorder.set_stage(
            "return_close_before_home" if close_before_home else "return_open_hold"
        )
        self.arm.move_ctrl(current, frames=frames(0.24))
        home_target = home_q if close_before_home else self._home_open_q()
        self.recorder.set_stage("return_home_move")
        home_frames = self._move_capped(
            home_target,
            minimum_frames=RETURN_HOME_MINIMUM_FRAMES,
        )
        close_frames = 0
        if not close_before_home:
            self.recorder.set_stage("return_close_at_home")
            close_frames = frames(0.24)
            self.arm.move_ctrl(home_q, frames=close_frames)
        self.recorder.set_stage("return_settle")
        self.arm.step_frames(frames(0.4))
        return (
            float(np.max(np.abs(self.arm.qpos() - home_q))),
            float(np.max(np.abs(self.data.ctrl[self.arm.aids] - home_q))),
            {
                "prehome_gripper": 12,
                "home": home_frames,
                "close_at_home": close_frames,
                "settle": 20,
            },
        )

    def execute(self, candidate: ExpertCandidate) -> dict[str, Any]:
        body_name = self.env.instance.active_piece.name
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        initial_center = self.data.xpos[body].copy()
        grasp_point = initial_center + np.array([0.0, 0.0, 0.004])
        pick_axis = self._axis_from_degrees(candidate.grasp_angle_deg)
        place_axis_deg = candidate.place_angle_deg
        place_axis = self._axis_from_degrees(place_axis_deg)
        pick_pad_offset_m = candidate.pick_pad_offset_m
        pick_fixed_pad = grasp_point - pick_pad_offset_m * pick_axis
        pregrasp_q, above_residual, axis_score, _ = self._solve_reference_pose(
            self._pick_pregrasp(pick_fixed_pad),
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
        self._move_capped(
            pregrasp_q, max_delta_per_frame=GRASP_MAX_JOINT_DELTA_PER_FRAME_RAD
        )
        self.arm.step_frames(frames(0.2))
        self.recorder.set_stage("descend")
        self._move_capped(
            grasp_q, max_delta_per_frame=GRASP_MAX_JOINT_DELTA_PER_FRAME_RAD
        )
        self.arm.step_frames(frames(0.2))
        axis = self.grasp_axis()
        self.recorder.set_stage("close_gripper")
        contacted = self.arm.close_until_contact(
            [body_name],
            min_pct=2.0,
            start_pct=40.0,
            squeeze_pct=GRASP_SQUEEZE_PCT,
            max_frames=frames(1.2),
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
            self._move_capped(retreat_q)
            home_qpos_error, home_ctrl_error, return_frames = self._return_home()
            return {
                "success": False,
                "grasp_axis": candidate.name,
                "expert_candidate": candidate.to_dict(),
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
        lift_fixed_pad = self._pick_clearance(pick_fixed_pad)
        lift_q, _, _, _ = self._solve_reference_pose(
            lift_fixed_pad,
            pick_axis,
            grip_pct=closed_pct,
            start_q=self.arm.qpos(),
            maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
        )
        self.recorder.set_stage("lift")
        self._move_capped(
            lift_q, max_delta_per_frame=GRASP_MAX_JOINT_DELTA_PER_FRAME_RAD
        )
        self.arm.step_frames(frames(0.2))
        # Keep execution on the same nominal rotation target that candidate
        # planning validated.  Closing the gripper can shift the cube by a few
        # millimetres; using that shifted body centre here creates a new IK
        # target that was never checked.  The measured hold offset is applied
        # below, after rotation, to compensate the final placement instead.
        rotate_fixed_pad = self._pick_clearance(initial_center)
        rotate_fixed_pad -= NOMINAL_PLACE_CENTER_OFFSET_M * place_axis
        rotate_q, _, _, _ = self._solve_reference_pose(
            rotate_fixed_pad,
            place_axis,
            grip_pct=closed_pct,
            start_q=lift_q,
            maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
        )
        self.recorder.set_stage("rotate_at_clearance")
        self._move_capped(rotate_q)
        self.arm.step_frames(frames(0.1))
        held_center_offset = (
            self.data.xpos[body].copy() - self.data.geom_xpos[self.grasp_refs[0]].copy()
        )
        target_center = self._placement_target(place_axis_deg)
        place_fixed_pad = (
            target_center
            + np.array([0.0, 0.0, 0.004])
            - NOMINAL_PLACE_CENTER_OFFSET_M * place_axis
        )
        nominal_place_fixed_pad = place_fixed_pad.copy()
        place_fixed_pad[:2] = target_center[:2] - held_center_offset[:2]
        placement_compensation = place_fixed_pad - nominal_place_fixed_pad
        hover_fixed_pad = place_fixed_pad.copy()
        hover_fixed_pad[2] = CARRY_OBJECT_CENTER_Z_M + 0.004
        start_fixed_xy = rotate_fixed_pad[:2].copy()
        previous_q = rotate_q
        self.recorder.set_stage("carry")
        for alpha in np.linspace(0.2, 1.0, 5):
            waypoint = hover_fixed_pad.copy()
            waypoint[:2] = (1.0 - alpha) * start_fixed_xy + alpha * hover_fixed_pad[:2]
            waypoint_q, _, _, _ = self._solve_reference_pose(
                waypoint,
                place_axis,
                grip_pct=closed_pct,
                start_q=previous_q,
                maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
            )
            self._move_capped(waypoint_q)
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
        self._move_capped(drop_q)
        self.arm.step_frames(frames(0.2))

        release_gripper_pct = RELEASE_GRIPPER_PCT
        control = drop_q.copy()
        control[5] = self.arm.grip_rad(release_gripper_pct)
        self.recorder.end_retention()
        self.recorder.set_stage("release")
        self.arm.move_ctrl(control, frames=frames(0.28))
        self.arm.step_frames(frames(0.24))
        retreat_q, _, _, _ = self._solve_reference_pose(
            hover_fixed_pad,
            place_axis,
            grip_pct=release_gripper_pct,
            start_q=control,
            minimum_axis_score=0.0,
        )
        self.recorder.set_stage("retreat")
        self._move_capped(retreat_q)
        return_path = "direct"
        return_frames: dict[str, int] = {}
        home_q = self.env.initial_qpos()
        closed_retreat_q = retreat_q.copy()
        closed_retreat_q[5] = home_q[5]
        direct_return_is_clear = self._joint_path_is_clear(
            retreat_q, closed_retreat_q
        ) and self._joint_path_is_clear(closed_retreat_q, home_q)
        if not direct_return_is_clear:
            return_clearance_pad = hover_fixed_pad.copy()
            return_clearance_pad[2] = RETURN_CLEARANCE_FIXED_PAD_Z_M
            return_clearance_q, _, _, _ = self._solve_reference_pose(
                return_clearance_pad,
                place_axis,
                grip_pct=OPEN_GRIPPER_PCT,
                start_q=retreat_q,
                minimum_axis_score=0.0,
            )
            closed_clearance_q = return_clearance_q.copy()
            closed_clearance_q[5] = home_q[5]
            if not self._joint_path_is_clear(
                retreat_q, return_clearance_q
            ) or not self._joint_path_is_clear(closed_clearance_q, home_q):
                raise RuntimeError(
                    "neither direct nor vertical-clearance return is collision-free"
                )
            self.recorder.set_stage("return_vertical_clearance")
            return_frames["clearance"] = self._move_capped(
                return_clearance_q,
                minimum_frames=RETURN_CLEARANCE_MINIMUM_FRAMES,
            )
            return_path = "vertical_clearance"
        home_qpos_error, home_ctrl_error, home_frames = self._return_home(
            close_before_home=True
        )
        return_frames.update(home_frames)
        return_duration_s = (
            sum(return_frames.values()) / BASE_CONTROL_HZ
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
            "grasp_axis": candidate.name,
            "expert_candidate": candidate.to_dict(),
            "grasp_angle_deg": candidate.grasp_angle_deg,
            "place_pinch_axis_deg": place_axis_deg,
            "placement_target_m": target_center.tolist(),
            "held_center_offset_from_fixed_pad_m": held_center_offset.tolist(),
            "placement_compensation_m": placement_compensation.tolist(),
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
    candidate: ExpertCandidate,
    output_path: Path | None = None,
    save_individual_views: bool = False,
) -> dict[str, Any]:
    recorder = S2Recorder(
        env,
        output_path,
        save_individual_views=save_individual_views,
    )
    probe = TicTacToePickPlaceProbe(env, recorder)
    caught: Exception | None = None
    result: dict[str, Any]
    try:
        probe.initialize()
        result = probe.execute(candidate)
    except Exception as error:
        caught = error
        result = {
            "success": False,
            "grasp_axis": candidate.name,
            "error_stage": recorder.stage,
            "error": f"{type(error).__name__}: {error}",
        }
    video = recorder.close()
    result["diagnostics"] = video
    if caught is not None:
        result["exception"] = repr(caught)
    return result


__all__ = [
    "ExpertCandidate",
    "S2Recorder",
    "TicTacToePickPlaceProbe",
    "execute_pick_place",
    "grasp_axis_degrees",
    "grasp_precheck_axis_degrees",
    "pick_pad_offset_m",
]
