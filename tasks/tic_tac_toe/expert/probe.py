"""Direct single-cube pick/place probe for S2 reachability validation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio
import mujoco
import numpy as np

from tasks.assets.tic_tac_toe.model import CUBE_HALF_M
from tasks.common.arm import Arm, despike_joint_path, round_corner, smooth_joint_path
from tasks.common.cadence import BASE_CONTROL_HZ, CONTROL_TICKS_PER_SAMPLE, frames
from tasks.common.held_object import HELD_PENETRATION_TOLERANCE_M, HeldBlock
from tasks.common.motion_style import (
    STYLE_GRIPPER_TAIL_PROGRESS,
    STYLE_MIN_RELEASE_OPENING_RAD,
    STYLE_PRE_CLOSE_SHARE,
    MotionStyle,
    gripper_closing_path,
    gripper_ramp_path,
    jaw_plane_direction,
    object_pauses,
    oblique_direction,
    pause_before,
    pre_close_hold_s,
    release_rise_path,
    run_styled_chain,
    styled_move_frames,
    tilted_lift_offset,
    transport_arc_targets,
)
from tasks.common.scene_base import TaskCameraRenderer
from tasks.tic_tac_toe.environment import TicTacToeEnv
from tasks.tic_tac_toe.expert.quality import (
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PRE_RELEASE_LOSS_GAP_FRAMES,
    acquisition_failure_reason,
    observe_acquisition,
)
from tasks.tic_tac_toe.expert.style import TTT_MOTION_STYLE_SPEC, ttt_motion_style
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
# 夹持中的弧线节点：夹持轴得分只是 IK 质量要求，抬起 3.5 cm 处常落在 0.83–0.85。
TRANSPORT_MINIMUM_AXIS_SCORE = 0.80
NOMINAL_PLACE_CENTER_OFFSET_M = 0.016
# 对齐真机夹持时 leader 低于 follower 约 10 % 的挤压量，夹爪顶在扭矩上限。
GRASP_SQUEEZE_PCT = 10.0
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


# 运动风格的几何退回等级：采样倾角 → 一半 → 竖直（保留高度与开口）→ 只保留节奏。
STYLED_GEOMETRY_LEVELS = ("sampled", "half_tilt", "vertical", "timing_only")
STYLED_OPENING_MARGIN_M = 0.004
MAX_STYLED_OPEN_GRIPPER_PCT = 50.0
PLACE_ENTRY_HEIGHT_M = 0.040
LINE_ROUTE_STEP_M = 0.015
LINE_APPROACH_WEIGHT = 0.3
# 弧线搬运：合爪后先朝落点按采样倾角斜抬 1.5 cm（真机抬起前 3 cm 的倾角约 26°），不行再
# 竖直抬 1.5/3.5/6 cm；高度沿二次 Bezier 升到 carry 高度再降到落点上方 5/8 cm，接直线
# （或斜向）放下；不再先竖直抬到 carry 高度、平移、再下降。
ARC_LIFT_CLEARANCES_M = (0.015, 0.035, 0.060)
ARC_LOWER_RISES_M = (0.050, 0.080)
ARC_STEP_M = 0.035
# approach -> descend 拐角在关节空间用二次 Bezier 圆滑（tasks.common.arm.round_corner），
# 最后 4 cm 下探保持直线。
DESCEND_STRAIGHT_M = 0.040
# 风格化搬运的 pad 高度下限：带着的棋子底面高出棋盘上已放棋子顶面约 2 cm（路径另做碰撞检查）。
STYLED_MINIMUM_CARRY_PAD_Z_M = 0.075


def _align_action_frames(frames: int) -> int:
    """Round a control-tick budget up to the dataset sampling cadence."""
    every = CONTROL_TICKS_PER_SAMPLE
    return ((frames + every - 1) // every) * every


def _planar_frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal unit pinch axis and its left normal."""
    along = np.asarray(axis, dtype=float)[:2]
    along = along / np.linalg.norm(along)
    return along, np.array([-along[1], along[0]])


@dataclass(frozen=True)
class ExpertCandidate:
    name: str
    grasp_angle_deg: float
    place_angle_deg: float
    pick_pad_offset_m: float
    planning_score: float = 0.0
    planning_metrics: tuple[tuple[str, float], ...] = ()
    # "legacy"：固定节拍与竖直几何；其余等级使用逐 episode 运动风格（STYLED_GEOMETRY_LEVELS）。
    geometry_level: str = "legacy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "geometry_level": self.geometry_level,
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
            gravity_feedforward=True,
        )
        self.grasp_refs = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("fixed_jaw_box4", "moving_jaw_box2")
        )

    def initialize(self, candidate: ExpertCandidate | None = None) -> None:
        settle = frames(0.5)
        if candidate is not None and candidate.geometry_level != "legacy":
            style = ttt_motion_style(
                self.env.instance.state_id, self.env.instance.layout_seed
            )
            settle = _align_action_frames(frames(style.start_idle_s))
        self.arm.init_rest(settle=settle, pose=self.env.initial_qpos())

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
        approach: np.ndarray | None = None,
        approach_weight: float = 0.08,
    ) -> tuple[np.ndarray, float, float, float]:
        """Solve a near-vertical pose (or one pointing along ``approach``) for the
        physical pad reference."""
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
                    approach=(
                        np.array([0.0, 0.0, -1.0]) if approach is None else approach
                    ),
                    w_rot=approach_weight,
                )
                if roll is None:
                    roll, _ = self.arm.roll_for_axis(
                        pinch_axis,
                        q_arm,
                        signed=True,
                    )
                q_arm[4] = np.clip(roll, self.arm.lo[4], self.arm.hi[4])
                self.arm.set_rigid_qpos(q_arm)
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
            self.arm.set_rigid_qpos(solution)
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

    def _place_angle_grid(self) -> tuple[float, ...]:
        """Place pinch angles measured from the (possibly rotated) board axes."""
        board_yaw_deg = math.degrees(self.env.instance.board.yaw_rad)
        return tuple(
            round((angle + board_yaw_deg) % 180.0, 6)
            for angle in PLACE_PINCH_AXIS_DEGREES
        )

    def _placement_target(self, place_angle_deg: float | None = None) -> np.ndarray:
        cell = self.env.state["optimal_cell"]
        if place_angle_deg is not None:
            board_yaw_deg = math.degrees(self.env.instance.board.yaw_rad)
            place_angle_deg = round((place_angle_deg - board_yaw_deg) % 180.0, 6)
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
        held: HeldBlock | None = None,
    ) -> bool:
        """Robot/environment contact at rigid ``q``; with ``held`` the active piece rides
        in the gripper and any contact between it and the environment also counts."""
        saved = (self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy())
        robot_bodies = _robot_body_ids(self.model)
        active_body = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            self.env.instance.active_piece.name,
        )
        try:
            self.arm.set_rigid_qpos(q)
            self.data.qvel[:] = 0.0
            if held is not None:
                held.place(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            for contact in self.data.contact:
                body1 = int(self.model.geom_bodyid[int(contact.geom1)])
                body2 = int(self.model.geom_bodyid[int(contact.geom2)])
                if held is not None and active_body in {body1, body2}:
                    other = body2 if body1 == active_body else body1
                    # 抓取位姿下物块本来就贴着桌面，只算真正的穿透。
                    if (
                        other not in robot_bodies
                        and contact.dist < -HELD_PENETRATION_TOLERANCE_M
                    ):
                        return True
                    continue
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

    def _encoder_pad_offset(
        self,
        pad: np.ndarray,
        pinch_axis: np.ndarray,
        *,
        grip_pct: float,
        start_q: np.ndarray,
        fallback: float,
    ) -> float:
        """Height of the encoder-frame TCP (``Arm.encoder_tcp``) above the fixed pad
        at the pose holding ``pad``; ``fallback`` when the pose is not solvable."""
        try:
            q, _, _, _ = self._solve_reference_pose(
                pad,
                pinch_axis,
                grip_pct=grip_pct,
                start_q=start_q,
                maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
            )
        except RuntimeError:
            return fallback
        return float(self.arm.encoder_tcp(q)[2] - pad[2])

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
        for angle_deg in self._place_angle_grid():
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
            start_q=self.arm.pose_qpos(),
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
            (self.arm.target[5] - self.arm.lo[5])
            / (self.arm.hi[5] - self.arm.lo[5])
            * 100.0
        )
        if failure is None:
            self.recorder.begin_retention()
            self.arm.hold_payload(self.env.instance.active_piece.name)
            lift_pad = self._pick_clearance(pick_fixed_pad)
            lift_q, _, _, _ = self._solve_reference_pose(
                lift_pad,
                pick_axis,
                grip_pct=closed_pct,
                start_q=self.arm.pose_qpos(),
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

    def _joint_path_is_clear(
        self,
        start_q: np.ndarray,
        target_q: np.ndarray,
        *,
        held: HeldBlock | None = None,
        allow_active_piece: bool | None = None,
    ) -> bool:
        """No unexpected contact along the joint line; the active piece may touch the
        robot when held (default) or when ``allow_active_piece``."""
        if allow_active_piece is None:
            allow_active_piece = held is not None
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
                allow_active_piece=allow_active_piece,
                held=held,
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
            np.max(np.abs(self.arm.target - np.asarray(target_q, dtype=float)))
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
        current = self.arm.target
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
            float(np.max(np.abs(self.arm.target - home_q))),
            {
                "prehome_gripper": 12,
                "home": home_frames,
                "close_at_home": close_frames,
                "settle": 20,
            },
        )

    def _styled_move(
        self, family: str, path: list[np.ndarray], style: MotionStyle
    ) -> int:
        move_frames, profile = styled_move_frames(
            self.arm, family, [self.arm.target, *path], style
        )
        move_frames = _align_action_frames(move_frames)
        self.arm.move_path(path, move_frames, profile)
        return move_frames

    def _styled_chain(
        self,
        moves: list[tuple[str, list[np.ndarray], str]],
        style: MotionStyle,
        pauses: dict[str, float],
        *,
        held: HeldBlock | None = None,
        release_q: np.ndarray | None = None,
    ) -> dict[str, int]:
        """Run ``(family, path, recorder stage)`` moves as overlapping submovements
        (``run_styled_chain``); returns the move frames per family (an upper bound with
        the overlap).

        Corner blends are checked like the planned paths: approach and descend without
        the piece in hand, lift and lower with the ``held`` piece, the moves after the
        release with the piece left where the gripper at ``release_q`` lets it go.
        """

        def enter(_previous: str | None, family: str, stage: str, frames: int) -> None:
            if family == "release":
                self.recorder.end_retention()
                # 棋子重量在松爪过程中转给棋盘：负载补偿随松爪线性退到 0。
                self.arm.hold_payload(None, fade_frames=frames)
            self.recorder.set_stage(stage)

        def edge_is_clear(family: str, start: np.ndarray, goal: np.ndarray) -> bool:
            if family in ("approach", "descend"):
                return self._joint_path_is_clear(start, goal)
            if family in ("lift", "lower"):
                return held is not None and self._joint_path_is_clear(
                    start, goal, held=held
                )
            if held is not None and release_q is not None:
                with held.released_at(self.arm, release_q):
                    return self._joint_path_is_clear(
                        start, goal, allow_active_piece=family == "release"
                    )
            if family in ("return_home", "post_release_close"):
                return self._joint_path_is_clear(start, goal)
            return False

        return run_styled_chain(self.arm, moves, style, pauses, enter, edge_is_clear)

    def _pause(self, family: str, pauses: dict[str, float]) -> None:
        self.arm.hold_frames(
            _align_action_frames(round(pause_before(family, pauses) * BASE_CONTROL_HZ))
        )

    def _line_nodes(
        self,
        start_pad: np.ndarray,
        goal_pad: np.ndarray,
        axis: np.ndarray,
        *,
        grip_pct: float,
        start_q: np.ndarray,
    ) -> list[np.ndarray]:
        """IK nodes every 1.5 cm on a straight fixed-pad line (goal included)."""
        distance = float(np.linalg.norm(goal_pad - start_pad))
        segments = max(1, math.ceil(distance / LINE_ROUTE_STEP_M))
        nodes, seed = [], start_q
        for index in range(1, segments + 1):
            alpha = index / segments
            seed, _, _, _ = self._solve_reference_pose(
                (1.0 - alpha) * start_pad + alpha * goal_pad,
                axis,
                grip_pct=grip_pct,
                start_q=seed,
                maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
            )
            nodes.append(seed)
        # 腕部到限位、竖直接近不可达时，IK 的冗余方向会让逐点续接的节点在肩/肘/腕之间
        # 来回分配（关节路径折返）；中间节点改为以关节插值为初值、接近方向取两端实际
        # 方向的插值重解，留在同一族解上。
        start = np.asarray(start_q, dtype=float)
        start[5] = nodes[-1][5]
        start_approach = self._approach_at(start)
        goal_approach = self._approach_at(nodes[-1])
        for index in range(1, segments):
            alpha = index / segments
            approach = (1.0 - alpha) * start_approach + alpha * goal_approach
            nodes[index - 1], _, _, _ = self._solve_reference_pose(
                (1.0 - alpha) * start_pad + alpha * goal_pad,
                axis,
                grip_pct=grip_pct,
                start_q=start + alpha * (nodes[-1] - start),
                maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
                approach=approach / np.linalg.norm(approach),
                approach_weight=LINE_APPROACH_WEIGHT,
            )
        return nodes

    def _approach_at(self, q: np.ndarray) -> np.ndarray:
        saved = (self.data.qpos.copy(), self.data.qvel.copy())
        try:
            self.arm.set_rigid_qpos(q)
            mujoco.mj_kinematics(self.model, self.data)
            return (
                np.asarray(self.data.site_xmat[self.arm.tcp]).reshape(3, 3)
                @ self.arm.approach_axis_local()
            )
        finally:
            self.data.qpos[:], self.data.qvel[:] = saved
            mujoco.mj_forward(self.model, self.data)

    def _minimum_open_pct(self, pad_offset_m: float) -> float | None:
        """Smallest opening that clears the piece by ``STYLED_OPENING_MARGIN_M``."""
        for pct in np.arange(10.0, MAX_STYLED_OPEN_GRIPPER_PCT + 0.5, 1.0):
            if (
                self.arm.pad_span_m(float(pct)) - 2.0 * pad_offset_m
                >= STYLED_OPENING_MARGIN_M
            ):
                return float(pct)
        return None

    def _styled_open_pct(self, style: MotionStyle, needed_pct: float | None) -> float:
        """Sampled opening, at least ``needed_pct`` (``_minimum_open_pct``)."""
        lo, hi = self.arm.lo[5], self.arm.hi[5]
        preferred = 100.0 * (style.open_gripper_rad - lo) / (hi - lo)
        if needed_pct is None:
            return 40.0
        return float(
            np.clip(max(preferred, needed_pct), 0.0, MAX_STYLED_OPEN_GRIPPER_PCT)
        )

    def _rounded_approach(
        self,
        start_q: np.ndarray,
        pregrasp_q: np.ndarray,
        descend_path: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """(approach, descend) paths with the pregrasp corner rounded, keeping the last
        ``DESCEND_STRAIGHT_M`` of the descent on the checked straight line."""
        nodes = [np.asarray(q, dtype=float) for q in (pregrasp_q, *descend_path)]
        grasp_tcp = self.arm.rigid_tcp(nodes[-1][:5])

        def remaining(q: np.ndarray) -> float:
            return float(np.linalg.norm(self.arm.rigid_tcp(q[:5]) - grasp_tcp))

        if remaining(nodes[0]) <= DESCEND_STRAIGHT_M + 0.005:
            return None
        for index in range(1, len(nodes)):
            if remaining(nodes[index]) > DESCEND_STRAIGHT_M:
                continue
            first, second = nodes[index - 1], nodes[index]
            low, high = 0.0, 1.0
            for _ in range(20):
                middle = 0.5 * (low + high)
                if (
                    remaining((1.0 - middle) * first + middle * second)
                    > DESCEND_STRAIGHT_M
                ):
                    low = middle
                else:
                    high = middle
            join_q = (1.0 - low) * first + low * second
            curve = round_corner(start_q, nodes[0], join_q, self._joint_path_is_clear)
            if curve is None:
                return None
            middle = len(curve) // 2
            return list(curve[: middle + 1]), [
                *curve[middle + 1 :],
                join_q,
                *nodes[index:],
            ]
        return None

    def _arc_transport(
        self,
        *,
        held: HeldBlock,
        pick_pad: np.ndarray,
        pick_axis: np.ndarray,
        drop_pad: np.ndarray,
        entry_pad: np.ndarray,
        place_axis: np.ndarray,
        peak_z: float,
        closed_pct: float,
        lift_tilt_rad: float = 0.0,
    ) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, float]] | None:
        """(carry, lower) paths of a collision-checked arc transport: the lift tilted
        toward the drop first, then vertical with the lowest lift first.

        The pad height follows a quadratic Bezier peaking at ``peak_z`` while xy and the
        pinch-axis yaw follow ``arc_ease`` (``transport_arc_targets``: the arc leaves
        along the lift and arrives from above); the lower keeps the vertical or oblique entry direction
        of the box path over its last ``ARC_LOWER_RISES_M``.  IK nodes are smoothed
        (Laplacian, then turn-back spikes) when the result stays collision-free.
        """
        start_q = self.arm.pose_qpos()
        entry_direction = np.asarray(entry_pad, dtype=float) - drop_pad
        if entry_direction[2] < 1e-6:
            entry_direction = np.array([0.0, 0.0, 1.0])
        entry_direction /= entry_direction[2]
        yaw_start = math.atan2(float(pick_axis[1]), float(pick_axis[0]))
        yaw_delta = math.remainder(
            math.atan2(float(place_axis[1]), float(place_axis[0])) - yaw_start,
            2.0 * math.pi,
        )
        lifts = [(clearance, 0.0) for clearance in ARC_LIFT_CLEARANCES_M]
        if lift_tilt_rad > 0.0:
            lifts.insert(0, (ARC_LIFT_CLEARANCES_M[0], lift_tilt_rad))
        for lift_clearance, tilt in lifts:
            lift_pad = pick_pad + tilted_lift_offset(
                tilt, lift_clearance, drop_pad - pick_pad
            )
            try:
                lift_q, _, _, _ = self._solve_reference_pose(
                    lift_pad,
                    pick_axis,
                    grip_pct=closed_pct,
                    start_q=start_q,
                    maximum_residual_m=0.008,
                    minimum_axis_score=TRANSPORT_MINIMUM_AXIS_SCORE,
                )
            except RuntimeError:
                continue
            if not self._joint_path_is_clear(start_q, lift_q, held=held):
                continue
            for rise in ARC_LOWER_RISES_M:
                rise = min(rise, peak_z - float(drop_pad[2]) - 0.005)
                if rise < 0.03:
                    continue
                end_pad = drop_pad + rise * entry_direction
                carry, seed = [lift_q], lift_q
                try:
                    for target, yaw in transport_arc_targets(
                        lift_pad,
                        end_pad,
                        peak_z,
                        tilt_rad=tilt,
                        step_m=ARC_STEP_M,
                        yaw_start=yaw_start,
                        yaw_delta=yaw_delta,
                    ):
                        seed, _, _, _ = self._solve_reference_pose(
                            target,
                            self._axis_from_degrees(math.degrees(yaw)),
                            grip_pct=closed_pct,
                            start_q=seed,
                            maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
                            minimum_axis_score=TRANSPORT_MINIMUM_AXIS_SCORE,
                        )
                        carry.append(seed)
                    lower = self._line_nodes(
                        end_pad, drop_pad, place_axis, grip_pct=closed_pct, start_q=seed
                    )[:-1]
                    drop_q, _, _, _ = self._solve_reference_pose(
                        drop_pad,
                        place_axis,
                        grip_pct=closed_pct,
                        start_q=lower[-1] if lower else seed,
                    )
                except RuntimeError:
                    continue
                lower.append(drop_q)
                for smoothed in (smooth_joint_path(carry), carry):
                    # despike may move the lift node too: the grasp -> lift edge is
                    # re-checked with the rest.
                    path = despike_joint_path([start_q, *smoothed, *lower])
                    route = path[1 : 1 + len(carry)], path[1 + len(carry) :]
                    if all(
                        self._joint_path_is_clear(first, second, held=held)
                        for first, second in itertools.pairwise(path)
                    ):
                        return (
                            *route,
                            {
                                "lift_clearance_m": lift_clearance,
                                "lift_tilt_rad": tilt,
                                "lower_rise_m": rise,
                            },
                        )
        return None

    def execute(self, candidate: ExpertCandidate) -> dict[str, Any]:
        if candidate.geometry_level != "legacy":
            return self._execute_styled(candidate)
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
            start_q=self.arm.pose_qpos(),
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
        self.arm.hold_payload(body_name)
        closed_pct = float(
            (self.arm.target[5] - self.arm.lo[5])
            / (self.arm.hi[5] - self.arm.lo[5])
            * 100.0
        )
        lift_fixed_pad = self._pick_clearance(pick_fixed_pad)
        lift_q, _, _, _ = self._solve_reference_pose(
            lift_fixed_pad,
            pick_axis,
            grip_pct=closed_pct,
            start_q=self.arm.pose_qpos(),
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
        self.arm.hold_payload(None)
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
        return_duration_s = sum(return_frames.values()) / BASE_CONTROL_HZ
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

    def _execute_styled(self, candidate: ExpertCandidate) -> dict[str, Any]:
        """Human-like timing and geometry (``tasks.common.motion_style``) for one candidate.

        Same pick / rotate / place targets as the legacy path.  The level scales the
        sampled geometry: ``sampled`` and ``half_tilt`` tilt the last approach and the
        entry onto the cell, ``vertical`` keeps the sampled heights and opening,
        ``timing_only`` keeps the legacy geometry.
        """
        level = candidate.geometry_level
        if level not in STYLED_GEOMETRY_LEVELS:
            raise ValueError(f"unknown geometry level {level!r}")
        style = ttt_motion_style(
            self.env.instance.state_id, self.env.instance.layout_seed
        )
        pauses = object_pauses(TTT_MOTION_STYLE_SPEC, style, 0)
        tilt_scale = {"sampled": 1.0, "half_tilt": 0.5}.get(level, 0.0)
        shaped = level != "timing_only"
        body_name = self.env.instance.active_piece.name
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        initial_center = self.data.xpos[body].copy()
        grasp_point = initial_center + np.array([0.0, 0.0, 0.004])
        pick_axis = self._axis_from_degrees(candidate.grasp_angle_deg)
        place_axis_deg = candidate.place_angle_deg
        place_axis = self._axis_from_degrees(place_axis_deg)
        pick_fixed_pad = grasp_point - candidate.pick_pad_offset_m * pick_axis
        needed_pct = self._minimum_open_pct(candidate.pick_pad_offset_m)
        open_pct = self._styled_open_pct(style, needed_pct) if shaped else 40.0
        base_xy = self.data.xpos[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        ][:2]

        pregrasp_pad = self._pick_pregrasp(pick_fixed_pad)
        height = float(pregrasp_pad[2] - pick_fixed_pad[2])
        if tilt_scale > 0.0:
            # 只在夹爪张合平面内斜向下探。
            direction = jaw_plane_direction(
                tilt_scale * style.approach_tilt_rad,
                style.approach_azimuth_rad,
                pick_fixed_pad[:2] - base_xy,
                pick_axis,
            )
            pregrasp_pad = pick_fixed_pad - height / -direction[2] * direction
        pregrasp_q, above_residual, axis_score, _ = self._solve_reference_pose(
            pregrasp_pad, pick_axis, grip_pct=open_pct, start_q=self.arm.pose_qpos()
        )
        descend_path = self._line_nodes(
            pregrasp_pad,
            pick_fixed_pad,
            pick_axis,
            grip_pct=open_pct,
            start_q=pregrasp_q,
        )
        grasp_q, grasp_residual, _, _ = self._solve_reference_pose(
            pick_fixed_pad, pick_axis, grip_pct=open_pct, start_q=descend_path[-1]
        )
        descend_path[-1] = grasp_q
        descend_path = despike_joint_path([pregrasp_q, *descend_path])[1:]
        approach_path = [pregrasp_q]
        rounded = self._rounded_approach(self.arm.target, pregrasp_q, descend_path)
        if rounded is not None:
            approach_path, descend_path = rounded
        if (
            shaped
            and needed_pct is not None
            and needed_pct < open_pct
            and pre_close_hold_s(pauses) == 0.0
        ):
            # 采样到合爪前犹豫时不预收（到位、停住、再合爪）。下探末段夹爪略微预收（向刚好避开棋子的开口收 1/4），到位时夹爪已在合。
            descend_path = gripper_ramp_path(
                approach_path[-1],
                descend_path,
                STYLE_GRIPPER_TAIL_PROGRESS,
                self.arm.grip_rad(
                    open_pct - STYLE_PRE_CLOSE_SHARE * (open_pct - needed_pct)
                ),
                settle=True,
            )
        self._styled_chain(
            [
                ("approach", approach_path, "approach_above"),
                ("descend", descend_path, "descend"),
            ],
            style,
            pauses,
        )
        # 到位即合爪，按采样概率另停一下。
        self.arm.hold_frames(
            _align_action_frames(round(pre_close_hold_s(pauses) * BASE_CONTROL_HZ))
        )
        axis = self.grasp_axis()
        self.recorder.set_stage("close_gripper")
        contacted = self.arm.close_until_contact(
            [body_name],
            min_pct=2.0,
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
                "motion_style": style.to_dict(),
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
        self.arm.hold_payload(body_name)
        closed_pct = float(
            (self.arm.target[5] - self.arm.lo[5])
            / (self.arm.hi[5] - self.arm.lo[5])
            * 100.0
        )
        carry_pad_z = CARRY_OBJECT_CENTER_Z_M + 0.004
        target_center = self._placement_target(place_axis_deg)
        if shaped:
            # 搬运峰高与松爪高度的真机统计是记录关节角（编码器）FK 的 gripperframe 高度，相对
            # 抓取时。连杆在编码器之后下垂（伸远、带负载时更多），所以这里按编码器 FK 定高度：
            # 按物理 pad 高度定时 S3 峰高多 2 cm、松爪高度多 2.4 cm，棋子从约 5 cm 高处落下。
            grasp_encoder_z = float(self.arm.rigid_tcp(self.arm.qpos())[2])
            grasp_offset = grasp_encoder_z - float(pick_fixed_pad[2])
            carry_probe = self._pick_clearance(pick_fixed_pad)
            place_probe = target_center - NOMINAL_PLACE_CENTER_OFFSET_M * place_axis
            place_probe[2] = carry_probe[2]
            carry_offset = 0.5 * (
                self._encoder_pad_offset(
                    carry_probe,
                    pick_axis,
                    grip_pct=closed_pct,
                    start_q=self.arm.pose_qpos(),
                    fallback=grasp_offset,
                )
                + self._encoder_pad_offset(
                    place_probe,
                    place_axis,
                    grip_pct=closed_pct,
                    start_q=self.arm.pose_qpos(),
                    fallback=grasp_offset,
                )
            )
            carry_pad_z = float(
                np.clip(
                    grasp_encoder_z + style.carry_rise_m - carry_offset,
                    STYLED_MINIMUM_CARRY_PAD_Z_M,
                    0.17,
                )
            )
        # 抓取时测得的物块相对夹爪偏移，与 legacy 一样用于放置补偿。这里在抬起前、夹爪仍在
        # 抓取角时测，按夹持轴坐标转到放置角（不转时抓放角差 150° 落点偏 3 cm，格内余量 1.1 cm）。
        measured = (
            self.data.xpos[body].copy() - self.data.geom_xpos[self.grasp_refs[0]].copy()
        )
        along, across = _planar_frame(self.grasp_axis())
        place_along, place_across = _planar_frame(place_axis)
        held_center_offset = measured.copy()
        held_center_offset[:2] = (measured[:2] @ along) * place_along + (
            measured[:2] @ across
        ) * place_across
        place_fixed_pad = (
            target_center
            + np.array([0.0, 0.0, 0.004])
            - NOMINAL_PLACE_CENTER_OFFSET_M * place_axis
        )
        nominal_place_fixed_pad = place_fixed_pad.copy()
        place_fixed_pad[:2] = target_center[:2] - held_center_offset[:2]
        placement_compensation = place_fixed_pad - nominal_place_fixed_pad
        drop_fixed_pad = place_fixed_pad.copy()
        drop_fixed_pad[2] = RELEASE_OBJECT_CENTER_Z_M + 0.004
        if shaped:
            release_probe = drop_fixed_pad.copy()
            release_probe[2] = float(initial_center[2]) + style.release_rise_m + 0.004
            release_pad_z = (
                grasp_encoder_z
                + style.release_rise_m
                - self._encoder_pad_offset(
                    release_probe,
                    place_axis,
                    grip_pct=closed_pct,
                    start_q=self.arm.pose_qpos(),
                    fallback=grasp_offset,
                )
            )
            drop_fixed_pad[2] = max(
                drop_fixed_pad[2], min(release_pad_z, carry_pad_z - 0.026)
            )
        entry_fixed_pad = drop_fixed_pad.copy()
        if tilt_scale > 0.0:
            rise = min(PLACE_ENTRY_HEIGHT_M, carry_pad_z - drop_fixed_pad[2] - 0.01)
            if rise > 0.01:
                tilt = tilt_scale * style.place_tilt_rad
                direction = oblique_direction(
                    tilt, style.place_azimuth_rad, drop_fixed_pad[:2] - base_xy
                )
                entry_fixed_pad = drop_fixed_pad - rise / math.cos(tilt) * direction
        hover_fixed_pad = entry_fixed_pad.copy()
        hover_fixed_pad[2] = carry_pad_z
        # 抓取后测得的棋子—夹爪关系：弧线规划与链式运动的圆角检查都按它带着棋子。
        held = HeldBlock.at_pose(
            self.arm,
            body_name,
            self.arm.pose_qpos(),
            self.data.xpos[body],
            self.data.xquat[body],
        )

        def box_transport() -> tuple[list[np.ndarray], list[np.ndarray]]:
            """Vertical lift, level carry to the hover, then the (oblique) entry."""
            lift_fixed_pad = self._pick_clearance(pick_fixed_pad)
            lift_fixed_pad[2] = carry_pad_z
            lift_q, _, _, _ = self._solve_reference_pose(
                lift_fixed_pad,
                pick_axis,
                grip_pct=closed_pct,
                start_q=self.arm.pose_qpos(),
                maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
            )
            rotate_fixed_pad = self._pick_clearance(initial_center)
            rotate_fixed_pad[2] = carry_pad_z
            rotate_fixed_pad -= NOMINAL_PLACE_CENTER_OFFSET_M * place_axis
            rotate_q, _, _, _ = self._solve_reference_pose(
                rotate_fixed_pad,
                place_axis,
                grip_pct=closed_pct,
                start_q=lift_q,
                maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
            )
            carry = [lift_q, rotate_q]
            previous_q = rotate_q
            start_xy = rotate_fixed_pad[:2].copy()
            for alpha in np.linspace(0.2, 1.0, 5):
                waypoint = hover_fixed_pad.copy()
                waypoint[:2] = (1.0 - alpha) * start_xy + alpha * hover_fixed_pad[:2]
                previous_q, _, _, _ = self._solve_reference_pose(
                    waypoint,
                    place_axis,
                    grip_pct=closed_pct,
                    start_q=previous_q,
                    maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
                )
                carry.append(previous_q)
            lower = []
            if np.linalg.norm(entry_fixed_pad - drop_fixed_pad) > 1e-6:
                entry_q, _, _, _ = self._solve_reference_pose(
                    entry_fixed_pad,
                    place_axis,
                    grip_pct=closed_pct,
                    start_q=previous_q,
                    maximum_residual_m=TRANSPORT_MAXIMUM_RESIDUAL_M,
                )
                lower.append(entry_q)
                lower += self._line_nodes(
                    entry_fixed_pad,
                    drop_fixed_pad,
                    place_axis,
                    grip_pct=closed_pct,
                    start_q=entry_q,
                )[:-1]
            return carry, lower

        # 先试弧线；box 路径只在弧线不可行时才求解（它的悬停点在搬运高度、斜入点外侧，
        # 伸远时 IK 超差会把整个候选否掉，回退到 half_tilt / vertical）。
        arc = None
        if shaped and not self._near_base_pick():
            arc = self._arc_transport(
                held=held,
                pick_pad=pick_fixed_pad,
                pick_axis=pick_axis,
                drop_pad=drop_fixed_pad,
                entry_pad=entry_fixed_pad,
                place_axis=place_axis,
                peak_z=carry_pad_z,
                closed_pct=closed_pct,
                lift_tilt_rad=style.lift_tilt_rad,
            )
        transport_detail: dict[str, float] = {}
        if arc is not None:
            carry_path, lower_path, transport_detail = arc
            transport_path = "arc"
            drop_q = lower_path[-1]
            _, lower_residual, _, _ = self._solve_reference_pose(
                drop_fixed_pad, place_axis, grip_pct=closed_pct, start_q=drop_q
            )
        else:
            carry_path, lower_path = box_transport()
            transport_path = "box"
            drop_q, lower_residual, _, _ = self._solve_reference_pose(
                drop_fixed_pad,
                place_axis,
                grip_pct=closed_pct,
                start_q=lower_path[-1] if lower_path else carry_path[-1],
            )
            lower_path.append(drop_q)

        release_gripper_pct = RELEASE_GRIPPER_PCT
        if shaped:
            # 增量按真机口径从持握指令角算起，实际夹爪至少再张开
            # STYLE_MIN_RELEASE_OPENING_RAD（挤压后指令角比实际角低 10–15°）。
            lo, hi = self.arm.lo[5], self.arm.hi[5]
            opened = max(
                self.arm.grip_rad(closed_pct) + style.release_open_delta_rad,
                float(self.arm.qpos()[5]) + STYLE_MIN_RELEASE_OPENING_RAD,
            )
            release_gripper_pct = float(
                np.clip(100.0 * (opened - lo) / (hi - lo), 0.0, OPEN_GRIPPER_PCT)
            )
        control = drop_q.copy()
        control[5] = self.arm.grip_rad(release_gripper_pct)
        retreat_q, _, _, _ = self._solve_reference_pose(
            hover_fixed_pad,
            place_axis,
            grip_pct=release_gripper_pct,
            start_q=control,
            minimum_axis_score=0.0,
        )
        # 松爪与放下末段重叠：带 5 mm 上抬的释放并进链式运动（release_rise_path）。
        release_path = release_rise_path(
            self.arm,
            control,
            retreat_q,
            float(control[5]),
            float(self.arm.target[5]),
            float(self.arm.qpos()[5]),
        )
        return_path = "direct"
        return_frames: dict[str, int] = {}
        home_q = self.env.initial_qpos()
        closed_retreat_q = retreat_q.copy()
        closed_retreat_q[5] = home_q[5]
        route = [home_q]
        # retreat 与回 home 连成一次运动，夹爪在回 home 途中快速闭合（不原地停下合爪）。
        home_path = gripper_closing_path(retreat_q, route)
        chained_home = all(
            self._joint_path_is_clear(first, second)
            for first, second in itertools.pairwise([retreat_q, *home_path])
        )
        # 搬运、放下、松爪与 retreat 连续执行（释放后不从静止重新起步）；采样的 retreat
        # 停顿把链在释放后断开。进入 retreat 时卸掉持握负载补偿。
        place_moves = [
            ("lift", carry_path, "lift"),
            ("lower", lower_path, "lower"),
            ("release", release_path, "release"),
        ]
        return_moves = [("retreat", [retreat_q], "retreat")]
        if chained_home:
            return_path = "chained"
            return_moves.append(("return_home", home_path, "return_home_move"))
        self._pause("lift", pauses)
        if pause_before("retreat", pauses) > 0.0:
            self._styled_chain(place_moves, style, pauses, held=held, release_q=control)
            self.arm.hold_payload(None)
            self._pause("retreat", pauses)
            place_moves = []
        chain_frames = self._styled_chain(
            [*place_moves, *return_moves], style, pauses, held=held, release_q=control
        )
        # 只计 retreat 与回 home：没有采样 retreat 停顿时搬运、放下与松爪也在这条链里。
        return_frames["retreat_home"] = chain_frames.get(
            "retreat", 0
        ) + chain_frames.get("return_home", 0)
        if not chained_home and not (
            self._joint_path_is_clear(retreat_q, closed_retreat_q)
            and self._joint_path_is_clear(closed_retreat_q, home_q)
        ):
            return_clearance_pad = hover_fixed_pad.copy()
            return_clearance_pad[2] = max(RETURN_CLEARANCE_FIXED_PAD_Z_M, carry_pad_z)
            return_clearance_q, _, _, _ = self._solve_reference_pose(
                return_clearance_pad,
                place_axis,
                grip_pct=release_gripper_pct,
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
            return_frames["clearance"] = self._styled_move(
                "retreat", [return_clearance_q], style
            )
            return_path = "vertical_clearance"
            closed_retreat_q = closed_clearance_q
        if not chained_home:
            self.recorder.set_stage("return_close_before_home")
            return_frames["prehome_gripper"] = self._styled_move(
                "post_release_close", [closed_retreat_q], style
            )
            self.recorder.set_stage("return_home_move")
            return_frames["home"] = self._styled_move("return_home", route, style)
        self.recorder.set_stage("return_settle")
        return_frames["settle"] = _align_action_frames(frames(style.end_idle_s))
        self.arm.hold_frames(return_frames["settle"])
        home_qpos_error = float(np.max(np.abs(self.arm.qpos() - home_q)))
        home_ctrl_error = float(np.max(np.abs(self.arm.target - home_q)))
        final_evaluation = self.env.evaluate()
        success = bool(
            not self.recorder.pre_release_loss
            and not self.recorder.unexpected_contacts
            and home_qpos_error <= 0.020
            and home_ctrl_error <= 1e-9
            and final_evaluation["task_success"]
        )
        return {
            "success": success,
            "grasp_axis": candidate.name,
            "expert_candidate": candidate.to_dict(),
            "motion_style": style.to_dict(),
            "geometry": {
                "open_gripper_pct": open_pct,
                "carry_fixed_pad_z_m": carry_pad_z,
                "drop_fixed_pad_z_m": float(drop_fixed_pad[2]),
                "release_gripper_pct": release_gripper_pct,
                "transport_path": transport_path,
                **transport_detail,
            },
            "grasp_angle_deg": candidate.grasp_angle_deg,
            "place_pinch_axis_deg": place_axis_deg,
            "placement_target_m": target_center.tolist(),
            "held_center_offset_from_fixed_pad_m": held_center_offset.tolist(),
            "placement_compensation_m": placement_compensation.tolist(),
            "return_path": return_path,
            "return_segment_frames": return_frames,
            "return_duration_s": sum(return_frames.values()) / BASE_CONTROL_HZ,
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
        probe.initialize(candidate)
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
