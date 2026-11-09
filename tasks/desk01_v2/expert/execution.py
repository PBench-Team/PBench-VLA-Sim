"""Execute a collision-checked DESK01 v2 plan through MuJoCo joint controls."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from tasks.common.arm import Arm
from tasks.common.cadence import (
    ACTION_HOLD_CONTROL_TICKS,
    BASE_CONTROL_HZ,
    CONTROL_TICKS_PER_SAMPLE,
    frames,
)
from tasks.common.held_object import HeldBlock
from tasks.common.motion_style import (
    STYLE_CHAINED_FAMILIES,
    STYLE_GRIPPER_TAIL_PROGRESS,
    STYLE_MIN_RELEASE_OPENING_RAD,
    STYLE_PRE_CLOSE_SHARE,
    MotionStyle,
    gripper_closing_path,
    gripper_ramp_path,
    object_pauses,
    pause_before,
    pre_close_hold_s,
    release_rise_path,
    run_styled_chain,
    styled_move_frames,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01_v2.expert.models import EpisodePlan, JointWaypoint
from tasks.desk01_v2.expert.planner import PLANNING_TIERS, KinematicCollisionChecker
from tasks.desk01_v2.expert.quality import (
    MAXIMUM_GRIPPER_PENETRATION_M,
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PreReleaseContactTracker,
    acquisition_failure_reason,
    intended_pad_geoms,
    observe_acquisition,
)
from tasks.desk01_v2.expert.style import DESK_MOTION_STYLE_SPEC

MAX_PRE_RELEASE_XY_ERROR_M = 0.020
UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M = 2e-5


def _align_action_frames(frames: int) -> int:
    """Round a control-tick budget up to the dataset sampling cadence."""
    every = CONTROL_TICKS_PER_SAMPLE
    return ((frames + every - 1) // every) * every


# 风格化执行：下探末段夹爪已在预收，到位后不等收敛直接合爪；按采样概率另停一下
# （真机 descend 段停顿占 28 %，都在离物块 3 cm 以内）。
STYLED_PRE_CLOSE_HOLD_FRAMES = 0


@dataclass(frozen=True)
class ExecutionConfig:
    """Conservative 30 Hz control; joint limits are 1 rad/s (0.5 near grasps)."""

    max_joint_delta_per_frame_rad: float = 1.0 / BASE_CONTROL_HZ
    grasp_max_joint_delta_per_frame_rad: float = 0.5 / BASE_CONTROL_HZ
    carry_max_joint_delta_per_frame_rad: float = 1.0 / BASE_CONTROL_HZ
    minimum_segment_frames: int = frames(0.24)
    gripper_segment_frames: int = frames(0.8)
    object_settle_frames: int = frames(0.72)
    final_settle_frames: int = frames(1.6)
    multi_object_final_settle_frames: int = frames(4.0)
    close_max_frames: int = frames(1.2)
    # 真机夹持时 leader 指令中位比 follower 低约 10 %，夹爪顶在半扭矩上限；软舵机 kp 19 下
    # 2.5 % 只出约 0.9 N·m，达不到 3 N 双侧接触。
    close_squeeze_pct: float = 10.0
    l_block_close_squeeze_pct: float = 10.0
    joint_convergence_tolerance_rad: float = 0.005


def _stage_max_joint_delta_per_frame(
    stage: str,
    config: ExecutionConfig,
) -> float:
    if stage.startswith(("approach", "descend", "lift")):
        return config.grasp_max_joint_delta_per_frame_rad
    if stage.startswith("carry"):
        return config.carry_max_joint_delta_per_frame_rad
    return config.max_joint_delta_per_frame_rad


def _move_ctrl_or_wait_for_convergence(
    arm: Arm,
    target_q: np.ndarray,
    *,
    move_frames: int,
    max_hold_frames: int,
    tolerance_rad: float,
) -> int:
    """Move to a new control target, or only wait while the joints still lag it."""
    target_q = np.asarray(target_q, dtype=float)
    ctrl_error = float(np.max(np.abs(arm.target - target_q)))
    if ctrl_error > 1e-9:
        arm.move_ctrl(target_q, move_frames)
        return move_frames
    waited = 0
    hold = getattr(arm, "action_hold_frames", 1)
    while (
        waited < max_hold_frames
        and float(np.max(np.abs(arm.pose_qpos() - target_q))) > tolerance_rad
    ):
        if waited + hold > max_hold_frames:
            break
        step = hold
        arm.step_frames(step)
        waited += step
    return waited


@dataclass(frozen=True)
class ExecutionResult:
    success: bool
    episode_success: bool
    object_results: tuple[dict[str, Any], ...]
    final_evaluation: dict[str, Any]
    unexpected_contacts: tuple[dict[str, Any], ...]
    robot_home: bool
    home_qpos_error_rad: float
    home_ctrl_error_rad: float
    reject_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        acquisition_success = all(
            item["acquisition_success"] for item in self.object_results
        )
        retention_success = all(
            item["retention_success"] for item in self.object_results
        )
        cycle_success = all(item["cycle_success"] for item in self.object_results)
        return {
            "success": self.success,
            "episode_success": self.episode_success,
            "acquisition_success": acquisition_success,
            "retention_success": retention_success,
            "cycle_success": cycle_success,
            "pre_release_loss": any(
                item["pre_release_loss"] for item in self.object_results
            ),
            "failure_stage": self.reject_reason,
            "maximum_penetration_m": max(
                (item["maximum_penetration_m"] for item in self.object_results),
                default=0.0,
            ),
            "contact_gap_frames": max(
                (item["contact_gap_frames"] for item in self.object_results),
                default=0,
            ),
            "object_results": list(self.object_results),
            "final_evaluation": self.final_evaluation,
            "unexpected_contacts": list(self.unexpected_contacts),
            "robot_home": self.robot_home,
            "home_qpos_error_rad": self.home_qpos_error_rad,
            "home_ctrl_error_rad": self.home_ctrl_error_rad,
            "reject_reason": self.reject_reason,
        }


class _ExecutionMonitor:
    """Forward recorder callbacks while retaining unexpected robot contacts."""

    def __init__(self, env, recorder: Any | None):
        self.env = env
        self.recorder = recorder
        self.stage = "initial"
        self.active_block: str | None = None
        self.contacts: list[dict[str, Any]] = []
        self.gripper_penetration_m: dict[str, float] = {}
        self.arm: Arm | None = None
        self.robot_bodies = self._robot_body_ids()
        self.retention_tracker: PreReleaseContactTracker | None = None
        self.retention_body: str | None = None
        self.recording_enabled = True

    def _robot_body_ids(self) -> set[int]:
        base = mujoco.mj_name2id(
            self.env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "base",
        )
        result: set[int] = set()
        for body in range(self.env.model.nbody):
            cursor = body
            while cursor > 0:
                if cursor == base:
                    result.add(body)
                    break
                cursor = int(self.env.model.body_parentid[cursor])
        return result

    def bind_arm(self, arm: Arm) -> None:
        self.arm = arm
        binder = getattr(self.recorder, "bind_arm", None)
        if binder is not None:
            binder(arm)

    def set_stage(
        self,
        stage: str,
        *,
        target: np.ndarray | None = None,
        body_name: str | None = None,
    ) -> None:
        self.stage = stage
        if body_name is not None:
            self.active_block = body_name
        setter = getattr(self.recorder, "set_stage", None)
        if setter is not None:
            setter(stage, target=target, body_name=body_name)

    def begin_retention(self, body_name: str) -> PreReleaseContactTracker:
        self.retention_body = body_name
        self.retention_tracker = PreReleaseContactTracker()
        starter = getattr(self.recorder, "begin_retention", None)
        if starter is not None:
            starter(body_name)
        return self.retention_tracker

    def end_retention(self) -> None:
        stopper = getattr(self.recorder, "end_retention", None)
        if stopper is not None:
            stopper()
        self.retention_body = None

    def _name(self, kind: mujoco.mjtObj, item_id: int) -> str:
        return mujoco.mj_id2name(self.env.model, kind, item_id) or f"id_{item_id}"

    def _capture_contacts(self, data: mujoco.MjData) -> None:
        assert self.arm is not None
        pad_geoms = set(self.arm.pads["static"]) | set(self.arm.pads["moving"])
        for contact in data.contact:
            if contact.dist >= -UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M:
                continue
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            body1 = int(self.env.model.geom_bodyid[geom1])
            body2 = int(self.env.model.geom_bodyid[geom2])
            robot1 = body1 in self.robot_bodies
            robot2 = body2 in self.robot_bodies
            if robot1 == robot2:
                continue
            robot_geom = geom1 if robot1 else geom2
            other_body = body2 if robot1 else body1
            other_name = self._name(mujoco.mjtObj.mjOBJ_BODY, other_body)
            if robot_geom in pad_geoms and other_name == self.active_block:
                self.gripper_penetration_m[other_name] = max(
                    self.gripper_penetration_m.get(other_name, 0.0),
                    -float(contact.dist),
                )
                continue
            key = (
                self.stage,
                min(geom1, geom2),
                max(geom1, geom2),
            )
            if any(
                (
                    item["stage"],
                    min(item["geom_ids"]),
                    max(item["geom_ids"]),
                )
                == key
                for item in self.contacts
            ):
                continue
            self.contacts.append(
                {
                    "stage": self.stage,
                    "geom1": self._name(mujoco.mjtObj.mjOBJ_GEOM, geom1),
                    "geom2": self._name(mujoco.mjtObj.mjOBJ_GEOM, geom2),
                    "geom_ids": [geom1, geom2],
                    "depth_m": -float(contact.dist),
                }
            )

    def _has_retained_object_contact(self, data: mujoco.MjData) -> bool:
        assert self.arm is not None
        assert self.retention_body is not None
        target_geoms = self.arm.body_geoms(self.retention_body)
        for contact in data.contact:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            pair = {geom1, geom2}
            if not pair & target_geoms:
                continue
            body1 = int(self.env.model.geom_bodyid[geom1])
            body2 = int(self.env.model.geom_bodyid[geom2])
            if body1 in self.robot_bodies or body2 in self.robot_bodies:
                return True
        return False

    def capture(self, data: mujoco.MjData) -> None:
        self._capture_contacts(data)
        if self.retention_body is not None:
            assert self.retention_tracker is not None
            self.retention_tracker.observe(
                has_robot_contact=self._has_retained_object_contact(data),
                stage=self.stage,
            )
        capture = getattr(self.recorder, "capture", None)
        if self.recording_enabled and capture is not None:
            capture(data)

    def before_step(self, data: mujoco.MjData) -> None:
        """Forward causal dataset snapshots before the pending control is applied."""
        before_step = getattr(self.recorder, "before_step", None)
        if self.recording_enabled and before_step is not None:
            before_step(data)


def _stage_target(object_plan, stage: str) -> np.ndarray:
    if stage.startswith(("carry", "lower", "release", "retreat", "transit")):
        return np.asarray(object_plan.placement.center_m, dtype=float)
    return np.asarray(object_plan.grasp.world_point_m, dtype=float)


def _pad_contacts(arm: Arm, body_name: str) -> tuple[bool, bool]:
    target_geoms = arm.body_geoms(body_name)
    static_geoms = set(arm.pads["static"])
    moving_geoms = set(arm.pads["moving"])
    fixed = moving = False
    for contact in arm.d.contact:
        pair = {int(contact.geom1), int(contact.geom2)}
        if not pair & target_geoms:
            continue
        fixed |= bool(pair & static_geoms)
        moving |= bool(pair & moving_geoms)
    return fixed, moving


def _final_settle_frame_count(
    targets: dict[str, str | None],
    config: ExecutionConfig,
) -> int:
    if sum(box_id is not None for box_id in targets.values()) > 1:
        return max(
            config.final_settle_frames,
            config.multi_object_final_settle_frames,
        )
    return config.final_settle_frames


def _transport_failure_reason(
    *,
    acquisition_failure: str | None,
    pre_release_loss: bool,
    excessive_penetration: bool,
    pre_release_xy_error_m: float,
) -> str | None:
    if acquisition_failure is not None:
        return None
    if excessive_penetration:
        return "excessive_penetration"
    if pre_release_loss:
        return "lost_before_release"
    if pre_release_xy_error_m > MAX_PRE_RELEASE_XY_ERROR_M:
        return "pre_release_target_miss"
    return None


class _BlendChecker:
    """``run_styled_chain``'s ``edge_is_clear`` for one object: the corner blends of the
    styled chain are checked on the live scene under the planner's rules of the stage
    family (``KinematicCollisionChecker`` at the plan's wall clearance).

    approach admits no contact; descend admits the descent pads on the target; lift and
    lower carry the grasped block (its measured in-gripper pose); release and retreat
    leave it where the release starts, and home moves chained after the release admit
    no contact with it there.  Families whose state is not
    known yet (before the grasp) fail, so the reference keeps the planned corner.
    """

    def __init__(self, env, arm: Arm, object_plan) -> None:
        tier = (object_plan.geometry or {}).get("planning_tier", "strict")
        clearance = next(item[2] for item in PLANNING_TIERS if item[0] == tier)
        self.arm = arm
        self.checker = KinematicCollisionChecker(env, arm).with_wall_clearance(
            clearance
        )
        self.descent = self.checker.descent_checker()
        self.block_id = object_plan.block_id
        self.release_q = next(
            (
                np.asarray(item.qpos_rad, dtype=float)
                for item in object_plan.waypoints
                if item.stage.startswith("release")
            ),
            None,
        )
        self.held: HeldBlock | None = None

    def grasped(self, env) -> None:
        """Fix the block-in-gripper pose measured right after the close."""
        body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, self.block_id)
        self.held = HeldBlock.at_pose(
            self.arm,
            self.block_id,
            self.arm.pose_qpos(),
            env.data.xpos[body].copy(),
            env.data.xquat[body].copy(),
        )

    def __call__(self, family: str, start: np.ndarray, goal: np.ndarray) -> bool:
        if family == "approach":
            return self.checker.edge_is_free(start, goal)
        if family == "descend":
            return self.descent.edge_is_free(
                start, goal, pad_contact_body=self.block_id
            )
        if self.held is None:
            return False
        if family in ("lift", "lower"):
            return self.checker.edge_is_free(
                start, goal, pad_contact_body=self.block_id, held=self.held
            )
        if family in ("release", "retreat") and self.release_q is not None:
            with self.held.released_at(self.arm, self.release_q):
                return self.checker.edge_is_free(
                    start, goal, pad_contact_body=self.block_id
                )
        if (
            family in ("return_home", "post_release_close")
            and self.release_q is not None
        ):
            # 链在执行前检查：回位接在释放之后时，物块已留在释放处，且不允许任何接触。
            with self.held.released_at(self.arm, self.release_q):
                return self.checker.edge_is_free(start, goal)
        return False


def _stage_family(stage: str) -> str:
    return stage.removesuffix("_detour")


def _styled_groups(
    waypoints: tuple[JointWaypoint, ...],
) -> list[tuple[str, tuple[JointWaypoint, ...]]]:
    """Consecutive waypoints of one stage family move under one time law.

    ``lift`` and ``carry`` merge: a person lifts and transports in one stroke (speed
    peak in the first third), and the joint path stays the collision-checked one.
    """
    groups: list[tuple[str, list[JointWaypoint]]] = []
    for waypoint in waypoints:
        family = _stage_family(waypoint.stage)
        merged = "lift" if family == "carry" else family
        if groups and groups[-1][0] == merged and merged not in ("close", "release"):
            groups[-1][1].append(waypoint)
        else:
            groups.append((merged, [waypoint]))
    return [(family, tuple(items)) for family, items in groups]


def _styled_home_moves(
    arm: Arm, plan: EpisodePlan, style: MotionStyle, start: np.ndarray
) -> list[tuple[str, list[np.ndarray], str]]:
    """Styled ``(family, path, label)`` moves of the return home from ``start``; the
    gripper closes on the way (``gripper_closing_path``, as on the real robot)."""
    moves: list[tuple[str, list[np.ndarray], str]] = []
    for stage, group in _styled_groups(plan.final_waypoints):
        path = [np.asarray(item.qpos_rad, dtype=float) for item in group]
        travel = np.diff(np.array([start, *path])[:, :5], axis=0)
        if float(np.sum(np.linalg.norm(travel, axis=1))) < 1e-6:
            continue
        if stage == "return_home":
            path = gripper_closing_path(start, path)
        moves.append((stage, path, stage))
        start = path[-1]
    return moves


def _run_style_chain(
    arm: Arm,
    env,
    monitor: _ExecutionMonitor,
    object_plan,
    body_id: int,
    chain: list[tuple[str, list[np.ndarray], str]],
    style: MotionStyle,
    pauses: dict[str, float],
    on_release: Callable[[], None] | None = None,
    edge_is_clear: Callable[[str, np.ndarray, np.ndarray], bool] | None = None,
) -> tuple[tuple[bool, bool], float] | None:
    """Execute pending styled ``(family, path, label)`` moves (``run_styled_chain``);
    empties ``chain``.  ``on_release`` fires when the reference reaches the release;
    the held payload leaves the feedforward when it reaches the retreat (the block is
    out of the gripper by then, as in the unchained execution).

    Returns the pad contacts and block height where the reference leaves the lift
    path (the lift-end measurement of the unchained execution), if a lift ran.
    """
    if not chain:
        return None
    lifted: tuple[tuple[bool, bool], float] | None = None

    def measure_lift() -> tuple[tuple[bool, bool], float]:
        return (
            _pad_contacts(arm, object_plan.block_id),
            float(env.data.xpos[body_id, 2]),
        )

    def enter(previous: str | None, family: str, label: str, frames: int) -> None:
        nonlocal lifted
        if previous == "lift":
            lifted = measure_lift()
        if family == "release":
            # 物块重量在松爪过程中转给盒子：负载补偿随松爪线性退到 0，指令无跳变。
            arm.hold_payload(None, fade_frames=frames)
            if on_release is not None:
                on_release()
        if family == "return_home":
            monitor.active_block = None
            monitor.set_stage(label, target=np.zeros(3))
            return
        monitor.set_stage(
            f"{object_plan.block_id}/{label}",
            target=_stage_target(object_plan, label),
            body_name=object_plan.block_id,
        )

    run_styled_chain(arm, chain, style, pauses, enter, edge_is_clear)
    if chain[-1][0] == "lift":
        lifted = measure_lift()
    chain.clear()
    return lifted


def execute_episode_plan(
    env,
    targets: dict[str, str | None],
    plan: EpisodePlan,
    *,
    config: ExecutionConfig | None = None,
    recorder: Any | None = None,
    action_hold_frames: int = ACTION_HOLD_CONTROL_TICKS,
    style: MotionStyle | None = None,
) -> ExecutionResult:
    """Run one precomputed plan and apply the task's strict final evaluator.

    Without ``style`` every waypoint is a constant-speed move at the config's joint
    limits.  With ``style`` the episode starts and ends with a recorded idle, each
    stage family moves under one human-like time law (sampled duration stretched to
    the sampled speed caps), short pauses precede descend / lift / retreat, and the
    release opens by the sampled amount.
    """
    config = ExecutionConfig() if config is None else config
    if config.max_joint_delta_per_frame_rad <= 0.0:
        raise ValueError("max_joint_delta_per_frame_rad must be positive")
    if config.grasp_max_joint_delta_per_frame_rad <= 0.0:
        raise ValueError("grasp_max_joint_delta_per_frame_rad must be positive")
    if config.carry_max_joint_delta_per_frame_rad <= 0.0:
        raise ValueError("carry_max_joint_delta_per_frame_rad must be positive")
    if config.joint_convergence_tolerance_rad <= 0.0:
        raise ValueError("joint_convergence_tolerance_rad must be positive")
    if action_hold_frames < 1:
        raise ValueError("action_hold_frames must be positive")
    for field in (
        "minimum_segment_frames",
        "gripper_segment_frames",
        "object_settle_frames",
        "final_settle_frames",
        "multi_object_final_settle_frames",
        "close_max_frames",
    ):
        value = getattr(config, field)
        if value < 1 or value % CONTROL_TICKS_PER_SAMPLE:
            raise ValueError(
                f"{field} must be a positive multiple of CONTROL_TICKS_PER_SAMPLE"
            )
    monitor = _ExecutionMonitor(env, recorder)
    arm = Arm(
        env.model,
        env.data,
        monitor,
        action_hold_frames=action_hold_frames,
        gravity_feedforward=True,
    )
    monitor.bind_arm(arm)
    if style is not None:
        monitor.set_stage("start_idle")
        arm.hold_frames(
            _align_action_frames(round(style.start_idle_s * BASE_CONTROL_HZ))
        )
    object_results: list[dict[str, Any]] = []
    initial_block_z = {
        block.name: float(
            env.data.xpos[
                mujoco.mj_name2id(
                    env.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    block.name,
                ),
                2,
            ]
        )
        for block in env.blocks
    }

    homed = False
    for object_index, object_plan in enumerate(plan.object_plans):
        pauses = (
            {}
            if style is None
            else object_pauses(DESK_MOTION_STYLE_SPEC, style, object_index)
        )
        unexpected_contact_count = len(monitor.contacts)
        holding_gripper: float | None = None
        grasp_contacted = False
        pads_after_close = (False, False)
        pads_after_lift = (False, False)
        acquisition_observation = None
        retention_tracker: PreReleaseContactTracker | None = None
        pre_release_xy_error_m = math.inf
        lifted_center_z = initial_block_z[object_plan.block_id]
        body_id = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            object_plan.block_id,
        )
        pads = intended_pad_geoms(env.model)
        groups = (
            [(waypoint.stage, (waypoint,)) for waypoint in object_plan.waypoints]
            if style is None
            else _styled_groups(object_plan.waypoints)
        )
        release_gripper: float | None = None
        # 风格化执行把相邻的 approach→descend、lift→lower 作为重叠子运动连续执行
        # （arm.move_chain），交界处不停顿；close、release 与采样的停顿前先执行完。
        chain: list[tuple[str, list[np.ndarray], str]] = []
        pre_close_pct = (object_plan.geometry or {}).get("pre_close_gripper_pct")
        retreat_q = next(
            (
                np.asarray(item.qpos_rad, dtype=float)
                for item in object_plan.waypoints
                if item.stage.startswith("retreat")
            ),
            None,
        )
        chained_release = False
        blend_checker = None if style is None else _BlendChecker(env, arm, object_plan)

        def begin_release(object_plan=object_plan, body_id=body_id) -> None:
            nonlocal pre_release_xy_error_m
            monitor.end_retention()
            pre_release_xy_error_m = float(
                np.linalg.norm(
                    env.data.xpos[body_id, :2]
                    - np.asarray(object_plan.placement.center_m[:2])
                )
            )

        def flush(
            object_plan=object_plan,
            body_id=body_id,
            pauses=pauses,
            chain=chain,
            blend_checker=blend_checker,
        ) -> None:
            nonlocal pads_after_lift, lifted_center_z, holding_gripper, chained_release
            lifted = _run_style_chain(
                arm,
                env,
                monitor,
                object_plan,
                body_id,
                chain,
                style,
                pauses,
                begin_release,
                blend_checker,
            )
            if lifted is not None:
                pads_after_lift, lifted_center_z = lifted
            if chained_release:
                chained_release = False
                holding_gripper = None
                arm.hold_payload(None)

        for stage, group in groups:
            waypoint = group[-1]
            if style is not None and (
                stage not in STYLE_CHAINED_FAMILIES or pause_before(stage, pauses) > 0.0
            ):
                flush()
            if waypoint.stage.startswith("release") and (
                style is None or retreat_q is None
            ):
                monitor.end_retention()
                pre_release_xy_error_m = float(
                    np.linalg.norm(
                        env.data.xpos[body_id, :2]
                        - np.asarray(object_plan.placement.center_m[:2])
                    )
                )
            target_q = np.asarray(waypoint.qpos_rad, dtype=float)
            if holding_gripper is not None and not waypoint.stage.startswith("release"):
                target_q[5] = holding_gripper
            if style is not None and stage == "release" and holding_gripper is not None:
                # 增量按真机口径从持握指令角算起，实际夹爪至少再张开
                # STYLE_MIN_RELEASE_OPENING_RAD（挤压后指令角比实际角低 10–15°）。
                opened = max(
                    holding_gripper + style.release_open_delta_rad,
                    float(arm.qpos()[5]) + STYLE_MIN_RELEASE_OPENING_RAD,
                )
                target_q[5] = min(target_q[5], opened)
                release_gripper = float(target_q[5])
            max_delta = float(np.max(np.abs(arm.target - target_q)))
            max_delta_per_frame = _stage_max_joint_delta_per_frame(
                waypoint.stage,
                config,
            )
            frames = max(
                config.minimum_segment_frames,
                math.ceil(max_delta / max_delta_per_frame),
            )
            if waypoint.stage.startswith(("close", "release")):
                frames = max(frames, config.gripper_segment_frames)
            frames = _align_action_frames(frames)
            if style is None or stage not in STYLE_CHAINED_FAMILIES:
                monitor.set_stage(
                    f"{object_plan.block_id}/{waypoint.stage}",
                    target=_stage_target(object_plan, waypoint.stage),
                    body_name=object_plan.block_id,
                )
            if waypoint.stage.startswith("close"):
                target_q[5] = arm.target[5]
                _move_ctrl_or_wait_for_convergence(
                    arm,
                    target_q,
                    move_frames=config.minimum_segment_frames,
                    max_hold_frames=(
                        config.minimum_segment_frames
                        if style is None
                        else STYLED_PRE_CLOSE_HOLD_FRAMES
                    ),
                    tolerance_rad=config.joint_convergence_tolerance_rad,
                )
                if style is not None:
                    arm.hold_frames(
                        _align_action_frames(
                            round(pre_close_hold_s(pauses) * BASE_CONTROL_HZ)
                        )
                    )
                grasp_contacted = arm.close_until_contact(
                    [object_plan.block_id],
                    min_pct=1.0,
                    squeeze_pct=(
                        config.l_block_close_squeeze_pct
                        if object_plan.grasp.shape == "l_block"
                        else config.close_squeeze_pct
                    ),
                    max_frames=config.close_max_frames,
                    static_contact_geoms=pads["static"],
                    moving_contact_geoms=pads["moving"],
                    pinch_axis=object_plan.grasp.world_pinch_axis,
                    minimum_contact_force_n=(MINIMUM_INITIAL_CONTACT_FORCE_N),
                    minimum_normal_alignment=MINIMUM_CONTACT_NORMAL_ALIGNMENT,
                )
                holding_gripper = float(arm.target[5])
                pads_after_close = _pad_contacts(arm, object_plan.block_id)
                acquisition_observation = observe_acquisition(
                    arm,
                    object_plan.block_id,
                    object_plan.grasp.world_pinch_axis,
                    contact_close_succeeded=grasp_contacted,
                    maximum_penetration_m=monitor.gripper_penetration_m.get(
                        object_plan.block_id,
                        0.0,
                    ),
                )
                if acquisition_failure_reason(acquisition_observation) is None:
                    retention_tracker = monitor.begin_retention(object_plan.block_id)
                    arm.hold_payload(object_plan.block_id)
                    if blend_checker is not None:
                        blend_checker.grasped(env)
            else:
                if style is None:
                    _move_ctrl_or_wait_for_convergence(
                        arm,
                        target_q,
                        move_frames=frames,
                        max_hold_frames=config.minimum_segment_frames,
                        tolerance_rad=config.joint_convergence_tolerance_rad,
                    )
                else:
                    path = []
                    for item in group[:-1]:
                        q = np.asarray(item.qpos_rad, dtype=float)
                        if holding_gripper is not None:
                            q[5] = holding_gripper
                        path.append(q)
                    path.append(target_q)
                    if stage == "retreat" and release_gripper is not None:
                        for q in path:
                            q[5] = release_gripper
                    arm.hold_frames(
                        _align_action_frames(
                            round(pause_before(stage, pauses) * BASE_CONTROL_HZ)
                        )
                    )
                    start = chain[-1][1][-1] if chain else arm.target
                    # 采样到合爪前犹豫时不预收：到位、停住、再合爪（真机 descend 停顿）。
                    if (
                        stage == "descend"
                        and pre_close_pct is not None
                        and pre_close_hold_s(pauses) == 0.0
                    ):
                        opened = float(np.asarray(start)[5])
                        pre_close = opened - STYLE_PRE_CLOSE_SHARE * (
                            opened - arm.grip_rad(pre_close_pct)
                        )
                        if pre_close < opened:
                            path = gripper_ramp_path(
                                start,
                                path,
                                STYLE_GRIPPER_TAIL_PROGRESS,
                                pre_close,
                                settle=True,
                            )
                    if stage == "release" and retreat_q is not None:
                        path = release_rise_path(
                            arm,
                            target_q,
                            retreat_q,
                            float(target_q[5]),
                            holding_gripper,
                            float(arm.qpos()[5]),
                        )
                    arm_travel = float(
                        np.sum(
                            np.linalg.norm(
                                np.diff(np.array([start, *path])[:, :5], axis=0),
                                axis=1,
                            )
                        )
                    )
                    move_frames, profile = styled_move_frames(
                        arm, stage, [start, *path], style
                    )
                    move_frames = _align_action_frames(move_frames)
                    if stage in STYLE_CHAINED_FAMILIES and arm_travel > 1e-6:
                        chain.append((stage, path, waypoint.stage))
                        chained_release = chained_release or stage == "release"
                    else:
                        flush()
                        monitor.set_stage(
                            f"{object_plan.block_id}/{waypoint.stage}",
                            target=_stage_target(object_plan, waypoint.stage),
                            body_name=object_plan.block_id,
                        )
                        arm.move_path(path, move_frames, profile)
                        if stage == "lift":
                            pads_after_lift = _pad_contacts(arm, object_plan.block_id)
                            lifted_center_z = float(env.data.xpos[body_id, 2])
                if waypoint.stage == "lift" and style is None:
                    pads_after_lift = _pad_contacts(
                        arm,
                        object_plan.block_id,
                    )
                    lifted_center_z = float(env.data.xpos[body_id, 2])
                if waypoint.stage.startswith("release") and not chained_release:
                    holding_gripper = None
                    arm.hold_payload(None)
        if (
            style is not None
            and object_index == len(plan.object_plans) - 1
            and chain
            and chain[-1][0] == "retreat"
        ):
            # 最后一个物体：retreat 不在盒子上方停住，直接接回 home（夹爪途中合上）；
            # 物块是否放稳在回到 home 后再评估。交界按通用重叠，圆角现场检查（retreat 停在盒子
            # 上方再从静止回 home 时 S3 home 比真机长 27 %）。
            chain.extend(_styled_home_moves(arm, plan, style, chain[-1][1][-1]))
            homed = True
        flush()

        monitor.end_retention()
        monitor.set_stage(
            f"{object_plan.block_id}/settle",
            target=np.asarray(object_plan.placement.center_m),
            body_name=object_plan.block_id,
        )
        evaluation = env.evaluate(targets)
        settle_frames = 0
        while (
            not evaluation["per_block"][object_plan.block_id]
            and settle_frames < config.object_settle_frames
        ):
            arm.step_frames(arm.action_hold_frames)
            settle_frames += arm.action_hold_frames
            evaluation = env.evaluate(targets)
        lift_m = lifted_center_z - initial_block_z[object_plan.block_id]
        max_penetration_m = monitor.gripper_penetration_m.get(
            object_plan.block_id,
            0.0,
        )
        if acquisition_observation is None:
            raise RuntimeError(f"plan for {object_plan.block_id} has no close waypoint")
        acquisition_failure = acquisition_failure_reason(acquisition_observation)
        acquisition_success = acquisition_failure is None
        pre_release_loss = bool(
            retention_tracker is not None and retention_tracker.pre_release_loss
        )
        contact_gap_frames = (
            0 if retention_tracker is None else retention_tracker.maximum_gap_frames
        )
        excessive_penetration = bool(max_penetration_m > MAXIMUM_GRIPPER_PENETRATION_M)
        retention_success = bool(
            acquisition_success and not pre_release_loss and not excessive_penetration
        )
        transport_failure = _transport_failure_reason(
            acquisition_failure=acquisition_failure,
            pre_release_loss=pre_release_loss,
            excessive_penetration=excessive_penetration,
            pre_release_xy_error_m=pre_release_xy_error_m,
        )
        transport_success = bool(retention_success and transport_failure is None)
        placed = bool(evaluation["per_block"][object_plan.block_id])
        unexpected_robot_contact = bool(
            len(monitor.contacts) > unexpected_contact_count
        )
        cycle_success = bool(
            retention_success
            and transport_success
            and placed
            and not unexpected_robot_contact
        )
        if acquisition_failure is not None:
            failure_stage = acquisition_failure
        elif excessive_penetration:
            failure_stage = "excessive_penetration"
        elif pre_release_loss:
            assert retention_tracker is not None
            failure_stage = retention_tracker.failure_stage
        elif transport_failure is not None:
            failure_stage = transport_failure
        elif not placed:
            failure_stage = "placement_failed"
        elif unexpected_robot_contact:
            failure_stage = "unexpected_robot_contact"
        else:
            failure_stage = None
        grasp_failure = (
            acquisition_failure
            if acquisition_failure is not None
            else (
                "excessive_penetration"
                if excessive_penetration
                else ("lost_before_release" if pre_release_loss else None)
            )
        )
        object_results.append(
            {
                "block_id": object_plan.block_id,
                "grasp_candidate": object_plan.grasp.candidate_id,
                "acquisition_success": acquisition_success,
                "retention_success": retention_success,
                "cycle_success": cycle_success,
                "episode_success": False,
                "pre_release_loss": pre_release_loss,
                "failure_stage": failure_stage,
                "maximum_penetration_m": max_penetration_m,
                "contact_gap_frames": contact_gap_frames,
                "grasp_success": retention_success,
                "grasp_failure": grasp_failure,
                "transport_success": transport_success,
                "transport_failure": transport_failure,
                "contact_close_succeeded": grasp_contacted,
                "fixed_contact_force_n": (acquisition_observation.fixed_force_n),
                "moving_contact_force_n": (acquisition_observation.moving_force_n),
                "fixed_normal_alignment": (
                    acquisition_observation.fixed_normal_alignment
                ),
                "moving_normal_alignment": (
                    acquisition_observation.moving_normal_alignment
                ),
                "dual_pad_after_close": bool(all(pads_after_close)),
                "dual_pad_after_lift": bool(all(pads_after_lift)),
                "dual_pad_after_hold": bool(all(pads_after_lift)),
                "dual_pad_through_transport": not pre_release_loss,
                "transport_loss_stage": (
                    None
                    if retention_tracker is None
                    else retention_tracker.failure_stage
                ),
                "pre_release_xy_error_m": pre_release_xy_error_m,
                "lift_m": lift_m,
                "hold_drop_m": 0.0,
                "max_gripper_penetration_m": max_penetration_m,
                "placed": placed,
                "action_success": cycle_success,
            }
        )
        if not cycle_success:
            break

    monitor.active_block = None
    if style is not None:
        # 最后一个物体的 retreat 已接回 home；中途失败或末段不是
        # retreat 时从当前位置单独回 home（夹爪在途中合上）。
        home_moves = [] if homed else _styled_home_moves(arm, plan, style, arm.target)
        if home_moves:
            home_checker = KinematicCollisionChecker(env, arm)
            run_styled_chain(
                arm,
                home_moves,
                style,
                {},
                lambda _p, _f, label, _n: monitor.set_stage(label, target=np.zeros(3)),
                lambda _family, start, goal: home_checker.edge_is_free(start, goal),
            )
        final_q = np.asarray(plan.final_waypoints[-1].qpos_rad, dtype=float)
        if not np.allclose(arm.target, final_q):
            monitor.set_stage("return_home", target=np.zeros(3))
            move_frames, profile = styled_move_frames(
                arm, "return_home", [arm.target, final_q], style
            )
            arm.move_path([final_q], _align_action_frames(move_frames), profile)
        monitor.set_stage("end_idle", target=np.zeros(3))
        arm.hold_frames(_align_action_frames(round(style.end_idle_s * BASE_CONTROL_HZ)))
    for waypoint in plan.final_waypoints if style is None else ():
        target_q = np.asarray(waypoint.qpos_rad, dtype=float)
        max_delta = float(np.max(np.abs(arm.target - target_q)))
        frames = max(
            config.minimum_segment_frames,
            math.ceil(max_delta / config.max_joint_delta_per_frame_rad),
        )
        if waypoint.stage.startswith("post_release_close"):
            frames = max(frames, config.gripper_segment_frames)
        frames = _align_action_frames(frames)
        monitor.set_stage(
            waypoint.stage,
            target=np.zeros(3),
        )
        _move_ctrl_or_wait_for_convergence(
            arm,
            target_q,
            move_frames=frames,
            max_hold_frames=config.minimum_segment_frames,
            tolerance_rad=config.joint_convergence_tolerance_rad,
        )

    monitor.set_stage("final_settle")
    monitor.recording_enabled = False
    arm.step_frames(_final_settle_frame_count(targets, config))
    final_evaluation = env.evaluate(targets)
    all_cycles = bool(
        len(object_results) == len(plan.object_plans)
        and all(item["cycle_success"] for item in object_results)
    )
    home_qpos_error_rad = float(np.max(np.abs(arm.qpos() - ROBOT_INITIAL_QPOS_RAD)))
    home_ctrl_error_rad = float(np.max(np.abs(arm.target - ROBOT_INITIAL_QPOS_RAD)))
    robot_home = bool(home_qpos_error_rad <= 0.020 and home_ctrl_error_rad <= 1e-9)
    episode_success = bool(
        final_evaluation["success"]
        and all_cycles
        and not monitor.contacts
        and robot_home
    )
    for item in object_results:
        item["episode_success"] = episode_success
    if episode_success:
        reject_reason = None
    elif not all_cycles:
        reject_reason = next(
            (
                item["failure_stage"]
                for item in object_results
                if not item["cycle_success"] and item["failure_stage"] is not None
            ),
            "cycle_failed",
        )
    elif not final_evaluation["success"]:
        reject_reason = "task_evaluation_failed"
    elif monitor.contacts:
        reject_reason = "unexpected_robot_contact"
    elif not robot_home:
        reject_reason = "return_home_failed"
    else:
        reject_reason = None
    return ExecutionResult(
        success=episode_success,
        episode_success=episode_success,
        object_results=tuple(object_results),
        final_evaluation=final_evaluation,
        unexpected_contacts=tuple(monitor.contacts),
        robot_home=robot_home,
        home_qpos_error_rad=home_qpos_error_rad,
        home_ctrl_error_rad=home_ctrl_error_rad,
        reject_reason=reject_reason,
    )


__all__ = [
    "ACTION_HOLD_CONTROL_TICKS",
    "ExecutionConfig",
    "ExecutionResult",
    "execute_episode_plan",
]
