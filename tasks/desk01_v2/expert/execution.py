"""Execute a collision-checked DESK01 v2 plan through MuJoCo joint controls."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from tasks.common.arm import Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01_v2.expert.quality import (
    MAXIMUM_GRIPPER_PENETRATION_M,
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PreReleaseContactTracker,
    acquisition_failure_reason,
    intended_pad_geoms,
    observe_acquisition,
)
from tasks.desk01_v2.expert.recording import ACTION_HOLD_CONTROL_TICKS
from tasks.desk01_v2.planning import EpisodePlan

MAX_PRE_RELEASE_XY_ERROR_M = 0.020
UNEXPECTED_CONTACT_DEPTH_TOLERANCE_M = 2e-5


def _align_action_frames(frames: int) -> int:
    """Round a physics-frame budget up to the 25 Hz action cadence."""
    hold = ACTION_HOLD_CONTROL_TICKS
    return ((frames + hold - 1) // hold) * hold


@dataclass(frozen=True)
class ExecutionConfig:
    """Conservative 50 Hz physics with 25 Hz held action targets."""

    actuator_velocity_gain: float = 4.0
    joint_damping: float = 2.0
    max_joint_delta_per_frame_rad: float = 0.020
    grasp_max_joint_delta_per_frame_rad: float = 0.010
    carry_max_joint_delta_per_frame_rad: float = 0.020
    minimum_segment_frames: int = 12
    gripper_segment_frames: int = 40
    object_settle_frames: int = 36
    final_settle_frames: int = 80
    multi_object_final_settle_frames: int = 200
    close_max_frames: int = 60
    close_squeeze_pct: float = 2.5
    l_block_close_squeeze_pct: float = 2.5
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
    ctrl_error = float(np.max(np.abs(arm.d.ctrl[arm.aids] - target_q)))
    if ctrl_error > 1e-9:
        arm.move_ctrl(target_q, move_frames)
        return move_frames
    waited = 0
    hold = getattr(arm, "action_hold_frames", 1)
    while (
        waited < max_hold_frames
        and float(np.max(np.abs(arm.qpos() - target_q))) > tolerance_rad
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


def execute_episode_plan(
    env,
    targets: dict[str, str | None],
    plan: EpisodePlan,
    *,
    config: ExecutionConfig | None = None,
    recorder: Any | None = None,
) -> ExecutionResult:
    """Run one precomputed plan and apply the task's strict final evaluator."""
    config = ExecutionConfig() if config is None else config
    if config.actuator_velocity_gain <= 0.0:
        raise ValueError("actuator_velocity_gain must be positive")
    if config.joint_damping <= 0.0:
        raise ValueError("joint_damping must be positive")
    if config.max_joint_delta_per_frame_rad <= 0.0:
        raise ValueError("max_joint_delta_per_frame_rad must be positive")
    if config.grasp_max_joint_delta_per_frame_rad <= 0.0:
        raise ValueError("grasp_max_joint_delta_per_frame_rad must be positive")
    if config.carry_max_joint_delta_per_frame_rad <= 0.0:
        raise ValueError("carry_max_joint_delta_per_frame_rad must be positive")
    if config.joint_convergence_tolerance_rad <= 0.0:
        raise ValueError("joint_convergence_tolerance_rad must be positive")
    for field in (
        "minimum_segment_frames",
        "gripper_segment_frames",
        "object_settle_frames",
        "final_settle_frames",
        "multi_object_final_settle_frames",
        "close_max_frames",
    ):
        value = getattr(config, field)
        if value < 1 or value % ACTION_HOLD_CONTROL_TICKS:
            raise ValueError(
                f"{field} must be a positive multiple of ACTION_HOLD_CONTROL_TICKS"
            )
    monitor = _ExecutionMonitor(env, recorder)
    arm = Arm(
        env.model,
        env.data,
        monitor,
        action_hold_frames=ACTION_HOLD_CONTROL_TICKS,
    )
    # The Menagerie defaults ring after each 25 Hz held target step. Apply the
    # DESK01-specific arm damping without changing shared assets or gripper.
    env.model.dof_damping[arm.dadr[:5]] = config.joint_damping
    env.model.actuator_biasprm[arm.aids[:5], 2] = -config.actuator_velocity_gain
    monitor.bind_arm(arm)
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

    for object_plan in plan.object_plans:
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
        for waypoint in object_plan.waypoints:
            if waypoint.stage.startswith("release"):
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
            max_delta = float(np.max(np.abs(env.data.ctrl[arm.aids] - target_q)))
            max_delta_per_frame = _stage_max_joint_delta_per_frame(
                waypoint.stage,
                config,
            )
            frames = max(
                config.minimum_segment_frames,
                int(math.ceil(max_delta / max_delta_per_frame)),
            )
            if waypoint.stage.startswith(("close", "release")):
                frames = max(frames, config.gripper_segment_frames)
            frames = _align_action_frames(frames)
            monitor.set_stage(
                f"{object_plan.block_id}/{waypoint.stage}",
                target=_stage_target(object_plan, waypoint.stage),
                body_name=object_plan.block_id,
            )
            if waypoint.stage.startswith("close"):
                target_q[5] = env.data.ctrl[arm.aids][5]
                _move_ctrl_or_wait_for_convergence(
                    arm,
                    target_q,
                    move_frames=config.minimum_segment_frames,
                    max_hold_frames=config.minimum_segment_frames,
                    tolerance_rad=config.joint_convergence_tolerance_rad,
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
                holding_gripper = float(env.data.ctrl[arm.aids][5])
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
            else:
                _move_ctrl_or_wait_for_convergence(
                    arm,
                    target_q,
                    move_frames=frames,
                    max_hold_frames=config.minimum_segment_frames,
                    tolerance_rad=config.joint_convergence_tolerance_rad,
                )
                if waypoint.stage == "lift":
                    pads_after_lift = _pad_contacts(
                        arm,
                        object_plan.block_id,
                    )
                    lifted_center_z = float(env.data.xpos[body_id, 2])
                if waypoint.stage.startswith("release"):
                    holding_gripper = None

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
    for waypoint in plan.final_waypoints:
        target_q = np.asarray(waypoint.qpos_rad, dtype=float)
        max_delta = float(np.max(np.abs(env.data.ctrl[arm.aids] - target_q)))
        frames = max(
            config.minimum_segment_frames,
            int(math.ceil(max_delta / config.max_joint_delta_per_frame_rad)),
        )
        if waypoint.stage.startswith("home_close"):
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
    home_ctrl_error_rad = float(
        np.max(np.abs(env.data.ctrl[arm.aids] - ROBOT_INITIAL_QPOS_RAD))
    )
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
    "ExecutionConfig",
    "ExecutionResult",
    "execute_episode_plan",
]
