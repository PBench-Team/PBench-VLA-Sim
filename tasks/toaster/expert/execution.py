"""Continuous task-level execution for toaster expert plans."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from tasks.common.arm import Arm
from tasks.toaster.catalog import BreadTransfer, PrimitiveStep, TaskSpec, get_task
from tasks.toaster.expert.models import PlanningError, TaskPlan
from tasks.toaster.expert.planning import plan_primitive, plan_return_home
from tasks.toaster.expert.primitives import (
    MAX_JOINT_DELTA_PER_FRAME_RAD,
    PrimitiveExecutionResult,
    bread_environment_geom_names_for_stage,
    execute_primitive,
)
from tasks.toaster.expert.quality import (
    AcquisitionObservation,
    BreadEntryPadAxisTracker,
    PreReleaseContactTracker,
    RetentionQualityTracker,
    bread_entry_pad_axis_gate_required,
    bread_thickness_axis,
    observe_acquisition,
    pad_axis_alignment,
    unexpected_attached_body_environment_contacts,
    unexpected_robot_contacts,
    unexpected_robot_contacts_along_edge,
)
from tasks.toaster.instance import instance_for_task
from tasks.toaster.success import (
    capture_task_state,
    evaluate_task,
    preservation_metrics,
)

if TYPE_CHECKING:
    from tasks.toaster.environment import ToasterEnv

INITIAL_SETTLE_FRAMES = 24
FINAL_SETTLE_FRAMES = 100


class _NullRecorder:
    def before_step(self, _data: mujoco.MjData) -> None:
        return

    def capture(self, _data: mujoco.MjData) -> None:
        return

    def set_stage(self, _stage: str, **_metadata: Any) -> None:
        return


class ExecutionMonitor:
    """Collect contact gates while forwarding frames to an optional recorder."""

    def __init__(
        self,
        env: ToasterEnv,
        downstream: Any | None = None,
    ):
        self.env = env
        self.model = env.model
        self.data = env.data
        self.downstream = downstream or _NullRecorder()
        self.stage = "initial"
        self.target: str | None = None
        self.step_index: int | None = None
        self.unexpected_contacts: list[dict[str, Any]] = []
        self._unexpected_keys: set[tuple[str, str, str, str]] = set()
        self.active_bread: str | None = None
        self.active_bread_step: BreadTransfer | None = None
        self.active_bread_maximum_penetration_m = 0.0
        self._entry_pad_axis_arm: Arm | None = None
        self._entry_pad_axis_body_name: str | None = None
        self._entry_pad_axis = BreadEntryPadAxisTracker()
        self._retained_body: int | None = None
        self._retained_body_name: str | None = None
        self._retention_arm: Arm | None = None
        self._retention = PreReleaseContactTracker()
        self._retention_quality = RetentionQualityTracker()
        self._world_pose_body: int | None = None
        self._world_pose_source: np.ndarray | None = None
        self._world_pose_target: np.ndarray | None = None
        self._world_pose_carry_targets: dict[str, np.ndarray] = {}
        self._world_pose_transport_limit_deg = 0.0
        self._world_pose_placement_limit_deg = 0.0
        self._world_pose_samples = 0
        self._world_pose_maximum_error_deg = 0.0
        self._world_pose_failure: dict[str, Any] | None = None
        self._insertion_body: int | None = None
        self._insertion_positions: list[list[float]] = []
        self._insertion_rotations: list[list[list[float]]] = []
        self._completed_breads: set[str] = set()

    @property
    def completed_breads(self) -> tuple[str, ...]:
        return tuple(sorted(self._completed_breads))

    def record_completed_step(self, step: PrimitiveStep) -> None:
        if isinstance(step, BreadTransfer):
            self._completed_breads.add(step.bread)

    @property
    def pre_release_loss(self) -> bool:
        return bool(
            self._retention.pre_release_loss
            or self._retention_quality.failure_reason is not None
        )

    @property
    def pre_release_loss_stage(self) -> str | None:
        return self._retention_quality.failure_stage or self._retention.failure_stage

    def set_stage(
        self,
        stage: str,
        *,
        target: str | None = None,
        step_index: int | None = None,
    ) -> None:
        self.stage = stage
        self.target = target
        self.step_index = step_index
        self._observe_entry_pad_axis()
        self._observe_world_pose()
        setter = getattr(self.downstream, "set_stage", None)
        if setter is not None:
            setter(stage, target=target, step_index=step_index)

    def activate_bread(self, step: BreadTransfer | str) -> None:
        if isinstance(step, BreadTransfer):
            self.active_bread = step.bread
            self.active_bread_step = step
        elif isinstance(step, str) and step:
            # Kept for lightweight monitor callers which do not need the live
            # held-body environment gate.
            self.active_bread = step
            self.active_bread_step = None
        else:
            raise TypeError("active bread must be BreadTransfer or bread id")
        self.active_bread_maximum_penetration_m = 0.0
        self._entry_pad_axis_arm = None
        self._entry_pad_axis_body_name = None
        self._entry_pad_axis = BreadEntryPadAxisTracker()
        self._retention = PreReleaseContactTracker()
        self._retention_quality = RetentionQualityTracker()
        self._world_pose_body = None
        self._world_pose_source = None
        self._world_pose_target = None
        self._world_pose_carry_targets = {}
        self._world_pose_samples = 0
        self._world_pose_maximum_error_deg = 0.0
        self._world_pose_failure = None
        self._insertion_body = None
        self._insertion_positions = []
        self._insertion_rotations = []

    def deactivate_bread(self) -> None:
        self.active_bread = None
        self.active_bread_step = None
        self._entry_pad_axis_arm = None
        self._entry_pad_axis_body_name = None
        self._retained_body = None
        self._retained_body_name = None
        self._retention_arm = None
        self._insertion_body = None
        self._world_pose_body = None
        self._world_pose_source = None
        self._world_pose_target = None

    def begin_bread_entry_pad_axis_gate(
        self,
        arm: Arm,
        body_name: str,
    ) -> None:
        expected = (
            None if self.active_bread is None else f"toaster_bread_{self.active_bread}"
        )
        if expected is None or body_name != expected:
            raise ValueError("entry pad-axis body differs from active bread")
        if arm.m is not self.model or arm.d is not self.data:
            raise ValueError("entry pad-axis arm differs from monitor environment")
        self._entry_pad_axis_arm = arm
        self._entry_pad_axis_body_name = body_name

    def bread_entry_pad_axis_failure(self) -> dict[str, Any] | None:
        return self._entry_pad_axis.failure()

    def bread_entry_pad_axis_summary(self) -> dict[str, Any]:
        return self._entry_pad_axis.to_dict()

    def begin_retention(
        self,
        arm: Arm,
        body_name: str,
        initial_observation: AcquisitionObservation,
    ) -> None:
        self._retained_body = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        )
        self._retained_body_name = body_name
        self._retention_arm = arm
        self._retention_quality.observe(initial_observation, stage=self.stage)

    def begin_world_pose_gate(
        self,
        body_name: str,
        contract: dict[str, Any],
    ) -> None:
        body = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name))
        source = np.asarray(contract["source_bread_rotation"], dtype=float)
        target = np.asarray(contract["target_bread_rotation"], dtype=float)
        carry_targets = {
            str(stage): np.asarray(rotation, dtype=float)
            for stage, rotation in contract.get(
                "carry_stage_target_rotations", {}
            ).items()
        }
        limits = (
            float(contract["runtime_transport_limit_deg"]),
            float(contract["placement_limit_deg"]),
        )
        if (
            body < 0
            or source.shape != (3, 3)
            or target.shape != (3, 3)
            or any(rotation.shape != (3, 3) for rotation in carry_targets.values())
        ):
            raise ValueError("invalid world-pose runtime contract")
        if (
            not np.all(np.isfinite(source))
            or not np.all(np.isfinite(target))
            or any(
                not np.all(np.isfinite(rotation))
                for rotation in carry_targets.values()
            )
        ):
            raise ValueError("world-pose runtime contract must be finite")
        if any(not math.isfinite(value) or value <= 0.0 for value in limits):
            raise ValueError("world-pose runtime limits must be positive")
        self._world_pose_body = body
        self._world_pose_source = source
        self._world_pose_target = target
        self._world_pose_carry_targets = carry_targets
        self._world_pose_transport_limit_deg = limits[0]
        self._world_pose_placement_limit_deg = limits[1]

    def world_pose_failure(self) -> dict[str, Any] | None:
        return self._world_pose_failure

    def world_pose_summary(self) -> dict[str, Any]:
        return {
            "sample_count": self._world_pose_samples,
            "maximum_error_deg": self._world_pose_maximum_error_deg,
            "failure": self._world_pose_failure,
        }

    def end_world_pose_gate(self) -> None:
        self._world_pose_body = None

    def _observe_world_pose(self) -> None:
        if self._world_pose_body is None or self._world_pose_failure:
            return
        normalized = self.stage.lower().replace("-", "_").removeprefix("bread_")
        if normalized.startswith("placement_alignment_"):
            return
        carry_target = self._world_pose_carry_targets.get(normalized)
        source_stage = (
            normalized == "source_clearance"
            or normalized == "lift"
            or normalized == "source_departure"
            or (
                normalized.startswith("lift_")
                and normalized.removeprefix("lift_").isdecimal()
            )
        )
        target_stage = (
            normalized == "insertion_hover"
            or normalized.startswith("insertion_")
            or normalized == "release"
        )
        if not source_stage and not target_stage and carry_target is None:
            return
        target = (
            carry_target
            if carry_target is not None
            else self._world_pose_source if source_stage else self._world_pose_target
        )
        live = np.asarray(self.data.xmat[self._world_pose_body], dtype=float).reshape(
            3, 3
        )
        relative = target.T @ live
        cosine = np.clip((float(np.trace(relative)) - 1.0) / 2.0, -1.0, 1.0)
        error_deg = math.degrees(math.acos(cosine))
        limit_deg = (
            self._world_pose_transport_limit_deg
            if source_stage or carry_target is not None
            else self._world_pose_placement_limit_deg
        )
        self._world_pose_samples += 1
        self._world_pose_maximum_error_deg = max(
            self._world_pose_maximum_error_deg,
            error_deg,
        )
        if error_deg > limit_deg:
            self._world_pose_failure = {
                "stage": self.stage,
                "value_deg": error_deg,
                "limit_deg": limit_deg,
                "sample_count": self._world_pose_samples,
            }

    def end_retention(self) -> dict[str, Any]:
        summary = self._retention_quality.to_dict()
        self._retained_body = None
        self._retained_body_name = None
        self._retention_arm = None
        return summary

    def begin_insertion_trace(self, body_name: str) -> None:
        self._insertion_body = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        )
        self._insertion_positions = []
        self._insertion_rotations = []
        self._capture_insertion_pose()

    def end_insertion_trace(
        self,
    ) -> tuple[list[list[float]], list[list[list[float]]]]:
        self._insertion_body = None
        return (
            list(self._insertion_positions),
            list(self._insertion_rotations),
        )

    def before_step(self, data: mujoco.MjData) -> None:
        callback = getattr(self.downstream, "before_step", None)
        if callback is not None:
            callback(data)

    def _observe_entry_pad_axis(self) -> None:
        """Sample the live axis at gated boundaries and every control frame.

        ``set_stage`` supplies the endpoint sample before a gated outgoing
        edge, while ``capture`` supplies the servo trajectory samples.
        """

        if not bread_entry_pad_axis_gate_required(self.stage):
            return
        if self._entry_pad_axis_arm is None or self._entry_pad_axis_body_name is None:
            self._entry_pad_axis.fail_unavailable(stage=self.stage)
            return
        try:
            alignment = pad_axis_alignment(
                self._entry_pad_axis_arm.pad_axis(),
                bread_thickness_axis(
                    self._entry_pad_axis_arm,
                    self._entry_pad_axis_body_name,
                ),
            )
        except (KeyError, RuntimeError, ValueError):
            self._entry_pad_axis.fail_unavailable(stage=self.stage)
            return
        self._entry_pad_axis.observe(alignment, stage=self.stage)

    def _robot_body_ids(self) -> set[int]:
        base = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base"))
        result: set[int] = set()
        for body in range(self.model.nbody):
            cursor = body
            while cursor > 0:
                if cursor == base:
                    result.add(body)
                    break
                cursor = int(self.model.body_parentid[cursor])
        return result

    def _observe_bread_contact(self) -> None:
        if self.active_bread is None:
            return
        body = int(
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"toaster_bread_{self.active_bread}",
            )
        )
        robot_bodies = self._robot_body_ids()
        retained_contact = False
        for contact in self.data.contact:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            if body not in {body1, body2}:
                continue
            other = body2 if body1 == body else body1
            if other in robot_bodies:
                retained_contact = True
                self.active_bread_maximum_penetration_m = max(
                    self.active_bread_maximum_penetration_m,
                    max(0.0, -float(contact.dist)),
                )
        if self._retained_body is not None and not self.stage.endswith("release"):
            self._retention.observe(
                has_robot_contact=retained_contact,
                stage=self.stage,
            )
            assert self._retention_arm is not None
            assert self._retained_body_name is not None
            observation = observe_acquisition(
                self._retention_arm,
                self._retained_body_name,
                contact_close_succeeded=True,
                maximum_penetration_m=self.active_bread_maximum_penetration_m,
            )
            self._retention_quality.observe(observation, stage=self.stage)

    def _record_unexpected_contacts(
        self,
        rows: tuple[dict[str, Any], ...],
    ) -> None:
        for row in rows:
            contact_kind = str(row.get("contact_kind", "robot_environment"))
            moving_geom = str(
                row.get("robot_geom", row.get("attached_geom", "unknown"))
            )
            key = (self.stage, contact_kind, moving_geom, str(row["other_geom"]))
            if key not in self._unexpected_keys:
                self._unexpected_keys.add(key)
                self.unexpected_contacts.append(row)

    def _capture_insertion_pose(self) -> None:
        if self._insertion_body is None:
            return
        rotation = np.asarray(
            self.data.xmat[self._insertion_body], dtype=float
        ).reshape(3, 3)
        self._insertion_positions.append(
            self.data.xpos[self._insertion_body].astype(float).tolist()
        )
        self._insertion_rotations.append(rotation.tolist())

    def capture(self, data: mujoco.MjData) -> None:
        self._observe_entry_pad_axis()
        self._observe_world_pose()
        self._observe_bread_contact()
        if (
            self.stage.startswith("bread_insertion_")
            and self.stage != "bread_insertion_hover"
        ) or self.stage == "bread_release":
            self._capture_insertion_pose()
        self._record_unexpected_contacts(
            unexpected_robot_contacts(
                self.model,
                data,
                stage=self.stage,
                target=self.target,
                active_bread_target=self.active_bread,
            )
        )
        if self._retained_body_name is not None:
            if self.active_bread_step is None:
                raise RuntimeError("retained bread is missing its transfer contract")
            self._record_unexpected_contacts(
                unexpected_attached_body_environment_contacts(
                    self.model,
                    data,
                    attached_body_name=self._retained_body_name,
                    allowed_environment_geom_names=(
                        bread_environment_geom_names_for_stage(
                            self.active_bread_step,
                            self.stage,
                            completed_breads=self.completed_breads,
                        )
                    ),
                    stage=self.stage,
                    target=self.target,
                )
            )
        self.downstream.capture(data)


@dataclass(frozen=True)
class ExecutionResult:
    task_id: str
    success: bool
    failure_reason: str | None
    initialized_count: int
    home_count: int
    object_reset_count: int
    primitive_results: tuple[PrimitiveExecutionResult, ...]
    completed_step_count: int
    unexpected_contacts: tuple[dict[str, Any], ...]
    pre_release_loss: bool
    pre_release_loss_stage: str | None
    final_evaluation: dict[str, Any]
    home_qpos_error_rad: float
    home_ctrl_error_rad: float
    runtime_replan_failure: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["primitive_results"] = [
            item.to_dict() for item in self.primitive_results
        ]
        return payload


def _move_home_suffix(
    arm: Arm,
    waypoints: tuple[Any, ...],
    monitor: ExecutionMonitor,
) -> int:
    count = 0
    for waypoint in waypoints:
        monitor.set_stage(waypoint.stage, target=None, step_index=None)
        target = np.asarray(waypoint.qpos_rad, dtype=float)
        contacts = unexpected_robot_contacts_along_edge(
            arm.m,
            arm.d,
            arm.qadr,
            arm.qpos(),
            target,
            stage=waypoint.stage,
            target=None,
        )
        if contacts:
            raise RuntimeError("live_return_home_edge_collision")
        maximum_delta = float(np.max(np.abs(target - arm.d.ctrl[arm.aids])))
        frames = max(20, math.ceil(maximum_delta / MAX_JOINT_DELTA_PER_FRAME_RAD))
        hold = arm.action_hold_frames
        frames = math.ceil(frames / hold) * hold
        arm.move_ctrl(target, frames=frames)
        count += int(waypoint.stage == "return_home")
    arm.step_frames(FINAL_SETTLE_FRAMES)
    return count


def execute_plan(
    env: ToasterEnv,
    plan: TaskPlan,
    *,
    spec: TaskSpec | None = None,
    recorder: Any | None = None,
) -> ExecutionResult:
    """Execute one complete atomic task with one initialization and one home."""

    if spec is None:
        spec = get_task(plan.task_id)
    if plan.task_id != spec.task_id:
        raise ValueError("plan and task spec ids differ")
    if plan.instruction != spec.instruction:
        raise ValueError("plan instruction differs from task spec")
    if plan.initial_profile != spec.initial_profile:
        raise ValueError("plan initial profile differs from task spec")
    scene = env.scene
    if getattr(env, "instance", None) != instance_for_task(spec, scene=scene):
        raise ValueError("environment instance differs from task spec")
    expected_start = np.asarray(env.initial_qpos(), dtype=float)
    planned_start = np.asarray(plan.start_qpos_rad, dtype=float)
    if not np.array_equal(planned_start, expected_start):
        raise ValueError("plan start qpos differs from environment initial qpos")
    if tuple(item.step for item in plan.primitive_plans) != spec.steps:
        raise ValueError("plan primitive sequence differs from task spec")
    initial_reset_generation = int(getattr(env, "reset_generation", 0))
    initial_state = capture_task_state(env)
    monitor = ExecutionMonitor(env, recorder)
    arm = Arm(env.model, env.data, monitor, action_hold_frames=2)
    monitor.set_stage("initialize", target=None, step_index=None)
    arm.init_rest(settle=INITIAL_SETTLE_FRAMES, pose=np.asarray(plan.start_qpos_rad))
    initialized_count = 1
    primitive_results: list[PrimitiveExecutionResult] = []
    completed_steps = []
    failure_reason: str | None = None
    runtime_replan_failure: dict[str, Any] | None = None

    for step_index, step in enumerate(spec.steps):
        try:
            primitive = plan_primitive(
                env,
                step,
                step_index,
                arm.qpos(),
            )
        except PlanningError as error:
            bread_body = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"toaster_bread_{step.bread}" if isinstance(step, BreadTransfer) else "",
            )
            runtime_replan_failure = {
                **error.to_dict(),
                "step_index": step_index,
                "robot_qpos_rad": arm.qpos().tolist(),
                "bread_position_m": (
                    None
                    if bread_body < 0
                    else np.asarray(env.data.xpos[bread_body], dtype=float).tolist()
                ),
                "bread_rotation": (
                    None
                    if bread_body < 0
                    else np.asarray(env.data.xmat[bread_body], dtype=float)
                    .reshape(3, 3)
                    .tolist()
                ),
            }
            stage = error.details.get("stage")
            suffix = "" if stage is None else f"@{stage}"
            contacts = error.details.get("goal_contacts")
            if isinstance(contacts, list) and contacts:
                contact = contacts[0]
                if isinstance(contact, dict):
                    moving = contact.get("robot_geom", contact.get("geom1", "unknown"))
                    other = contact.get("other_geom", contact.get("geom2", "unknown"))
                    suffix += f"[{moving}~{other}]"
            failure_reason = f"runtime_replan_failed:{error.reason}{suffix}"
            break
        except (RuntimeError, ValueError) as error:
            failure_reason = f"runtime_replan_failed:{type(error).__name__}"
            break
        result = execute_primitive(env, arm, primitive, monitor)
        primitive_results.append(result)
        if not result.success:
            failure_reason = result.failure_reason or "primitive_failed"
            break
        completed_steps.append(primitive.step)
        record_completed_step = getattr(monitor, "record_completed_step", None)
        if record_completed_step is not None:
            record_completed_step(primitive.step)

    pre_home_reset_count = max(
        0,
        int(getattr(env, "reset_generation", initial_reset_generation))
        - initial_reset_generation,
    )
    if failure_reason is None and len(completed_steps) != len(spec.steps):
        failure_reason = "primitive_failed"
    if failure_reason is None and monitor.pre_release_loss:
        failure_reason = "bread_lost_before_release"
    if failure_reason is None and monitor.unexpected_contacts:
        failure_reason = "unexpected_robot_contact"
    if failure_reason is None and pre_home_reset_count:
        failure_reason = "object_reset_during_episode"
    if failure_reason is None:
        pre_home_state = capture_task_state(env)
        if not preservation_metrics(initial_state, pre_home_state, spec)["success"]:
            failure_reason = "non_target_state_changed"

    home_count = 0
    if failure_reason is None:
        try:
            home_waypoints = plan_return_home(env, arm.qpos())
        except (RuntimeError, ValueError) as error:
            failure_reason = f"return_home_planning_failed:{type(error).__name__}"
        else:
            try:
                home_count = _move_home_suffix(arm, home_waypoints, monitor)
            except RuntimeError as error:
                failure_reason = f"return_home_execution_failed:{type(error).__name__}"
    home = np.asarray(env.initial_qpos(), dtype=float)
    home_qpos_error = float(np.max(np.abs(arm.qpos() - home)))
    home_ctrl_error = float(np.max(np.abs(env.data.ctrl[arm.aids] - home)))
    object_reset_count = max(
        0,
        int(getattr(env, "reset_generation", initial_reset_generation))
        - initial_reset_generation,
    )
    final_evaluation = evaluate_task(
        env,
        spec,
        initial_state=initial_state,
        completed_steps=completed_steps,
        unexpected_contacts=monitor.unexpected_contacts,
        object_reset_count=object_reset_count,
    )
    if failure_reason is None and object_reset_count:
        failure_reason = "object_reset_during_episode"
    if failure_reason is None and monitor.pre_release_loss:
        failure_reason = "bread_lost_before_release"
    if failure_reason is None and monitor.unexpected_contacts:
        failure_reason = "unexpected_robot_contact"
    if failure_reason is None and not final_evaluation["success"]:
        failure_reason = final_evaluation["failure_reason"] or "task_evaluation_failed"
    success = bool(
        failure_reason is None
        and initialized_count == 1
        and home_count == 1
        and len(completed_steps) == len(spec.steps)
        and final_evaluation["success"]
    )
    return ExecutionResult(
        task_id=spec.task_id,
        success=success,
        failure_reason=failure_reason,
        initialized_count=initialized_count,
        home_count=home_count,
        object_reset_count=object_reset_count,
        primitive_results=tuple(primitive_results),
        completed_step_count=len(completed_steps),
        unexpected_contacts=tuple(monitor.unexpected_contacts),
        pre_release_loss=monitor.pre_release_loss,
        pre_release_loss_stage=monitor.pre_release_loss_stage,
        final_evaluation=final_evaluation,
        home_qpos_error_rad=home_qpos_error,
        home_ctrl_error_rad=home_ctrl_error,
        runtime_replan_failure=runtime_replan_failure,
    )


__all__ = ["ExecutionMonitor", "ExecutionResult", "execute_plan"]
