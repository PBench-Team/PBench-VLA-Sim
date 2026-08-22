"""Serializable plans shared by the toaster planner and executor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from tasks.toaster.catalog import PrimitiveStep


def _finite_tuple(
    values: object,
    length: int,
    field_name: str,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{field_name} must contain {length} finite values")
    try:
        result = tuple(float(value) for value in values)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field_name} must contain {length} finite values"
        ) from error
    if len(result) != length or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{field_name} must contain {length} finite values")
    return result


@dataclass(frozen=True)
class JointWaypoint:
    """One absolute SO101 joint target, including the gripper joint."""

    stage: str
    qpos_rad: tuple[float, float, float, float, float, float]
    reference_target_m: tuple[float, float, float] | None = None
    motion_axis: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("waypoint stage must be a non-empty string")
        qpos = _finite_tuple(self.qpos_rad, 6, "waypoint qpos_rad")
        object.__setattr__(self, "qpos_rad", qpos)
        if self.reference_target_m is not None:
            object.__setattr__(
                self,
                "reference_target_m",
                _finite_tuple(
                    self.reference_target_m,
                    3,
                    "waypoint reference_target_m",
                ),
            )
        if self.motion_axis is not None:
            axis = _finite_tuple(self.motion_axis, 3, "waypoint motion_axis")
            norm = math.sqrt(sum(value * value for value in axis))
            if norm <= 1e-9:
                raise ValueError("waypoint motion_axis must be non-zero")
            object.__setattr__(
                self,
                "motion_axis",
                tuple(value / norm for value in axis),
            )

    @property
    def qpos(self) -> tuple[float, ...]:
        """Compatibility spelling used by lightweight executors."""

        return self.qpos_rad

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "stage": self.stage,
            "qpos_rad": list(self.qpos_rad),
        }
        if self.reference_target_m is not None:
            result["reference_target_m"] = list(self.reference_target_m)
        if self.motion_axis is not None:
            result["motion_axis"] = list(self.motion_axis)
        return result


@dataclass(frozen=True)
class PrimitivePlan:
    """A collision-checked primitive beginning at the preceding real state."""

    step_index: int
    step: PrimitiveStep
    waypoints: tuple[JointWaypoint, ...]
    target_body: str | None
    target_position_m: tuple[float, float, float]
    motion_axis: tuple[float, float, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.step_index < 0:
            raise ValueError("step_index must be non-negative")
        if not self.waypoints:
            raise ValueError("primitive plan must contain at least one waypoint")
        if not all(isinstance(item, JointWaypoint) for item in self.waypoints):
            raise ValueError("primitive waypoints must be JointWaypoint values")
        object.__setattr__(
            self,
            "target_position_m",
            _finite_tuple(self.target_position_m, 3, "target_position_m"),
        )
        axis = _finite_tuple(self.motion_axis, 3, "motion_axis")
        norm = math.sqrt(sum(value * value for value in axis))
        if norm <= 1e-9:
            raise ValueError("motion_axis must be non-zero")
        object.__setattr__(
            self,
            "motion_axis",
            tuple(value / norm for value in axis),
        )
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))

    @property
    def kind(self) -> str:
        return self.step.kind

    @property
    def start_qpos_rad(self) -> tuple[float, ...]:
        return self.waypoints[0].qpos_rad

    @property
    def final_qpos_rad(self) -> tuple[float, ...]:
        return self.waypoints[-1].qpos_rad

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "step": self.step.to_dict(),
            "waypoints": [waypoint.to_dict() for waypoint in self.waypoints],
            "target_body": self.target_body,
            "target_position_m": list(self.target_position_m),
            "motion_axis": list(self.motion_axis),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class TaskPlan:
    """Ordered primitive plans plus the sole, task-level return-home suffix."""

    task_id: str
    instruction: str
    initial_profile: str
    start_qpos_rad: tuple[float, float, float, float, float, float]
    primitive_plans: tuple[PrimitivePlan, ...]
    final_waypoints: tuple[JointWaypoint, ...]
    total_joint_path_length: float
    planning_metrics: dict[str, Any] = field(default_factory=dict)
    transition_mode: str = "continuous"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "start_qpos_rad",
            _finite_tuple(self.start_qpos_rad, 6, "start_qpos_rad"),
        )
        if not self.primitive_plans:
            raise ValueError("task plan must contain at least one primitive plan")
        if not self.final_waypoints:
            raise ValueError("task plan must contain return-home waypoints")
        if not math.isfinite(self.total_joint_path_length):
            raise ValueError("total_joint_path_length must be finite")
        if self.total_joint_path_length < 0.0:
            raise ValueError("total_joint_path_length must be non-negative")
        if self.transition_mode != "continuous":
            raise ValueError("toaster plans only support continuous transitions")
        object.__setattr__(self, "planning_metrics", dict(self.planning_metrics))

    @property
    def primitives(self) -> tuple[PrimitivePlan, ...]:
        return self.primitive_plans

    @property
    def ordered_primitives(self) -> tuple[PrimitivePlan, ...]:
        return self.primitive_plans

    @property
    def home_waypoints(self) -> tuple[JointWaypoint, ...]:
        return self.final_waypoints

    @property
    def waypoints(self) -> tuple[JointWaypoint, ...]:
        return tuple(
            waypoint
            for primitive in self.primitive_plans
            for waypoint in primitive.waypoints
        ) + self.final_waypoints

    @property
    def final_qpos_rad(self) -> tuple[float, ...]:
        return self.final_waypoints[-1].qpos_rad

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": True,
            "task_id": self.task_id,
            "instruction": self.instruction,
            "initial_profile": self.initial_profile,
            "start_qpos_rad": list(self.start_qpos_rad),
            "primitive_plans": [item.to_dict() for item in self.primitive_plans],
            "final_waypoints": [item.to_dict() for item in self.final_waypoints],
            "total_joint_path_length": self.total_joint_path_length,
            "planning_metrics": dict(self.planning_metrics),
            "transition_mode": self.transition_mode,
        }


class PlanningError(RuntimeError):
    """Structured planning rejection suitable for S2 reports."""

    def __init__(self, reason: str, details: dict[str, Any] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.details = {} if details is None else dict(details)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": False,
            "reason": self.reason,
            "details": dict(self.details),
        }


__all__ = [
    "JointWaypoint",
    "PlanningError",
    "PrimitivePlan",
    "TaskPlan",
]
