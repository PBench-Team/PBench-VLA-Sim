"""Serializable planning results shared by planner, execution, Web, and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GraspCandidate:
    block_id: str
    shape: str
    candidate_id: str
    local_point_m: tuple[float, float, float]
    local_pinch_axis: tuple[float, float, float]
    world_point_m: tuple[float, float, float]
    world_pinch_axis: tuple[float, float, float]
    required_opening_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "shape": self.shape,
            "candidate_id": self.candidate_id,
            "local_point_m": list(self.local_point_m),
            "local_pinch_axis": list(self.local_pinch_axis),
            "world_point_m": list(self.world_point_m),
            "world_pinch_axis": list(self.world_pinch_axis),
            "required_opening_m": self.required_opening_m,
        }


@dataclass(frozen=True)
class PlacementCandidate:
    block_id: str
    target_box_id: str
    center_m: tuple[float, float, float]
    yaw_rad: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "target_box_id": self.target_box_id,
            "center_m": list(self.center_m),
            "yaw_rad": self.yaw_rad,
        }


@dataclass(frozen=True)
class JointWaypoint:
    stage: str
    qpos_rad: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "qpos_rad": list(self.qpos_rad)}


@dataclass(frozen=True)
class ObjectPlan:
    block_id: str
    target_box_id: str
    grasp: GraspCandidate
    placement: PlacementCandidate
    waypoints: tuple[JointWaypoint, ...]
    joint_path_length: float
    grasp_success_probability: float
    grasp_reliability_attempts: int
    grasp_reliability_source: str
    grasp_position_residual_m: float = 0.0
    grasp_pinch_axis_score: float = 1.0
    grasp_approach_error_rad: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "target_box_id": self.target_box_id,
            "grasp": self.grasp.to_dict(),
            "placement": self.placement.to_dict(),
            "waypoints": [waypoint.to_dict() for waypoint in self.waypoints],
            "joint_path_length": self.joint_path_length,
            "grasp_success_probability": self.grasp_success_probability,
            "grasp_reliability_attempts": self.grasp_reliability_attempts,
            "grasp_reliability_source": self.grasp_reliability_source,
            "grasp_position_residual_m": self.grasp_position_residual_m,
            "grasp_pinch_axis_score": self.grasp_pinch_axis_score,
            "grasp_approach_error_rad": self.grasp_approach_error_rad,
        }


@dataclass(frozen=True)
class EpisodePlan:
    object_plans: tuple[ObjectPlan, ...]
    placement_targets: dict[str, PlacementCandidate]
    total_joint_path_length: float
    explored_order_states: int
    placement_option_index: int = 0
    estimated_grasp_success_probability: float = 1.0
    final_waypoints: tuple[JointWaypoint, ...] = ()
    planning_metrics: dict[str, Any] = field(default_factory=dict)
    transition_mode: str = "continuous"

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": True,
            "object_order": [plan.block_id for plan in self.object_plans],
            "object_plans": [plan.to_dict() for plan in self.object_plans],
            "placement_targets": {
                block_id: placement.to_dict()
                for block_id, placement in self.placement_targets.items()
            },
            "final_waypoints": [
                waypoint.to_dict() for waypoint in self.final_waypoints
            ],
            "total_joint_path_length": self.total_joint_path_length,
            "placement_option_index": self.placement_option_index,
            "estimated_grasp_success_probability": self.estimated_grasp_success_probability,
            "explored_order_states": self.explored_order_states,
            "planning_metrics": dict(self.planning_metrics),
            "transition_mode": self.transition_mode,
        }


@dataclass(frozen=True)
class PlanningFailure:
    reason: str
    details: dict[str, Any]
    planning_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": False,
            "reason": self.reason,
            "details": self.details,
            "planning_metrics": dict(self.planning_metrics),
        }


__all__ = [
    "EpisodePlan",
    "GraspCandidate",
    "JointWaypoint",
    "ObjectPlan",
    "PlacementCandidate",
    "PlanningFailure",
]
