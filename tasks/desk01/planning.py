"""Geometry-aware grasp, placement, ordering, and kinematic planning for desk01.

This is an offline scripted expert planner: it consumes the exact MuJoCo state,
never estimates object poses from images, and returns a reproducible plan plus
structured rejection reasons.  Execution remains separate so failed plans
cannot partially mutate a dataset episode.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.assets.desk.model import (
    BLOCK_SPECS,
    BOX_FLOOR_M,
    BoxInstance,
    box_opening_m,
)
from tasks.common.arm import Arm
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01.layout import (
    AssetPlacement,
    placement_corners,
    placements_overlap,
)
from tasks.desk01.grasp_reliability import estimate_grasp_reliability

PREGRASP_HEIGHT_M = 0.080
CARRY_HEIGHT_M = 0.130
SAFE_ROUTE_HEIGHT_M = 0.155
CARRY_CARTESIAN_STEP_M = 0.060
CARRY_AXIS_STEP_RAD = math.radians(30.0)
# Release above the 60 mm rim far enough for the wrist camera and jaw backs to
# stay outside small boxes; the block then settles the remaining 30 mm.
RELEASE_OBJECT_CENTER_Z_M = 0.060
CUBOID_SMALL_BOX_RELEASE_OBJECT_CENTER_Z_M = 0.070
L_BLOCK_SMALL_BOX_RELEASE_OBJECT_CENTER_Z_M = 0.070
OPEN_GRIPPER_PCT = 45.0
CLOSED_GRIPPER_PCT = 5.0
# The L block is exactly 80 mm across its long footprint and the small-box
# opening is exactly 80 mm.  Keep zero geometric inset here; the later MuJoCo
# rim/gripper collision check decides whether a concrete motion is feasible.
PLACE_EDGE_CLEARANCE_M = 0.0
PLACE_PAIR_CLEARANCE_M = 0.008
MAX_PLACEMENT_PLAN_ATTEMPTS = 4
JOINT_COLLISION_STEP_RAD = 0.020
IK_POSITION_LIMIT_M = 0.010
# The TCP-to-static-pad correction is coupled to wrist roll.  Four iterations
# are needed for near-workspace grasps to converge without relaxing IK limits.
IK_REFERENCE_CORRECTION_STEPS = 4
# SO101 is 5-DOF before the gripper: at workspace edges the best reachable top
# approach is not perfectly vertical.  The exact collision checker remains the
# safety gate, while IK accepts a tilted approach up to 70°.
IK_APPROACH_LIMIT_RAD = math.radians(70.0)
PINCH_AXIS_SCORE_MIN = 0.75
GRASP_APPROACH_LIMIT_RAD = math.radians(45.0)
GRASP_PINCH_AXIS_SCORE_MIN = 0.90
GRASP_Z_OFFSET_M = 0.004
GRASP_FACE_CLEARANCE_M = 0.001
# Pickup-only margin for open static-jaw tracking error.  Held-object placement
# geometry continues to use GRASP_FACE_CLEARANCE_M.
PICK_FACE_CLEARANCE_M = 0.004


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


def pick_fixed_pad_target(grasp: GraspCandidate) -> np.ndarray:
    """Return the open static-pad target with pickup-only safety clearance."""
    point = np.asarray(grasp.world_point_m)
    axis = np.asarray(grasp.world_pinch_axis)
    return point - (
        grasp.required_opening_m / 2.0 + PICK_FACE_CLEARANCE_M
    ) * axis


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
    transition_mode: str = "return_to_transit"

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
            "estimated_grasp_success_probability": (
                self.estimated_grasp_success_probability
            ),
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


@dataclass
class _PlanningStats:
    ik_solve_calls: int = 0
    placement_entry_checks: int = 0
    object_plan_calls: int = 0
    candidate_full_plans: int = 0
    placement_options_tried: int = 0
    explored_order_states: int = 0
    fallback_replans: int = 0
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ik_solve_calls": self.ik_solve_calls,
            "placement_entry_checks": self.placement_entry_checks,
            "object_plan_calls": self.object_plan_calls,
            "candidate_full_plans": self.candidate_full_plans,
            "placement_options_tried": self.placement_options_tried,
            "explored_order_states": self.explored_order_states,
            "fallback_replans": self.fallback_replans,
            "timings_s": dict(self.timings_s),
        }


def _with_planning_metrics(
    result: EpisodePlan | PlanningFailure,
    stats: _PlanningStats,
) -> EpisodePlan | PlanningFailure:
    return replace(result, planning_metrics=stats.to_dict())


def _block_by_name(env, block_id: str):
    for block in env.blocks:
        if block.name == block_id:
            return block
    raise KeyError(block_id)


def _box_by_name(env, box_id: str) -> BoxInstance:
    for box in env.boxes:
        if box.name == box_id:
            return box
    raise KeyError(box_id)


def _release_object_center_z_m(block, box: BoxInstance) -> float:
    if block.shape == "cuboid" and box.kind == "small":
        return CUBOID_SMALL_BOX_RELEASE_OBJECT_CENTER_Z_M
    if block.shape == "l_block" and box.kind == "small":
        return L_BLOCK_SMALL_BOX_RELEASE_OBJECT_CENTER_Z_M
    return RELEASE_OBJECT_CENTER_Z_M


def _local_grasp_library(
    shape: str,
    profile: str = "production",
) -> tuple[
    tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...
]:
    if profile not in {"production", "expanded_v2"}:
        raise ValueError(f"unsupported grasp profile {profile!r}")
    if profile == "expanded_v2":
        z_offsets = (0.0, 0.004, 0.008)
        if shape == "cube":
            return tuple(
                (
                    f"axis_{axis}_offset_{offset_mm:+d}mm_height_{height_mm:+d}mm",
                    (
                        0.0 if axis == "x" else offset_mm / 1000.0,
                        offset_mm / 1000.0 if axis == "x" else 0.0,
                        height_m,
                    ),
                    (1.0, 0.0, 0.0)
                    if axis == "x"
                    else (0.0, 1.0, 0.0),
                    0.030,
                )
                for axis in ("x", "y")
                for offset_mm in (-6, 0, 6)
                for height_mm, height_m in zip(
                    (0, 4, 8),
                    z_offsets,
                    strict=True,
                )
            )
        if shape == "cuboid":
            short_axis = tuple(
                (
                    f"short_axis_x_offset_{offset_mm:+d}mm_height_{height_mm:+d}mm",
                    (0.0, offset_mm / 1000.0, height_m),
                    (1.0, 0.0, 0.0),
                    0.030,
                )
                for offset_mm in (-15, 0, 15)
                for height_mm, height_m in zip(
                    (0, 4, 8),
                    z_offsets,
                    strict=True,
                )
            )
            long_axis = tuple(
                (
                    f"long_axis_y_offset_{offset_mm:+d}mm_height_{height_mm:+d}mm",
                    (offset_mm / 1000.0, 0.0, height_m),
                    (0.0, 1.0, 0.0),
                    0.050,
                )
                for offset_mm in (-6, 0, 6)
                for height_mm, height_m in zip(
                    (0, 4, 8),
                    z_offsets,
                    strict=True,
                )
            )
            return short_axis + long_axis
        if shape == "l_block":
            positions = (
                ("vertical_low", (-0.020, -0.002), (1.0, 0.0, 0.0)),
                ("vertical_mid", (-0.020, 0.014), (1.0, 0.0, 0.0)),
                ("vertical_high", (-0.020, 0.030), (1.0, 0.0, 0.0)),
                ("horizontal_mid", (0.002, -0.030), (0.0, 1.0, 0.0)),
                ("horizontal_tip", (0.018, -0.030), (0.0, 1.0, 0.0)),
            )
            return tuple(
                (
                    f"{name}_height_{height_mm:+d}mm",
                    (point_xy[0], point_xy[1], height_m),
                    axis,
                    0.020,
                )
                for name, point_xy, axis in positions
                for height_mm, height_m in zip(
                    (0, 4, 8),
                    z_offsets,
                    strict=True,
                )
            )
        raise ValueError(f"unsupported block shape {shape!r}")
    if shape == "cube":
        return (
            ("axis_x", (0.0, 0.0, GRASP_Z_OFFSET_M), (1.0, 0.0, 0.0), 0.030),
            ("axis_y", (0.0, 0.0, GRASP_Z_OFFSET_M), (0.0, 1.0, 0.0), 0.030),
        )
    if shape == "cuboid":
        return (
            (
                "short_y_neg",
                (0.0, -0.012, GRASP_Z_OFFSET_M),
                (1.0, 0.0, 0.0),
                0.030,
            ),
            (
                "short_center",
                (0.0, 0.0, GRASP_Z_OFFSET_M),
                (1.0, 0.0, 0.0),
                0.030,
            ),
            (
                "short_y_pos",
                (0.0, 0.012, GRASP_Z_OFFSET_M),
                (1.0, 0.0, 0.0),
                0.030,
            ),
            (
                "long_center",
                (0.0, 0.0, GRASP_Z_OFFSET_M),
                (0.0, 1.0, 0.0),
                0.050,
            ),
        )
    if shape == "l_block":
        return (
            (
                "vertical_low",
                (-0.020, -0.002, GRASP_Z_OFFSET_M),
                (1.0, 0.0, 0.0),
                0.020,
            ),
            (
                "vertical_mid",
                (-0.020, 0.014, GRASP_Z_OFFSET_M),
                (1.0, 0.0, 0.0),
                0.020,
            ),
            (
                "vertical_high",
                (-0.020, 0.030, GRASP_Z_OFFSET_M),
                (1.0, 0.0, 0.0),
                0.020,
            ),
            (
                "horizontal_mid",
                (0.002, -0.030, GRASP_Z_OFFSET_M),
                (0.0, 1.0, 0.0),
                0.020,
            ),
            (
                "horizontal_tip",
                (0.018, -0.030, GRASP_Z_OFFSET_M),
                (0.0, 1.0, 0.0),
                0.020,
            ),
        )
    raise ValueError(f"unsupported block shape {shape!r}")


def _signed_local_grasp_library(
    shape: str,
    profile: str = "production",
) -> tuple[
    tuple[str, tuple[float, float, float], tuple[float, float, float], float],
    ...,
]:
    """Expand each grasp line with either face serving as the fixed-jaw side."""
    result = []
    for candidate_id, point, axis, opening in _local_grasp_library(
        shape,
        profile,
    ):
        for suffix, sign in (("pos", 1.0), ("neg", -1.0)):
            direction = (
                f"fixed_{suffix}" if profile == "expanded_v2" else suffix
            )
            result.append(
                (
                    f"{candidate_id}_{direction}",
                    point,
                    tuple(sign * value for value in axis),
                    opening,
                )
            )
    return tuple(result)


def generate_grasp_candidates(
    env,
    block_id: str,
    *,
    profile: str = "production",
) -> tuple[GraspCandidate, ...]:
    """Transform a shape-local grasp library into the current world pose."""
    block = _block_by_name(env, block_id)
    body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, block_id)
    center = np.asarray(env.data.xpos[body], dtype=float)
    rotation = np.asarray(env.data.xmat[body], dtype=float).reshape(3, 3)
    out = []
    for candidate_id, local_point, local_axis, opening in _signed_local_grasp_library(
        block.shape,
        profile,
    ):
        world_point = center + rotation @ np.asarray(local_point, dtype=float)
        world_axis = rotation @ np.asarray(local_axis, dtype=float)
        world_axis[2] = 0.0
        world_axis /= np.linalg.norm(world_axis)
        out.append(
            GraspCandidate(
                block_id=block_id,
                shape=block.shape,
                candidate_id=candidate_id,
                local_point_m=local_point,
                local_pinch_axis=local_axis,
                world_point_m=tuple(float(value) for value in world_point),
                world_pinch_axis=tuple(float(value) for value in world_axis),
                required_opening_m=opening,
            )
        )
    return tuple(out)


def grasp_geometry_priority(grasp: GraspCandidate) -> int:
    """Prefer long, continuous faces after a candidate is feasible."""
    candidate_id = grasp.candidate_id
    if grasp.shape == "cuboid":
        return int(not candidate_id.startswith(("short_", "short_axis_")))
    if grasp.shape == "l_block":
        order = (
            "vertical_high",
            "vertical_mid",
            "vertical_low",
            "horizontal_tip",
            "horizontal_mid",
        )
        return next(
            (
                index
                for index, prefix in enumerate(order)
                if candidate_id.startswith(prefix)
            ),
            len(order),
        )
    return 0


def _target_grasp_priority(grasp: GraspCandidate, box: BoxInstance) -> int:
    """Apply D1 small-box evidence without changing other task rankings."""
    if grasp.shape != "l_block" or box.kind != "small":
        return grasp_geometry_priority(grasp)
    order = (
        "vertical_high_neg",
        "vertical_mid_neg",
        "horizontal_tip_neg",
        "vertical_mid_pos",
        "vertical_high_pos",
        "vertical_low_pos",
        "vertical_low_neg",
    )
    return next(
        (
            index
            for index, candidate_id in enumerate(order)
            if grasp.candidate_id == candidate_id
        ),
        len(order) + grasp_geometry_priority(grasp),
    )


def _axis_grid(low: float, high: float, step: float = 0.010) -> tuple[float, ...]:
    if low > high + 1e-12:
        return ()
    values = list(np.arange(low, high + step * 0.5, step, dtype=float))
    values.extend([low, high])
    if low <= 0.0 <= high:
        values.append(0.0)
    return tuple(
        sorted({round(float(value), 6) for value in values}, key=lambda x: abs(x))
    )


def _world_to_box_local(points: np.ndarray, box: BoxInstance) -> np.ndarray:
    c, s = math.cos(box.yaw_rad), math.sin(box.yaw_rad)
    world_to_local = np.array([[c, s], [-s, c]])
    return (
        np.asarray(points, dtype=float) - np.asarray(box.center_xy)
    ) @ world_to_local.T


def _placement_candidates_for_block(
    env,
    block_id: str,
    target_box_id: str,
) -> tuple[PlacementCandidate, ...]:
    block = _block_by_name(env, block_id)
    box = _box_by_name(env, target_box_id)
    attrs = {"id": block_id, "shape": block.shape}
    opening_half = box_opening_m(box.kind) / 2.0 - PLACE_EDGE_CLEARANCE_M
    z = BOX_FLOOR_M + float(BLOCK_SPECS[block.shape]["extent_m"][2]) / 2.0
    preserve_yaw = math.remainder(
        block.yaw_rad - box.yaw_rad,
        2.0 * math.pi,
    )
    if block.shape == "cube":
        relative_yaws = (preserve_yaw,)
    elif block.shape == "cuboid":
        # Keep both signed directions even though the footprint has 180°
        # symmetry: choosing the matching direction avoids rotating a held
        # block by pi during transport.
        relative_yaws = (
            preserve_yaw,
            0.0,
            math.pi / 2.0,
            math.pi,
            3.0 * math.pi / 2.0,
        )
    else:
        # Preserve the sampled orientation whenever the opening permits it;
        # otherwise try the four box-aligned L orientations.
        relative_yaws = (
            preserve_yaw,
            0.0,
            math.pi / 2.0,
            math.pi,
            3.0 * math.pi / 2.0,
        )
    candidates: list[PlacementCandidate] = []
    seen: set[tuple[float, float, float]] = set()
    for relative_yaw in relative_yaws:
        yaw = box.yaw_rad + relative_yaw
        origin = AssetPlacement(
            asset_id=block_id,
            role="block",
            center_m=(box.center_xy[0], box.center_xy[1], z),
            yaw_rad=yaw,
        )
        local_corners = np.vstack(
            [
                _world_to_box_local(corners, box)
                for corners in placement_corners(origin, attrs)
            ]
        )
        x_low = -opening_half[0] - float(local_corners[:, 0].min())
        x_high = opening_half[0] - float(local_corners[:, 0].max())
        y_low = -opening_half[1] - float(local_corners[:, 1].min())
        y_high = opening_half[1] - float(local_corners[:, 1].max())
        box_rotation = np.array(
            [
                [math.cos(box.yaw_rad), -math.sin(box.yaw_rad)],
                [math.sin(box.yaw_rad), math.cos(box.yaw_rad)],
            ]
        )
        for x, y in itertools.product(
            _axis_grid(x_low, x_high), _axis_grid(y_low, y_high)
        ):
            world_xy = np.asarray(box.center_xy) + box_rotation @ np.array([x, y])
            key = (
                round(float(world_xy[0]), 6),
                round(float(world_xy[1]), 6),
                round(yaw, 6),
            )
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                PlacementCandidate(
                    block_id=block_id,
                    target_box_id=target_box_id,
                    center_m=(float(world_xy[0]), float(world_xy[1]), z),
                    yaw_rad=float(yaw),
                )
            )
    candidates.sort(
        key=lambda item: (
            np.linalg.norm(
                np.asarray(item.center_m[:2]) - np.asarray(box.center_xy)
            ),
            abs(
                math.remainder(
                    item.yaw_rad - block.yaw_rad,
                    2.0 * math.pi,
                )
            ),
        )
    )
    return tuple(candidates)


def plan_box_placement_options(
    env,
    targets: dict[str, str | None],
    *,
    max_solutions: int = MAX_PLACEMENT_PLAN_ATTEMPTS,
    planning_stats: _PlanningStats | None = None,
) -> tuple[dict[str, PlacementCandidate], ...] | PlanningFailure:
    """Generate a small set of joint box packings with shared entry checks."""
    if max_solutions <= 0:
        raise ValueError("max_solutions must be positive")
    placed_targets = {
        block_id: box_id for block_id, box_id in targets.items() if box_id
    }
    by_box: dict[str, list[str]] = {}
    for block_id, box_id in placed_targets.items():
        by_box.setdefault(box_id, []).append(block_id)

    arm = Arm(env.model, env.data)
    checker = KinematicCollisionChecker(env, arm)
    entry_cache: dict[tuple[str, tuple[float, float, float], float], bool] = {}
    per_box_options: list[tuple[dict[str, PlacementCandidate], ...]] = []
    # Stable ordering makes the later round-robin combination reproducible.
    for box_id, block_ids in sorted(
        by_box.items(),
        key=lambda item: len(item[1]),
    ):
        candidate_map = {
            block_id: _placement_candidates_for_block(env, block_id, box_id)
            for block_id in block_ids
        }
        if any(not candidates for candidates in candidate_map.values()):
            return PlanningFailure(
                "no_box_placement_candidate",
                {
                    "box_id": box_id,
                    "candidate_counts": {
                        block_id: len(candidates)
                        for block_id, candidates in candidate_map.items()
                    },
                },
            )
        ordered = sorted(
            block_ids,
            key=lambda block_id: (
                len(candidate_map[block_id]),
                -float(
                    np.prod(
                        BLOCK_SPECS[_block_by_name(env, block_id).shape]["extent_m"][:2]
                    )
                ),
            ),
        )
        assigned: dict[str, PlacementCandidate] = {}
        solutions: list[dict[str, PlacementCandidate]] = []

        def yaw_diverse_candidates(
            block_id: str,
        ) -> tuple[PlacementCandidate, ...]:
            groups: dict[float, list[PlacementCandidate]] = {}
            for candidate in candidate_map[block_id]:
                groups.setdefault(
                    round(candidate.yaw_rad, 6),
                    [],
                ).append(candidate)
            return tuple(
                candidate
                for offset in range(max(map(len, groups.values())))
                for group in groups.values()
                if offset < len(group)
                for candidate in (group[offset],)
            )

        def candidate_is_valid(
            block_id: str,
            candidate: PlacementCandidate,
        ) -> bool:
            block = _block_by_name(env, block_id)
            attrs = {"id": block_id, "shape": block.shape}
            pose = AssetPlacement(
                asset_id=block_id,
                role="block",
                center_m=candidate.center_m,
                yaw_rad=candidate.yaw_rad,
            )
            for other_id, other_candidate in assigned.items():
                other = _block_by_name(env, other_id)
                other_pose = AssetPlacement(
                    asset_id=other_id,
                    role="block",
                    center_m=other_candidate.center_m,
                    yaw_rad=other_candidate.yaw_rad,
                )
                if placements_overlap(
                    pose,
                    attrs,
                    other_pose,
                    {"id": other_id, "shape": other.shape},
                    clearance_m=PLACE_PAIR_CLEARANCE_M,
                ):
                    return False
            entry_key = (
                block_id,
                candidate.center_m,
                round(candidate.yaw_rad, 9),
            )
            if entry_key not in entry_cache:
                entry_cache[entry_key] = _placement_entry_is_free(
                    env,
                    arm,
                    checker,
                    block_id,
                    candidate,
                    planning_stats=planning_stats,
                )
            return entry_cache[entry_key]

        def find_completion(index: int) -> dict[str, PlacementCandidate] | None:
            if index == len(ordered):
                return dict(assigned)
            block_id = ordered[index]
            if block_id in assigned:
                return find_completion(index + 1)
            for candidate in yaw_diverse_candidates(block_id):
                if not candidate_is_valid(block_id, candidate):
                    continue
                assigned[block_id] = candidate
                completion = find_completion(index + 1)
                del assigned[block_id]
                if completion is not None:
                    return completion
            return None

        legacy_solution_limit = min(4, max_solutions)

        def collect_legacy_solutions(index: int) -> bool:
            if index == len(ordered):
                solutions.append(dict(assigned))
                return len(solutions) >= legacy_solution_limit
            block_id = ordered[index]
            for candidate in candidate_map[block_id]:
                if not candidate_is_valid(block_id, candidate):
                    continue
                assigned[block_id] = candidate
                should_stop = collect_legacy_solutions(index + 1)
                del assigned[block_id]
                if should_stop:
                    return True
            return False

        collect_legacy_solutions(0)
        seen_solutions = {
            tuple(
                sorted(
                    (
                        block_id,
                        candidate.center_m,
                        round(candidate.yaw_rad, 9),
                    )
                    for block_id, candidate in solution.items()
                )
            )
            for solution in solutions
        }
        diversity_block_id = max(
            ordered,
            key=lambda block_id: (
                len(
                    {
                        round(candidate.yaw_rad, 6)
                        for candidate in candidate_map[block_id]
                    }
                ),
                float(
                    np.prod(
                        BLOCK_SPECS[
                            _block_by_name(env, block_id).shape
                        ]["extent_m"][:2]
                    )
                ),
            ),
        )
        for first_candidate in yaw_diverse_candidates(diversity_block_id):
            if len(solutions) >= max_solutions:
                break
            if not candidate_is_valid(diversity_block_id, first_candidate):
                continue
            assigned[diversity_block_id] = first_candidate
            completion = find_completion(0)
            del assigned[diversity_block_id]
            if completion is None:
                continue
            signature = tuple(
                sorted(
                    (
                        block_id,
                        candidate.center_m,
                        round(candidate.yaw_rad, 9),
                    )
                    for block_id, candidate in completion.items()
                )
            )
            if signature in seen_solutions:
                continue
            seen_solutions.add(signature)
            solutions.append(completion)
        if not solutions:
            return PlanningFailure(
                "box_packing_failed",
                {
                    "box_id": box_id,
                    "blocks": block_ids,
                    "candidate_counts": {
                        block_id: len(candidates)
                        for block_id, candidates in candidate_map.items()
                    },
                },
            )
        per_box_options.append(tuple(solutions))

    box_priority = sorted(
        range(len(per_box_options)),
        key=lambda box_index: (
            -len(
                {
                    tuple(
                        sorted(
                            (
                                block_id,
                                round(candidate.yaw_rad, 6),
                            )
                            for block_id, candidate in option.items()
                        )
                    )
                    for option in per_box_options[box_index]
                }
            ),
            -len(per_box_options[box_index]),
            box_index,
        ),
    )
    all_option_indices = sorted(
        itertools.product(
            *(range(len(options)) for options in per_box_options)
        ),
        key=lambda indices: (
            max(indices, default=0),
            sum(indices),
            tuple(-indices[index] for index in box_priority),
            indices,
        ),
    )
    option_indices = [tuple(0 for _ in per_box_options)]
    legacy_limit = min(4, max_solutions)
    for box_index in box_priority:
        for alternative_index in range(
            1,
            len(per_box_options[box_index]),
        ):
            indices = [0 for _ in per_box_options]
            indices[box_index] = alternative_index
            option_indices.append(tuple(indices))
            if len(option_indices) >= legacy_limit:
                break
        if len(option_indices) >= legacy_limit:
            break
    for box_index in box_priority:
        if len(per_box_options[box_index]) <= 1:
            continue
        indices = [0 for _ in per_box_options]
        indices[box_index] = 1
        candidate = tuple(indices)
        if candidate not in option_indices:
            option_indices.append(candidate)
    first_joint_alternative = tuple(
        int(len(options) > 1) for options in per_box_options
    )
    if (
        sum(first_joint_alternative) > 1
        and first_joint_alternative not in option_indices
    ):
        option_indices.append(first_joint_alternative)
    option_indices.extend(
        indices
        for indices in all_option_indices
        if indices not in option_indices
    )
    option_indices = option_indices[:max_solutions]

    combined = []
    for indices in option_indices:
        placement: dict[str, PlacementCandidate] = {}
        for options, option_index in zip(
            per_box_options,
            indices,
            strict=True,
        ):
            placement.update(options[option_index])
        combined.append(placement)
    return tuple(combined)


def plan_box_placements(
    env,
    targets: dict[str, str | None],
    *,
    solution_index: int = 0,
) -> dict[str, PlacementCandidate] | PlanningFailure:
    """Return one indexed joint packing; episode planning uses all options."""
    if solution_index < 0:
        raise ValueError("solution_index must be non-negative")
    options = plan_box_placement_options(
        env,
        targets,
        max_solutions=max(solution_index + 1, 1),
    )
    if isinstance(options, PlanningFailure):
        return options
    if solution_index >= len(options):
        return PlanningFailure(
            "box_packing_option_exhausted",
            {
                "solution_index": solution_index,
                "solutions_seen": len(options),
            },
        )
    return options[solution_index]


class KinematicCollisionChecker:
    """Check robot/environment contacts on copied kinematic configurations."""

    def __init__(self, env, arm: Arm):
        self.env = env
        self.model, self.data, self.arm = env.model, env.data, arm
        self.robot_bodies = self._robot_body_ids()
        self.pad_geoms = set(arm.pads["static"]) | set(arm.pads["moving"])

    def _robot_body_ids(self) -> set[int]:
        base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        result: set[int] = set()
        for body in range(self.model.nbody):
            cursor = body
            while cursor > 0:
                if cursor == base:
                    result.add(body)
                    break
                cursor = int(self.model.body_parentid[cursor])
        return result

    def _body_name(self, body: int) -> str:
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body) or (
            "world" if body == 0 else f"body_{body}"
        )

    def contacts(
        self,
        qpos: np.ndarray,
        *,
        pad_contact_body: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        saved = (self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy())
        try:
            self.data.qpos[self.arm.qadr] = qpos
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            collisions = []
            for contact in self.data.contact:
                if contact.dist >= 0.0:
                    continue
                geom1, geom2 = int(contact.geom1), int(contact.geom2)
                body1 = int(self.model.geom_bodyid[geom1])
                body2 = int(self.model.geom_bodyid[geom2])
                robot1, robot2 = body1 in self.robot_bodies, body2 in self.robot_bodies
                if not robot1 and not robot2:
                    continue
                if robot1 != robot2 and pad_contact_body is not None:
                    robot_geom = geom1 if robot1 else geom2
                    other_body = body2 if robot1 else body1
                    if (
                        robot_geom in self.pad_geoms
                        and self._body_name(other_body) == pad_contact_body
                    ):
                        continue
                collisions.append(
                    {
                        "geom1": mujoco.mj_id2name(
                            self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1
                        ),
                        "geom2": mujoco.mj_id2name(
                            self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2
                        ),
                        "depth_m": -float(contact.dist),
                    }
                )
            return tuple(collisions)
        finally:
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = saved
            mujoco.mj_forward(self.model, self.data)

    def edge_is_free(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        *,
        pad_contact_body: str | None = None,
    ) -> bool:
        steps = max(
            1,
            int(
                math.ceil(
                    float(np.max(np.abs(np.asarray(goal) - np.asarray(start))))
                    / JOINT_COLLISION_STEP_RAD
                )
            ),
        )
        return all(
            not self.contacts(
                (1.0 - alpha) * np.asarray(start) + alpha * np.asarray(goal),
                pad_contact_body=pad_contact_body,
            )
            for alpha in np.linspace(0.0, 1.0, steps + 1)
        )


def _grasp_reference_ids(model: mujoco.MjModel) -> tuple[int, int]:
    return tuple(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in ("fixed_jaw_box4", "moving_jaw_box2")
    )  # type: ignore[return-value]


def _pad_span_m(arm: Arm, grip_pct: float) -> float:
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    try:
        arm.d.qpos[arm.qadr[5]] = arm.grip_rad(grip_pct)
        mujoco.mj_forward(arm.m, arm.d)
        refs = _grasp_reference_ids(arm.m)
        return float(
            np.linalg.norm(arm.d.geom_xpos[refs[1]] - arm.d.geom_xpos[refs[0]])
        )
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _solve_grasp_center_pose(
    arm: Arm,
    target: np.ndarray,
    pinch_axis: np.ndarray,
    *,
    grip_pct: float,
    start_q: np.ndarray,
    position_limit_m: float = IK_POSITION_LIMIT_M,
    approach_limit_rad: float = IK_APPROACH_LIMIT_RAD,
    pinch_axis_score_min: float = PINCH_AXIS_SCORE_MIN,
    fixed_pad_reference: bool = False,
    signed_pinch_axis: bool = False,
    diagnostics: dict[str, Any] | None = None,
    planning_stats: _PlanningStats | None = None,
) -> tuple[np.ndarray, float, float, float] | None:
    """Solve a vertical pose for the physical pad midpoint or fixed pad.

    Picking uses the fixed pad as the reference.  The SO101 gripper is
    asymmetric: only the moving jaw travels, so holding the open-pad midpoint
    fixed while closing would push a block by roughly half the closing travel.
    """
    target = np.asarray(target, dtype=float)
    pinch_axis = np.asarray(pinch_axis, dtype=float)
    pinch_axis /= np.linalg.norm(pinch_axis)
    refs = _grasp_reference_ids(arm.m)
    saved = (arm.d.qpos.copy(), arm.d.qvel.copy(), arm.d.ctrl.copy())
    tcp_target = target.copy()
    seed = np.asarray(start_q, dtype=float)
    solution = None
    axis_score = 0.0
    roll: float | None = None
    try:
        for _ in range(IK_REFERENCE_CORRECTION_STEPS):
            if planning_stats is not None:
                planning_stats.ik_solve_calls += 1
            q_arm, _ = arm.solve_ik(
                tcp_target,
                seed,
                roll=seed[4],
                approach=np.array([0.0, 0.0, -1.0]),
                w_rot=0.08,
            )
            if roll is None:
                roll, axis_score = arm.roll_for_axis(
                    pinch_axis,
                    q_arm,
                    signed=signed_pinch_axis,
                )
            q_arm[4] = np.clip(roll, arm.lo[4], arm.hi[4])
            arm.d.qpos[arm.qadr[:5]] = q_arm
            arm.d.qpos[arm.qadr[5]] = arm.grip_rad(grip_pct)
            mujoco.mj_forward(arm.m, arm.d)
            reference_position = (
                arm.d.geom_xpos[refs[0]]
                if fixed_pad_reference
                else np.mean([arm.d.geom_xpos[geom] for geom in refs], axis=0)
            )
            tcp_target += target - reference_position
            seed = q_arm
            solution = q_arm
        assert solution is not None
        arm.d.qpos[arm.qadr[:5]] = solution
        arm.d.qpos[arm.qadr[5]] = arm.grip_rad(grip_pct)
        mujoco.mj_forward(arm.m, arm.d)
        reference_position = (
            arm.d.geom_xpos[refs[0]]
            if fixed_pad_reference
            else np.mean([arm.d.geom_xpos[geom] for geom in refs], axis=0)
        )
        residual = float(np.linalg.norm(reference_position - target))
        axis_dot = float(np.dot(arm.pad_axis(), pinch_axis))
        axis_score = axis_dot if signed_pinch_axis else abs(axis_dot)
        approach_local = arm.approach_axis_local()
        approach_world = (
            np.asarray(arm.d.site_xmat[arm.tcp], dtype=float).reshape(3, 3)
            @ approach_local
        )
        approach_error = float(
            math.acos(np.clip(np.dot(approach_world, [0.0, 0.0, -1.0]), -1.0, 1.0))
        )
        failed_constraints = []
        if residual > position_limit_m:
            failed_constraints.append("position")
        if approach_error > approach_limit_rad:
            failed_constraints.append("approach")
        if axis_score < pinch_axis_score_min:
            failed_constraints.append("pinch_axis")
        if diagnostics is not None:
            diagnostics.update(
                {
                    "residual_m": residual,
                    "axis_score": float(axis_score),
                    "approach_error_rad": approach_error,
                    "failed_constraints": failed_constraints,
                }
            )
        qpos = np.array([*solution, arm.grip_rad(grip_pct)], dtype=float)
        if failed_constraints:
            return None
        return qpos, residual, float(axis_score), approach_error
    finally:
        arm.d.qpos[:], arm.d.qvel[:], arm.d.ctrl[:] = saved
        mujoco.mj_forward(arm.m, arm.d)


def _placement_entry_is_free(
    env,
    arm: Arm,
    checker: KinematicCollisionChecker,
    block_id: str,
    placement: PlacementCandidate,
    *,
    planning_stats: _PlanningStats | None = None,
) -> bool:
    """Check one release pose and its vertical entry against all box rims."""
    if planning_stats is not None:
        planning_stats.placement_entry_checks += 1
    block = _block_by_name(env, block_id)
    box = _box_by_name(env, placement.target_box_id)
    c, s = math.cos(placement.yaw_rad), math.sin(placement.yaw_rad)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    start_q = arm.qpos()
    max_opening = _pad_span_m(arm, OPEN_GRIPPER_PCT) - 0.002
    for _, local_point, local_axis, required_opening in _signed_local_grasp_library(
        block.shape
    ):
        if required_opening > max_opening:
            continue
        point = np.asarray(placement.center_m) + rotation @ np.asarray(local_point)
        point[2] = max(
            point[2],
            _release_object_center_z_m(block, box),
        )
        axis = rotation @ np.asarray(local_axis)
        fixed_pad_point = (
            point - (required_opening / 2.0 + GRASP_FACE_CLEARANCE_M) * axis
        )
        hover = _solve_grasp_center_pose(
            arm,
            np.array([fixed_pad_point[0], fixed_pad_point[1], CARRY_HEIGHT_M]),
            axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=start_q,
            position_limit_m=0.015,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        drop = _solve_grasp_center_pose(
            arm,
            fixed_pad_point,
            axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=hover[0] if hover else start_q,
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        if hover is None or drop is None:
            continue
        release_q = drop[0].copy()
        release_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
        if (
            not checker.contacts(hover[0])
            and not checker.contacts(drop[0])
            and not checker.contacts(release_q)
            and checker.edge_is_free(hover[0], drop[0])
        ):
            return True
    return False


def _route_cost(waypoints: list[np.ndarray]) -> float:
    return float(
        sum(
            np.linalg.norm(second[:5] - first[:5])
            for first, second in zip(waypoints, waypoints[1:], strict=False)
        )
    )


def _route_between(
    checker: KinematicCollisionChecker,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    extra_nodes: tuple[np.ndarray, ...] = (),
    pad_contact_body: str | None = None,
) -> tuple[np.ndarray, ...] | None:
    if checker.edge_is_free(start, goal, pad_contact_body=pad_contact_body):
        return (np.asarray(start), np.asarray(goal))
    nodes = [np.asarray(start), np.asarray(goal), *map(np.asarray, extra_nodes)]
    valid = [
        index
        for index, node in enumerate(nodes)
        if not checker.contacts(node, pad_contact_body=pad_contact_body)
    ]
    if 0 not in valid or 1 not in valid:
        return None
    adjacency: dict[int, list[tuple[float, int]]] = {index: [] for index in valid}
    for first_pos, first in enumerate(valid):
        for second in valid[first_pos + 1 :]:
            if checker.edge_is_free(
                nodes[first],
                nodes[second],
                pad_contact_body=pad_contact_body,
            ):
                cost = float(np.linalg.norm(nodes[second][:5] - nodes[first][:5]))
                adjacency[first].append((cost, second))
                adjacency[second].append((cost, first))
    queue = [(0.0, 0, (0,))]
    best = {0: 0.0}
    while queue:
        cost, current, path = heapq.heappop(queue)
        if current == 1:
            return tuple(nodes[index] for index in path)
        if cost > best.get(current, math.inf):
            continue
        for edge_cost, neighbor in adjacency[current]:
            total = cost + edge_cost
            if total < best.get(neighbor, math.inf):
                best[neighbor] = total
                heapq.heappush(queue, (total, neighbor, (*path, neighbor)))
    return None


def _safe_route_nodes(
    arm: Arm,
    *,
    grip_pct: float,
    pinch_axis: np.ndarray,
    start_q: np.ndarray,
) -> tuple[np.ndarray, ...]:
    nodes: list[np.ndarray] = []
    for x, y in itertools.product((-0.16, 0.0, 0.16), (0.08, 0.225, 0.37)):
        solved = _solve_grasp_center_pose(
            arm,
            np.array([x, y, SAFE_ROUTE_HEIGHT_M]),
            pinch_axis,
            grip_pct=grip_pct,
            start_q=start_q,
            position_limit_m=0.015,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
        )
        if solved is not None:
            nodes.append(solved[0])
    return tuple(nodes)


def _route_with_safe_nodes(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    grip_pct: float,
    pinch_axis: np.ndarray,
    pad_contact_body: str | None = None,
) -> tuple[np.ndarray, ...] | None:
    direct = _route_between(
        checker,
        start,
        goal,
        pad_contact_body=pad_contact_body,
    )
    if direct is not None:
        return direct
    nodes = _safe_route_nodes(
        arm,
        grip_pct=grip_pct,
        pinch_axis=pinch_axis,
        start_q=start,
    )
    return _route_between(
        checker,
        start,
        goal,
        extra_nodes=nodes,
        pad_contact_body=pad_contact_body,
    )


def _cartesian_carry_route(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start_q: np.ndarray,
    goal_q: np.ndarray,
    start_fixed_pad: np.ndarray,
    goal_fixed_pad: np.ndarray,
    start_axis: np.ndarray,
    goal_axis: np.ndarray,
    *,
    pad_contact_body: str,
) -> tuple[np.ndarray, ...] | None:
    """Keep a held block high while translating and rotating it gradually."""
    start_fixed_pad = np.asarray(start_fixed_pad, dtype=float).copy()
    goal_fixed_pad = np.asarray(goal_fixed_pad, dtype=float).copy()
    start_fixed_pad[2] = CARRY_HEIGHT_M
    goal_fixed_pad[2] = CARRY_HEIGHT_M
    yaw_start = math.atan2(float(start_axis[1]), float(start_axis[0]))
    yaw_delta = math.remainder(
        math.atan2(float(goal_axis[1]), float(goal_axis[0])) - yaw_start,
        2.0 * math.pi,
    )
    distance = float(np.linalg.norm(goal_fixed_pad - start_fixed_pad))
    segments = max(
        1,
        int(math.ceil(distance / CARRY_CARTESIAN_STEP_M)),
        int(math.ceil(abs(yaw_delta) / CARRY_AXIS_STEP_RAD)),
    )
    nodes = [np.asarray(start_q)]
    seed = np.asarray(start_q)
    for index in range(1, segments):
        alpha = index / segments
        target = (1.0 - alpha) * start_fixed_pad + alpha * goal_fixed_pad
        yaw = yaw_start + alpha * yaw_delta
        axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        solved = _solve_grasp_center_pose(
            arm,
            target,
            axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=seed,
            position_limit_m=0.015,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
        )
        if solved is None:
            return None
        seed = solved[0]
        nodes.append(seed)
    nodes.append(np.asarray(goal_q))
    if any(
        not checker.edge_is_free(
            first,
            second,
            pad_contact_body=pad_contact_body,
        )
        for first, second in zip(nodes, nodes[1:], strict=False)
    ):
        return None
    return tuple(nodes)


def _waypoints_with_labels(
    segments: list[tuple[str, tuple[np.ndarray, ...]]],
) -> tuple[JointWaypoint, ...]:
    result: list[JointWaypoint] = []
    for label, segment in segments:
        for index, qpos in enumerate(segment):
            if result and np.allclose(result[-1].qpos_rad, qpos):
                continue
            suffix = (
                "" if len(segment) <= 2 or index in {0, len(segment) - 1} else "_detour"
            )
            result.append(
                JointWaypoint(
                    stage=f"{label}{suffix}",
                    qpos_rad=tuple(float(value) for value in qpos),
                )
            )
    return tuple(result)


def _transit_qpos(arm: Arm) -> np.ndarray:
    """Use the layout-guaranteed initial pose, with open jaws, between objects."""
    qpos = ROBOT_INITIAL_QPOS_RAD.copy()
    qpos[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
    return qpos


def _plan_return_home(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start_q: np.ndarray,
) -> tuple[JointWaypoint, ...] | None:
    """Return the robot to the shared task initial state without resetting objects."""
    home_open_q = ROBOT_INITIAL_QPOS_RAD.copy()
    home_open_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
    home_q = ROBOT_INITIAL_QPOS_RAD.copy()
    route_home = _route_with_safe_nodes(
        checker,
        arm,
        start_q,
        home_open_q,
        grip_pct=OPEN_GRIPPER_PCT,
        pinch_axis=np.array([1.0, 0.0, 0.0]),
    )
    route_close = _route_between(checker, home_open_q, home_q)
    if route_home is None or route_close is None:
        return None
    return _waypoints_with_labels(
        [
            ("return_home", route_home),
            ("home_close", route_close),
        ]
    )


def _plan_one_object(
    env,
    arm: Arm,
    checker: KinematicCollisionChecker,
    block_id: str,
    target_box_id: str,
    placement: PlacementCandidate,
    start_q: np.ndarray,
    diagnostics: Counter[str] | None = None,
    excluded_grasp_candidates: frozenset[str] = frozenset(),
    planning_stats: _PlanningStats | None = None,
    *,
    return_to_transit: bool = True,
) -> ObjectPlan | None:
    def reject(reason: str) -> None:
        if diagnostics is not None:
            diagnostics[reason] += 1

    if planning_stats is not None:
        planning_stats.object_plan_calls += 1
    max_opening = _pad_span_m(arm, OPEN_GRIPPER_PCT) - 0.002
    block = _block_by_name(env, block_id)
    block_body = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_BODY,
        block_id,
    )
    block_center_m = tuple(
        float(value) for value in env.data.xpos[block_body]
    )
    target_box = _box_by_name(env, target_box_id)
    candidates = generate_grasp_candidates(env, block_id)
    reliability_by_candidate = {
        grasp.candidate_id: estimate_grasp_reliability(
            grasp.shape,
            grasp.candidate_id,
            block_center_m,
            grasp.world_pinch_axis,
        )
        for grasp in candidates
    }
    ranked_candidates = sorted(
        candidates,
        key=lambda grasp: (
            _target_grasp_priority(grasp, target_box),
            -reliability_by_candidate[grasp.candidate_id].probability,
            grasp.candidate_id,
        ),
    )
    for grasp in ranked_candidates:
        if grasp.candidate_id in excluded_grasp_candidates:
            reject("excluded_after_dynamic_failure")
            continue
        if grasp.required_opening_m > max_opening:
            reject("gripper_opening")
            continue
        if planning_stats is not None:
            planning_stats.candidate_full_plans += 1
        pick_axis = np.asarray(grasp.world_pinch_axis)
        pick_fixed_pad = pick_fixed_pad_target(grasp)
        pregrasp = _solve_grasp_center_pose(
            arm,
            pick_fixed_pad + np.array([0.0, 0.0, PREGRASP_HEIGHT_M]),
            pick_axis,
            grip_pct=OPEN_GRIPPER_PCT,
            start_q=start_q,
            position_limit_m=0.015,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        at_grasp = _solve_grasp_center_pose(
            arm,
            pick_fixed_pad,
            pick_axis,
            grip_pct=OPEN_GRIPPER_PCT,
            start_q=pregrasp[0] if pregrasp else start_q,
            approach_limit_rad=GRASP_APPROACH_LIMIT_RAD,
            pinch_axis_score_min=GRASP_PINCH_AXIS_SCORE_MIN,
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        lift = _solve_grasp_center_pose(
            arm,
            np.array([pick_fixed_pad[0], pick_fixed_pad[1], CARRY_HEIGHT_M]),
            pick_axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=at_grasp[0] if at_grasp else start_q,
            position_limit_m=0.015,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        if pregrasp is None or at_grasp is None or lift is None:
            reject("pick_ik")
            continue

        local_point = np.asarray(grasp.local_point_m)
        local_axis = np.asarray(grasp.local_pinch_axis)
        c, s = math.cos(placement.yaw_rad), math.sin(placement.yaw_rad)
        target_rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        place_grasp_point = (
            np.asarray(placement.center_m) + target_rotation @ local_point
        )
        place_grasp_point[2] = max(
            place_grasp_point[2],
            _release_object_center_z_m(block, target_box),
        )
        place_axis = target_rotation @ local_axis
        place_fixed_pad = (
            place_grasp_point
            - (grasp.required_opening_m / 2.0 + GRASP_FACE_CLEARANCE_M) * place_axis
        )
        hover = _solve_grasp_center_pose(
            arm,
            np.array([place_fixed_pad[0], place_fixed_pad[1], CARRY_HEIGHT_M]),
            place_axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=lift[0],
            position_limit_m=0.015,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        drop = _solve_grasp_center_pose(
            arm,
            place_fixed_pad,
            place_axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=hover[0] if hover else lift[0],
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        if hover is None or drop is None:
            reject("place_ik")
            continue

        close_q = at_grasp[0].copy()
        close_q[5] = arm.grip_rad(CLOSED_GRIPPER_PCT)
        release_q = drop[0].copy()
        release_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
        retreat_q = hover[0].copy()
        retreat_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
        transit_q = _transit_qpos(arm)

        route_approach = _route_with_safe_nodes(
            checker,
            arm,
            start_q,
            pregrasp[0],
            grip_pct=OPEN_GRIPPER_PCT,
            pinch_axis=pick_axis,
        )
        route_descend = _route_between(
            checker,
            pregrasp[0],
            at_grasp[0],
            pad_contact_body=block_id,
        )
        route_close = _route_between(
            checker,
            at_grasp[0],
            close_q,
            pad_contact_body=block_id,
        )
        route_lift = _route_between(
            checker,
            close_q,
            lift[0],
            pad_contact_body=block_id,
        )
        route_carry = _cartesian_carry_route(
            checker,
            arm,
            lift[0],
            hover[0],
            pick_fixed_pad,
            place_fixed_pad,
            pick_axis,
            place_axis,
            pad_contact_body=block_id,
        )
        if route_carry is None:
            route_carry = _route_with_safe_nodes(
                checker,
                arm,
                lift[0],
                hover[0],
                grip_pct=CLOSED_GRIPPER_PCT,
                pinch_axis=place_axis,
                pad_contact_body=block_id,
            )
        route_lower = _route_between(
            checker,
            hover[0],
            drop[0],
            pad_contact_body=block_id,
        )
        route_release = _route_between(
            checker,
            drop[0],
            release_q,
            pad_contact_body=block_id,
        )
        route_retreat = _route_between(
            checker,
            release_q,
            retreat_q,
            pad_contact_body=block_id,
        )
        route_transit = (
            _route_with_safe_nodes(
                checker,
                arm,
                retreat_q,
                transit_q,
                grip_pct=OPEN_GRIPPER_PCT,
                pinch_axis=place_axis,
                pad_contact_body=block_id,
            )
            if return_to_transit
            else None
        )
        route_names = [
            "approach",
            "descend",
            "close",
            "lift",
            "carry",
            "lower",
            "release",
            "retreat",
        ]
        routes = [
            route_approach,
            route_descend,
            route_close,
            route_lift,
            route_carry,
            route_lower,
            route_release,
            route_retreat,
        ]
        if return_to_transit:
            route_names.append("transit")
            routes.append(route_transit)
        if any(route is None for route in routes):
            failed = next(
                name
                for name, route in zip(route_names, routes, strict=True)
                if route is None
            )
            reject(f"collision_{failed}")
            continue
        segments = list(zip(route_names, routes, strict=True))
        waypoints = _waypoints_with_labels(segments)  # type: ignore[arg-type]
        qpath = [np.asarray(waypoint.qpos_rad) for waypoint in waypoints]
        reliability = reliability_by_candidate[grasp.candidate_id]
        return ObjectPlan(
            block_id=block_id,
            target_box_id=target_box_id,
            grasp=grasp,
            placement=placement,
            waypoints=waypoints,
            joint_path_length=_route_cost(qpath),
            grasp_success_probability=reliability.probability,
            grasp_reliability_attempts=reliability.attempts,
            grasp_reliability_source=reliability.source,
            grasp_position_residual_m=at_grasp[1],
            grasp_pinch_axis_score=at_grasp[2],
            grasp_approach_error_rad=at_grasp[3],
        )
    return None


def _set_block_pose(env, placement: PlacementCandidate) -> None:
    joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{placement.block_id}_free"
    )
    address = int(env.model.jnt_qposadr[joint])
    half_yaw = placement.yaw_rad / 2.0
    env.data.qpos[address : address + 7] = [
        *placement.center_m,
        math.cos(half_yaw),
        0.0,
        0.0,
        math.sin(half_yaw),
    ]
    velocity_address = int(env.model.jnt_dofadr[joint])
    env.data.qvel[velocity_address : velocity_address + 6] = 0.0


def _plan_episode_with_placements(
    env,
    targets: dict[str, str | None],
    remaining: frozenset[str],
    placements: dict[str, PlacementCandidate],
    *,
    excluded_grasp_candidates: dict[str, set[str]],
    placement_option_index: int,
    object_plan_cache: dict[tuple[Any, ...], ObjectPlan | None],
    required_object_order: tuple[str, ...] | None = None,
    planning_stats: _PlanningStats | None = None,
) -> EpisodePlan | PlanningFailure:
    saved = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy())
    arm = Arm(env.model, env.data)
    initial_q = arm.qpos()
    initial_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
    transit_q = _transit_qpos(arm)
    start_block_qpos = env.data.qpos.copy()
    queue: list[
        tuple[float, float, int, frozenset[str], tuple[ObjectPlan, ...]]
    ] = [
        (0.0, 0.0, 0, frozenset(), ())
    ]
    best: dict[frozenset[str], tuple[float, float]] = {
        frozenset(): (0.0, 0.0)
    }
    counter = itertools.count(1)
    explored = 0
    failure_counts: dict[str, int] = {block_id: 0 for block_id in remaining}
    failure_reasons: dict[str, Counter[str]] = {
        block_id: Counter() for block_id in remaining
    }
    try:
        while queue:
            risk_cost, path_cost, _, completed, plans = heapq.heappop(queue)
            if (risk_cost, path_cost) > best.get(
                completed,
                (math.inf, math.inf),
            ):
                continue
            explored += 1
            if planning_stats is not None:
                planning_stats.explored_order_states += 1
            if completed == remaining:
                env.data.qpos[:] = start_block_qpos
                env.data.qvel[:] = 0.0
                for block_id in completed:
                    _set_block_pose(env, placements[block_id])
                mujoco.mj_forward(env.model, env.data)
                checker = KinematicCollisionChecker(env, arm)
                final_waypoints = _plan_return_home(
                    checker,
                    arm,
                    transit_q,
                )
                if final_waypoints is None:
                    return PlanningFailure(
                        "no_collision_free_return_home",
                        {
                            "target_blocks": sorted(remaining),
                            "explored_order_states": explored,
                            "placement_option_index": placement_option_index,
                        },
                    )
                final_qpath = [
                    transit_q,
                    *(
                        np.asarray(waypoint.qpos_rad)
                        for waypoint in final_waypoints
                    ),
                ]
                return EpisodePlan(
                    object_plans=plans,
                    placement_targets=placements,
                    total_joint_path_length=(
                        path_cost + _route_cost(final_qpath)
                    ),
                    explored_order_states=explored,
                    placement_option_index=placement_option_index,
                    estimated_grasp_success_probability=math.exp(-risk_cost),
                    final_waypoints=final_waypoints,
                )
            env.data.qpos[:] = start_block_qpos
            env.data.qvel[:] = 0.0
            for block_id in completed:
                _set_block_pose(env, placements[block_id])
            mujoco.mj_forward(env.model, env.data)
            checker = KinematicCollisionChecker(env, arm)
            action_start = initial_q if not completed else transit_q
            next_blocks = (
                (required_object_order[len(completed)],)
                if required_object_order is not None
                else tuple(sorted(remaining - completed))
            )
            for block_id in next_blocks:
                target_box_id = targets[block_id]
                assert target_box_id is not None
                placement = placements[block_id]
                completed_placements = tuple(
                    (
                        completed_id,
                        placements[completed_id].center_m,
                        round(placements[completed_id].yaw_rad, 9),
                    )
                    for completed_id in sorted(completed)
                )
                cache_key = (
                    block_id,
                    placement.center_m,
                    round(placement.yaw_rad, 9),
                    completed_placements,
                    tuple(
                        sorted(
                            excluded_grasp_candidates.get(block_id, set())
                        )
                    ),
                )
                if cache_key not in object_plan_cache:
                    object_plan_cache[cache_key] = _plan_one_object(
                        env,
                        arm,
                        checker,
                        block_id,
                        target_box_id,
                        placement,
                        action_start,
                        failure_reasons[block_id],
                        frozenset(
                            excluded_grasp_candidates.get(block_id, set())
                        ),
                        planning_stats,
                    )
                plan = object_plan_cache[cache_key]
                if plan is None:
                    failure_counts[block_id] += 1
                    continue
                next_completed = completed | {block_id}
                next_risk = risk_cost - math.log(
                    max(plan.grasp_success_probability, 1e-6)
                )
                next_path = path_cost + plan.joint_path_length
                next_score = (next_risk, next_path)
                if next_score >= best.get(
                    next_completed,
                    (math.inf, math.inf),
                ):
                    continue
                best[next_completed] = next_score
                heapq.heappush(
                    queue,
                    (
                        next_risk,
                        next_path,
                        next(counter),
                        next_completed,
                        (*plans, plan),
                    ),
                )
        return PlanningFailure(
            "no_collision_free_object_order",
            {
                "target_blocks": sorted(remaining),
                "explored_order_states": explored,
                "placement_option_index": placement_option_index,
                "failed_action_counts": failure_counts,
                "failed_candidate_reasons": {
                    block_id: dict(counts)
                    for block_id, counts in failure_reasons.items()
                },
            },
        )
    finally:
        env.data.qpos[:], env.data.qvel[:], env.data.ctrl[:] = saved
        mujoco.mj_forward(env.model, env.data)


def plan_episode(
    env,
    targets: dict[str, str | None],
    *,
    excluded_grasp_candidates: dict[str, set[str]] | None = None,
    required_object_order: tuple[str, ...] | None = None,
) -> EpisodePlan | PlanningFailure:
    """Search box packings, object order, grasp candidates, and motion paths."""
    planning_started = perf_counter()
    planning_stats = _PlanningStats()

    def finish(
        result: EpisodePlan | PlanningFailure,
    ) -> EpisodePlan | PlanningFailure:
        planning_stats.timings_s["planning_search"] = (
            perf_counter() - planning_started
        )
        return _with_planning_metrics(result, planning_stats)

    unknown = set(targets) - {block.name for block in env.blocks}
    if unknown:
        return finish(
            PlanningFailure(
                "unknown_target_blocks",
                {"blocks": sorted(unknown)},
            )
        )
    remaining = frozenset(block_id for block_id, box_id in targets.items() if box_id)
    if (
        required_object_order is not None
        and tuple(required_object_order) != tuple(dict.fromkeys(required_object_order))
    ):
        raise ValueError("required_object_order must not contain duplicates")
    if (
        required_object_order is not None
        and frozenset(required_object_order) != remaining
    ):
        raise ValueError(
            "required_object_order must contain every targeted block exactly once"
        )
    if not remaining:
        return finish(
            EpisodePlan(
                object_plans=(),
                placement_targets={},
                total_joint_path_length=0.0,
                explored_order_states=1,
                estimated_grasp_success_probability=1.0,
            )
        )
    excluded = (
        {} if excluded_grasp_candidates is None else excluded_grasp_candidates
    )
    placement_started = perf_counter()
    placement_options = plan_box_placement_options(
        env,
        targets,
        max_solutions=MAX_PLACEMENT_PLAN_ATTEMPTS,
        planning_stats=planning_stats,
    )
    planning_stats.timings_s["placement_planning"] = (
        perf_counter() - placement_started
    )
    if isinstance(placement_options, PlanningFailure):
        return finish(placement_options)
    option_failures: list[PlanningFailure] = []
    object_plan_cache: dict[tuple[Any, ...], ObjectPlan | None] = {}
    grasp_path_started = perf_counter()
    for option_index, placements in enumerate(placement_options):
        planning_stats.placement_options_tried += 1
        result = _plan_episode_with_placements(
            env,
            targets,
            remaining,
            placements,
            excluded_grasp_candidates=excluded,
            placement_option_index=option_index,
            object_plan_cache=object_plan_cache,
            required_object_order=required_object_order,
            planning_stats=planning_stats,
        )
        if isinstance(result, EpisodePlan):
            planning_stats.timings_s["grasp_path_planning"] = (
                perf_counter() - grasp_path_started
            )
            return finish(result)
        option_failures.append(result)

    planning_stats.timings_s["grasp_path_planning"] = (
        perf_counter() - grasp_path_started
    )

    if not option_failures:
        return finish(
            PlanningFailure(
                "box_packing_option_exhausted",
                {
                    "target_blocks": sorted(remaining),
                    "placement_options_tried": 0,
                },
            )
        )
    last_failure = option_failures[-1]
    return finish(
        PlanningFailure(
            last_failure.reason,
            {
                **last_failure.details,
                "placement_options_tried": len(option_failures),
                "placement_option_failures": [
                    {
                        "option_index": failure.details.get(
                            "placement_option_index"
                        ),
                        "reason": failure.reason,
                        "explored_order_states": failure.details.get(
                            "explored_order_states"
                        ),
                    }
                    for failure in option_failures
                ],
            },
        )
    )


def _plan_continuous_with_reference(
    env,
    targets: dict[str, str | None],
    reference_plan: EpisodePlan,
    *,
    excluded_grasp_candidates: dict[str, set[str]],
    start_index: int,
    planning_stats: _PlanningStats,
) -> EpisodePlan | PlanningFailure:
    """Replan a fixed-order suffix from each preceding placement retreat."""
    if not 0 <= start_index <= len(reference_plan.object_plans):
        raise ValueError("start_index is outside the reference plan")
    saved = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy())
    arm = Arm(env.model, env.data)
    initial_q = arm.qpos()
    initial_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
    start_block_qpos = env.data.qpos.copy()
    object_plans = list(reference_plan.object_plans[:start_index])
    action_start = (
        initial_q
        if not object_plans
        else np.asarray(object_plans[-1].waypoints[-1].qpos_rad)
    )
    try:
        for index in range(start_index, len(reference_plan.object_plans)):
            reference_object = reference_plan.object_plans[index]
            block_id = reference_object.block_id
            target_box_id = targets.get(block_id)
            if target_box_id is None:
                return PlanningFailure(
                    "continuous_block_has_no_target_box",
                    {"block_id": block_id, "object_index": index},
                )
            env.data.qpos[:] = start_block_qpos
            env.data.qvel[:] = 0.0
            for completed in object_plans:
                _set_block_pose(env, completed.placement)
            mujoco.mj_forward(env.model, env.data)
            checker = KinematicCollisionChecker(env, arm)
            diagnostics: Counter[str] = Counter()
            planned = _plan_one_object(
                env,
                arm,
                checker,
                block_id,
                target_box_id,
                reference_object.placement,
                action_start,
                diagnostics,
                frozenset(excluded_grasp_candidates.get(block_id, set())),
                planning_stats,
                return_to_transit=False,
            )
            if planned is None:
                return PlanningFailure(
                    "no_continuous_object_plan",
                    {
                        "block_id": block_id,
                        "object_index": index,
                        "object_order": [
                            item.block_id
                            for item in reference_plan.object_plans
                        ],
                        "placement_option_index": (
                            reference_plan.placement_option_index
                        ),
                        "failed_candidate_reasons": dict(diagnostics),
                    },
                )
            object_plans.append(planned)
            action_start = np.asarray(planned.waypoints[-1].qpos_rad)

        env.data.qpos[:] = start_block_qpos
        env.data.qvel[:] = 0.0
        for completed in object_plans:
            _set_block_pose(env, completed.placement)
        mujoco.mj_forward(env.model, env.data)
        checker = KinematicCollisionChecker(env, arm)
        final_waypoints = _plan_return_home(checker, arm, action_start)
        if final_waypoints is None:
            return PlanningFailure(
                "no_collision_free_return_home",
                {
                    "object_order": [item.block_id for item in object_plans],
                    "placement_option_index": (
                        reference_plan.placement_option_index
                    ),
                    "transition_mode": "continuous",
                },
            )
        final_qpath = [
            action_start,
            *(np.asarray(waypoint.qpos_rad) for waypoint in final_waypoints),
        ]
        return EpisodePlan(
            object_plans=tuple(object_plans),
            placement_targets=reference_plan.placement_targets,
            total_joint_path_length=(
                sum(plan.joint_path_length for plan in object_plans)
                + _route_cost(final_qpath)
            ),
            explored_order_states=len(object_plans) + 1,
            placement_option_index=reference_plan.placement_option_index,
            estimated_grasp_success_probability=math.prod(
                plan.grasp_success_probability for plan in object_plans
            ),
            final_waypoints=final_waypoints,
            transition_mode="continuous",
        )
    finally:
        env.data.qpos[:], env.data.qvel[:], env.data.ctrl[:] = saved
        mujoco.mj_forward(env.model, env.data)


def plan_continuous_episode(
    env,
    targets: dict[str, str | None],
    reference_plan: EpisodePlan,
) -> EpisodePlan | PlanningFailure:
    """Keep placements/order fixed and omit inter-object transit-to-home paths."""
    started = perf_counter()
    stats = _PlanningStats(placement_options_tried=1)
    result = _plan_continuous_with_reference(
        env,
        targets,
        reference_plan,
        excluded_grasp_candidates={},
        start_index=0,
        planning_stats=stats,
    )
    stats.timings_s["continuous_path_planning"] = perf_counter() - started
    return _with_planning_metrics(result, stats)


def replan_failed_object(
    env,
    targets: dict[str, str | None],
    plan: EpisodePlan,
    block_id: str,
    *,
    excluded_grasp_candidates: set[str],
) -> EpisodePlan | PlanningFailure:
    """Replan one home-mode object or the dependent continuous suffix."""
    planning_started = perf_counter()
    stats = _PlanningStats()
    stats.fallback_replans = 1
    indices = [
        index
        for index, object_plan in enumerate(plan.object_plans)
        if object_plan.block_id == block_id
    ]
    if len(indices) != 1:
        return _with_planning_metrics(
            PlanningFailure(
                "fallback_block_not_in_plan",
                {"block_id": block_id},
            ),
            stats,
        )
    index = indices[0]
    target_box_id = targets.get(block_id)
    if target_box_id is None:
        return _with_planning_metrics(
            PlanningFailure(
                "fallback_block_has_no_target_box",
                {"block_id": block_id},
            ),
            stats,
        )

    if plan.transition_mode == "continuous":
        result = _plan_continuous_with_reference(
            env,
            targets,
            plan,
            excluded_grasp_candidates={
                block_id: set(excluded_grasp_candidates)
            },
            start_index=index,
            planning_stats=stats,
        )
        stats.timings_s["continuous_suffix_fallback_planning"] = (
            perf_counter() - planning_started
        )
        return _with_planning_metrics(result, stats)

    saved = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy())
    arm = Arm(env.model, env.data)
    initial_q = arm.qpos()
    initial_q[5] = arm.grip_rad(OPEN_GRIPPER_PCT)
    try:
        for completed in plan.object_plans[:index]:
            _set_block_pose(env, completed.placement)
        mujoco.mj_forward(env.model, env.data)
        checker = KinematicCollisionChecker(env, arm)
        replacement = _plan_one_object(
            env,
            arm,
            checker,
            block_id,
            target_box_id,
            plan.object_plans[index].placement,
            initial_q if index == 0 else _transit_qpos(arm),
            Counter(),
            frozenset(excluded_grasp_candidates),
            stats,
        )
        stats.timings_s["targeted_fallback_planning"] = (
            perf_counter() - planning_started
        )
        if replacement is None:
            return _with_planning_metrics(
                PlanningFailure(
                    "no_grasp_fallback_candidate",
                    {
                        "block_id": block_id,
                        "excluded_grasp_candidates": sorted(
                            excluded_grasp_candidates
                        ),
                    },
                ),
                stats,
            )
        object_plans = list(plan.object_plans)
        previous = object_plans[index]
        object_plans[index] = replacement
        probability = math.prod(
            object_plan.grasp_success_probability
            for object_plan in object_plans
        )
        result = replace(
            plan,
            object_plans=tuple(object_plans),
            total_joint_path_length=(
                plan.total_joint_path_length
                - previous.joint_path_length
                + replacement.joint_path_length
            ),
            estimated_grasp_success_probability=probability,
        )
        return _with_planning_metrics(result, stats)
    finally:
        env.data.qpos[:], env.data.qvel[:], env.data.ctrl[:] = saved
        mujoco.mj_forward(env.model, env.data)


__all__ = [
    "EpisodePlan",
    "GraspCandidate",
    "JointWaypoint",
    "ObjectPlan",
    "PlacementCandidate",
    "PlanningFailure",
    "generate_grasp_candidates",
    "plan_box_placement_options",
    "plan_box_placements",
    "plan_continuous_episode",
    "plan_episode",
    "replan_failed_object",
]
