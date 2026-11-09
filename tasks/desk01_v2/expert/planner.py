"""Fixed-order grasp, placement, and kinematic planning for DESK01 v2.

This is an offline scripted expert planner: it consumes the exact MuJoCo state,
never estimates object poses from images, and returns a reproducible plan plus
structured rejection reasons.  Execution remains separate so failed plans
cannot partially mutate a dataset episode.
"""

from __future__ import annotations

import copy
import heapq
import itertools
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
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
from tasks.common.arm import Arm, round_corner, smooth_joint_path
from tasks.common.held_object import HELD_PENETRATION_TOLERANCE_M, HeldBlock
from tasks.common.motion_style import (
    MotionStyle,
    jaw_plane_direction,
    oblique_direction,
    split_at_rise,
    tilted_lift_offset,
    transport_arc_targets,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01_v2.expert.models import (
    EpisodePlan,
    GraspCandidate,
    JointWaypoint,
    ObjectPlan,
    PlacementCandidate,
    PlanningFailure,
)
from tasks.desk01_v2.expert.quality import INTENDED_TIP_GEOMS, intended_pad_geoms
from tasks.desk01_v2.layout import (
    BLOCK_HEIGHT_M,
    CUBOID_UPRIGHT_HEIGHT_M,
    AssetPlacement,
    block_quaternion_wxyz,
    block_rotation_matrix,
    placement_corners,
    placements_overlap,
)

PREGRASP_HEIGHT_M = 0.080
CARRY_HEIGHT_M = 0.130
SAFE_ROUTE_HEIGHT_M = 0.155
# Detour nodes on the straight joint interpolation with the shoulder/elbow leading
# (or trailing) the wrist: leaving the folded home pose, the straight interpolation
# grazes the fixed jaw on the shoulder link, and the high safe nodes then send the
# arm up and forward before it turns back to the block.
STAGGER_FRACTIONS = (0.15, 0.3, 0.5)
STAGGER_TRAIL_RATIO = 0.3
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
# 夹持轴偏离水平超过约 16° 时固定颚指尖先压到物块上棱，合爪时单侧无接触（v8 探针中
# 抓取前倾 19–26° 的长方体全部夹空）。
GRASP_PINCH_AXIS_SCORE_MIN = 0.96
RELAXED_GRASP_PINCH_AXIS_SCORE_MIN = 0.90
GRASP_Z_OFFSET_M = 0.004
GRASP_FACE_CLEARANCE_M = 0.001
# Pickup-only margin for open static-jaw tracking error.  Held-object placement
# geometry continues to use GRASP_FACE_CLEARANCE_M.
PICK_FACE_CLEARANCE_M = 0.004


def pick_fixed_pad_target(grasp: GraspCandidate) -> np.ndarray:
    """Return the open static-pad target with pickup-only safety clearance."""
    point = np.asarray(grasp.world_point_m)
    axis = np.asarray(grasp.world_pinch_axis)
    return point - (grasp.required_opening_m / 2.0 + PICK_FACE_CLEARANCE_M) * axis


@dataclass
class _PlanningStats:
    ik_solve_calls: int = 0
    placement_entry_checks: int = 0
    object_plan_calls: int = 0
    candidate_full_plans: int = 0
    placement_options_tried: int = 0
    planned_objects: int = 0
    fallback_replans: int = 0
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ik_solve_calls": self.ik_solve_calls,
            "placement_entry_checks": self.placement_entry_checks,
            "object_plan_calls": self.object_plan_calls,
            "candidate_full_plans": self.candidate_full_plans,
            "placement_options_tried": self.placement_options_tried,
            "planned_objects": self.planned_objects,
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
    orientation: str = "flat",
) -> tuple[
    tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...
]:
    if profile not in {"production", "expanded_v2"}:
        raise ValueError(f"unsupported grasp profile {profile!r}")
    if orientation not in {"flat", "upright"}:
        raise ValueError(f"unsupported block orientation {orientation!r}")
    if orientation == "upright" and shape != "cuboid":
        raise ValueError("upright grasp strategy is only valid for cuboids")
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
                    (1.0, 0.0, 0.0) if axis == "x" else (0.0, 1.0, 0.0),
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
            if orientation == "upright":
                return tuple(
                    (
                        (
                            f"upright_axis_{axis}_offset_{offset_mm:+d}mm_"
                            f"height_{height_mm:+d}mm"
                        ),
                        (
                            0.0 if axis == "x" else offset_mm / 1000.0,
                            -height_m,
                            offset_mm / 1000.0 if axis == "x" else 0.0,
                        ),
                        (1.0, 0.0, 0.0) if axis == "x" else (0.0, 0.0, 1.0),
                        0.030,
                    )
                    for axis in ("x", "z")
                    for offset_mm in (-6, 0, 6)
                    for height_mm, height_m in zip(
                        (0, 4, 8),
                        z_offsets,
                        strict=True,
                    )
                )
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
        if orientation == "upright":
            return tuple(
                (
                    f"upright_axis_{axis}_offset_{offset_mm:+d}mm",
                    (
                        0.0 if axis == "x" else offset_mm / 1000.0,
                        -GRASP_Z_OFFSET_M,
                        offset_mm / 1000.0 if axis == "x" else 0.0,
                    ),
                    (1.0, 0.0, 0.0) if axis == "x" else (0.0, 0.0, 1.0),
                    0.030,
                )
                for axis in ("x", "z")
                for offset_mm in (-6, 0, 6)
            )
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
    orientation: str = "flat",
) -> tuple[
    tuple[str, tuple[float, float, float], tuple[float, float, float], float],
    ...,
]:
    """Expand each grasp line with either face serving as the fixed-jaw side."""
    result = []
    for candidate_id, point, axis, opening in _local_grasp_library(
        shape,
        profile,
        orientation,
    ):
        for suffix, sign in (("pos", 1.0), ("neg", -1.0)):
            direction = f"fixed_{suffix}" if profile == "expanded_v2" else suffix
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
        block.orientation,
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
        if candidate_id.startswith("upright_"):
            return 0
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
    block_height_m = (
        CUBOID_UPRIGHT_HEIGHT_M
        if block.shape == "cuboid" and block.orientation == "upright"
        else BLOCK_HEIGHT_M
    )
    z = BOX_FLOOR_M + block_height_m / 2.0
    preserve_yaw = math.remainder(
        block.yaw_rad - box.yaw_rad,
        2.0 * math.pi,
    )
    if block.shape == "cube" or block.orientation == "upright":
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
            orientation=block.orientation,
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
                    orientation=block.orientation,
                )
            )
    candidates.sort(
        key=lambda item: (
            np.linalg.norm(np.asarray(item.center_m[:2]) - np.asarray(box.center_xy)),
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
    entry_cache: dict[
        tuple[str, tuple[float, float, float], float, str],
        bool,
    ] = {}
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
                orientation=candidate.orientation,
            )
            for other_id, other_candidate in assigned.items():
                other = _block_by_name(env, other_id)
                other_pose = AssetPlacement(
                    asset_id=other_id,
                    role="block",
                    center_m=other_candidate.center_m,
                    yaw_rad=other_candidate.yaw_rad,
                    orientation=other_candidate.orientation,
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
                candidate.orientation,
            )
            if entry_key not in entry_cache:
                # 预筛按最宽松的盒壁间隙，严格间隙留给分层规划。
                entry_cache[entry_key] = _placement_entry_is_free(
                    env,
                    arm,
                    checker.with_wall_clearance(RELAXED_WALL_CLEARANCE_M),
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
                        candidate.orientation,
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
                        BLOCK_SPECS[_block_by_name(env, block_id).shape]["extent_m"][:2]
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
                        candidate.orientation,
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
        itertools.product(*(range(len(options)) for options in per_box_options)),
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
        indices for indices in all_option_indices if indices not in option_indices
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


WALL_CLEARANCE_M = 0.002
# 下探时指尖球只能擦物块侧面：接触法向的竖直分量超过这个值（与水平夹角 > 45°）算落在顶面。
DESCENT_TIP_MAX_NORMAL_Z = math.sqrt(0.5)
RELAXED_WALL_CLEARANCE_M = 0.0005
# 先按严格门槛规划；整物体无解时才放宽到 v8 基线门槛。只用严格门槛时 D4 小盒布局的
# 规划通过率从约 25 % 掉到约 5 %（远端物块只剩倾斜夹持轴或贴壁的解），失败布局被
# 丢弃会系统性地删掉这些布局。
PLANNING_TIERS = (
    ("strict", GRASP_PINCH_AXIS_SCORE_MIN, WALL_CLEARANCE_M),
    ("relaxed", RELAXED_GRASP_PINCH_AXIS_SCORE_MIN, RELAXED_WALL_CLEARANCE_M),
)


class KinematicCollisionChecker:
    """Check robot/environment contacts on copied kinematic configurations."""

    def __init__(self, env, arm: Arm):
        self.env = env
        self.model, self.data, self.arm = env.model, env.data, arm
        self.robot_bodies = self._robot_body_ids()
        self.pad_geoms = set(arm.pads["static"]) | set(arm.pads["moving"])
        # 夹爪与盒壁的显式 pair（不受 geom margin 影响）：规划要求留 WALL_CLEARANCE_M，
        # 否则 release 时 <1 mm 的跟踪误差就让固定颚外壳擦到小盒前壁。
        wall_geoms = {
            geom
            for geom in range(self.model.ngeom)
            if (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            ).endswith(tuple(f"_{wall}" for wall in ("left", "right", "front", "back")))
            and int(self.model.geom_bodyid[geom]) not in self.robot_bodies
        }
        self.wall_pairs = np.array(
            [
                index
                for index in range(self.model.npair)
                if {
                    int(self.model.pair_geom1[index]),
                    int(self.model.pair_geom2[index]),
                }
                & wall_geoms
            ],
            dtype=int,
        )
        self.wall_geoms = wall_geoms
        self.wall_clearance_m = WALL_CLEARANCE_M
        # Pad geoms that may touch the target only on a side face (contact normal at
        # most DESCENT_TIP_MAX_NORMAL_Z from horizontal); see ``descent_checker``.
        self.side_only_pad_geoms: frozenset[int] = frozenset()

    def with_wall_clearance(self, clearance_m: float) -> KinematicCollisionChecker:
        if clearance_m == self.wall_clearance_m:
            return self
        relaxed = copy.copy(self)
        relaxed.wall_clearance_m = clearance_m
        return relaxed

    def descent_checker(self) -> KinematicCollisionChecker:
        """Same scene; only the planar jaw pads and tip spheres may touch the target,
        the tip spheres only on a side face.

        ``Arm.pads`` (every condim-6 jaw geom) is right once the jaws close through the
        kinematic block, but on the way down it also admits ``fixed_jaw_mesh0`` and
        ``fixed_jaw_box1``–``3``: the planner then picks descents that land the fixed tip
        on the block top (upright cuboids most often).  The tip spheres sit at the very
        tip and bulge 0.65 mm past the pad face: grazing the side face on the way down is
        fine, resting on the top edge is the same failure.
        """
        strict = copy.copy(self)
        pads = intended_pad_geoms(self.model)
        strict.pad_geoms = set(pads["static"]) | set(pads["moving"])
        strict.side_only_pad_geoms = frozenset(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in INTENDED_TIP_GEOMS
        )
        return strict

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
        held: HeldBlock | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Penetrating contacts of the robot (and of a ``held`` block riding the gripper)."""
        saved = (self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy())
        saved_margin = self.model.pair_margin[self.wall_pairs].copy()
        try:
            self.model.pair_margin[self.wall_pairs] = self.wall_clearance_m
            self.arm.set_rigid_qpos(qpos)
            self.data.qvel[:] = 0.0
            held_body = -1
            if held is not None:
                held_body = held.place(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            collisions = []
            for contact in self.data.contact:
                geom1, geom2 = int(contact.geom1), int(contact.geom2)
                wall = geom1 in self.wall_geoms or geom2 in self.wall_geoms
                if contact.dist >= (self.wall_clearance_m if wall else 0.0):
                    continue
                body1 = int(self.model.geom_bodyid[geom1])
                body2 = int(self.model.geom_bodyid[geom2])
                robot1, robot2 = body1 in self.robot_bodies, body2 in self.robot_bodies
                if not robot1 and not robot2:
                    if (
                        held_body in (body1, body2)
                        and contact.dist < -HELD_PENETRATION_TOLERANCE_M
                    ):
                        collisions.append(
                            {
                                "geom1": mujoco.mj_id2name(
                                    self.model, mujoco.mjtObj.mjOBJ_GEOM, geom1
                                ),
                                "geom2": mujoco.mj_id2name(
                                    self.model, mujoco.mjtObj.mjOBJ_GEOM, geom2
                                ),
                                "depth_m": -float(contact.dist),
                                "held": True,
                            }
                        )
                    continue
                if robot1 != robot2 and pad_contact_body is not None:
                    robot_geom = geom1 if robot1 else geom2
                    other_body = body2 if robot1 else body1
                    if (
                        robot_geom in self.pad_geoms
                        and self._body_name(other_body) == pad_contact_body
                        and (
                            robot_geom not in self.side_only_pad_geoms
                            or abs(float(contact.frame[2])) <= DESCENT_TIP_MAX_NORMAL_Z
                        )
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
            self.model.pair_margin[self.wall_pairs] = saved_margin
            self.data.qpos[:], self.data.qvel[:], self.data.ctrl[:] = saved
            mujoco.mj_forward(self.model, self.data)

    def edge_is_free(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        *,
        pad_contact_body: str | None = None,
        held: HeldBlock | None = None,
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
                held=held,
            )
            for alpha in np.linspace(0.0, 1.0, steps + 1)
        )


# 同一物体的规划里，放宽档与各几何档位大量重复同一组 IK（IK 只取决于参数，与墙距、场景无关）；
# _plan_one_object 期间按参数缓存。
_IK_MEMO: ContextVar[dict[tuple, Any] | None] = ContextVar("desk_ik_memo", default=None)


@contextmanager
def _ik_memo() -> Iterator[None]:
    token = _IK_MEMO.set({})
    try:
        yield
    finally:
        _IK_MEMO.reset(token)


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
    memo = _IK_MEMO.get() if diagnostics is None else None
    key = None
    if memo is not None:
        key = (
            target.tobytes(),
            pinch_axis.tobytes(),
            np.asarray(start_q, dtype=float).tobytes(),
            float(grip_pct),
            float(position_limit_m),
            float(approach_limit_rad),
            float(pinch_axis_score_min),
            bool(fixed_pad_reference),
            bool(signed_pinch_axis),
        )
        if key in memo:
            cached = memo[key]
            return None if cached is None else (cached[0].copy(), *cached[1:])
    solved = _solve_grasp_center_pose_uncached(
        arm,
        target,
        pinch_axis,
        grip_pct=grip_pct,
        start_q=start_q,
        position_limit_m=position_limit_m,
        approach_limit_rad=approach_limit_rad,
        pinch_axis_score_min=pinch_axis_score_min,
        fixed_pad_reference=fixed_pad_reference,
        signed_pinch_axis=signed_pinch_axis,
        diagnostics=diagnostics,
        planning_stats=planning_stats,
    )
    if memo is not None:
        memo[key] = None if solved is None else (solved[0].copy(), *solved[1:])
    return solved


def _solve_grasp_center_pose_uncached(
    arm: Arm,
    target: np.ndarray,
    pinch_axis: np.ndarray,
    *,
    grip_pct: float,
    start_q: np.ndarray,
    position_limit_m: float,
    approach_limit_rad: float,
    pinch_axis_score_min: float,
    fixed_pad_reference: bool,
    signed_pinch_axis: bool,
    diagnostics: dict[str, Any] | None,
    planning_stats: _PlanningStats | None,
) -> tuple[np.ndarray, float, float, float] | None:
    refs = arm.pad_refs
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
            arm.set_rigid_qpos(q_arm)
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
        arm.set_rigid_qpos(solution)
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
    rotation = block_rotation_matrix(
        placement.yaw_rad,
        placement.orientation,
    )
    start_q = arm.qpos()
    max_opening = arm.pad_span_m(OPEN_GRIPPER_PCT) - 0.002
    for _, local_point, local_axis, required_opening in _signed_local_grasp_library(
        block.shape,
        orientation=placement.orientation,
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


def _staggered_nodes(start: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, ...]:
    """Nodes near the straight joint interpolation where the shoulder pan, lift and
    elbow lead or trail the wrist by ``STAGGER_FRACTIONS`` of the move."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    delta = goal - start
    nodes = []
    for fraction in STAGGER_FRACTIONS:
        for lead, trail in ((slice(0, 3), slice(3, 5)), (slice(3, 5), slice(0, 3))):
            for ratio in (0.0, STAGGER_TRAIL_RATIO):
                node = start + fraction * delta
                node[trail] = start[trail] + ratio * fraction * delta[trail]
                nodes.append(node)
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
    """Direct joint route, else a detour through staggered nodes near the straight
    interpolation, else (with the staggered nodes) through the high safe nodes."""
    direct = _route_between(
        checker,
        start,
        goal,
        pad_contact_body=pad_contact_body,
    )
    if direct is not None:
        return direct
    staggered = _staggered_nodes(start, goal)
    route = _route_between(
        checker,
        start,
        goal,
        extra_nodes=staggered,
        pad_contact_body=pad_contact_body,
    )
    if route is not None:
        return route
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
        extra_nodes=(*staggered, *nodes),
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
    carry_z: float = CARRY_HEIGHT_M,
) -> tuple[np.ndarray, ...] | None:
    """Keep a held block high while translating and rotating it gradually."""
    start_fixed_pad = np.asarray(start_fixed_pad, dtype=float).copy()
    goal_fixed_pad = np.asarray(goal_fixed_pad, dtype=float).copy()
    start_fixed_pad[2] = carry_z
    goal_fixed_pad[2] = carry_z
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


def _plan_return_home(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start_q: np.ndarray,
) -> tuple[JointWaypoint, ...] | None:
    """Return the robot to the shared task initial state without resetting objects."""
    home_q = ROBOT_INITIAL_QPOS_RAD.copy()
    retreat_closed_q = np.asarray(start_q, dtype=float).copy()
    retreat_closed_q[5] = home_q[5]
    route_close = _route_between(checker, start_q, retreat_closed_q)
    if route_close is None:
        return None
    route_home = _route_with_safe_nodes(
        checker,
        arm,
        retreat_closed_q,
        home_q,
        grip_pct=0.0,
        pinch_axis=np.array([1.0, 0.0, 0.0]),
    )
    if route_home is None:
        return None
    return _waypoints_with_labels(
        [
            ("post_release_close", route_close),
            ("return_home", route_home),
        ]
    )


@dataclass(frozen=True)
class _PlanGeometry:
    """Approach, carry and release geometry of one object plan.

    ``None`` fields keep the conservative defaults: vertical descent and entry,
    ``CARRY_HEIGHT_M``, the box release height and ``OPEN_GRIPPER_PCT``.
    """

    level: str = "default"
    open_gripper_rad: float | None = None
    carry_rise_m: float | None = None
    release_rise_m: float | None = None
    approach: tuple[float, float] | None = None
    place: tuple[float, float] | None = None
    check_held_block: bool = False
    arc: bool = False
    lift_tilt_rad: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "open_gripper_rad": self.open_gripper_rad,
            "carry_rise_m": self.carry_rise_m,
            "release_rise_m": self.release_rise_m,
            "approach_tilt_azimuth_rad": self.approach,
            "place_tilt_azimuth_rad": self.place,
            "lift_tilt_rad": self.lift_tilt_rad,
        }


DEFAULT_GEOMETRY = _PlanGeometry()
# 斜向入盒最后一段的竖直高度；真机放置倾角按最后 5 cm 统计。
PLACE_ENTRY_HEIGHT_M = 0.050
LINE_ROUTE_STEP_M = 0.015
# 风格化搬运走弧线：先离桌这么高（先试朝放置点方向按采样倾角斜抬，真机抬起前 3 cm 的
# 倾角约 22°），再边升边移、过峰后边降边移，到放置点上方这么高处直线下放；不行时逐级
# 竖直抬高，再退回「竖直抬到搬运高度—水平—竖直下放」。
ARC_LIFT_CLEARANCES_M = (0.015, 0.035, 0.060)
ARC_LOWER_RISES_M = (0.050, 0.080)
ARC_STEP_M = 0.035
# 移向物块与竖直/斜向下探在 pregrasp 处关节折返；风格化规划在关节空间把这个拐角切圆
# （tasks.common.arm.round_corner），下探最后这段保持直线。
DESCEND_STRAIGHT_M = 0.040
MAX_STYLED_OPEN_GRIPPER_PCT = 50.0
STYLED_OPENING_MARGIN_M = 0.004


def _geometry_levels(style: MotionStyle | None) -> tuple[_PlanGeometry, ...]:
    """Sampled geometry first, then a vertical approach with the sampled entry, half and
    zero tilt, then the defaults."""
    if style is None:
        return (DEFAULT_GEOMETRY,)
    full = _PlanGeometry(
        level="sampled",
        open_gripper_rad=style.open_gripper_rad,
        carry_rise_m=style.carry_rise_m,
        release_rise_m=style.release_rise_m,
        approach=(style.approach_tilt_rad, style.approach_azimuth_rad),
        place=(style.place_tilt_rad, style.place_azimuth_rad),
        check_held_block=True,
        arc=True,
        lift_tilt_rad=style.lift_tilt_rad,
    )
    half = replace(
        full,
        level="half_tilt",
        approach=(0.5 * style.approach_tilt_rad, style.approach_azimuth_rad),
        place=(0.5 * style.place_tilt_rad, style.place_azimuth_rad),
    )
    # 回退多来自斜向下探的抓取 IK（v5a 诊断 sampled:pick_ik 155 次），只把下探放竖直、保留
    # 采样入盒倾角：回退物体的入盒角约 5°，把 S3 均值从采样档的 34° 拉到 23°（真机 32°）。
    approach_vertical = replace(full, level="approach_vertical", approach=None)
    vertical = replace(full, level="vertical", approach=None, place=None)
    return (
        full,
        approach_vertical,
        half,
        vertical,
        replace(DEFAULT_GEOMETRY, check_held_block=True),
    )


def _line_route(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start_q: np.ndarray,
    goal_q: np.ndarray,
    start_pad: np.ndarray,
    goal_pad: np.ndarray,
    axis: np.ndarray,
    *,
    grip_pct: float,
    pad_contact_body: str | None,
    held: HeldBlock | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Straight Cartesian fixed-pad line between two solved poses (IK every 1.5 cm)."""
    distance = float(np.linalg.norm(np.asarray(goal_pad) - np.asarray(start_pad)))
    segments = max(1, math.ceil(distance / LINE_ROUTE_STEP_M))
    nodes = [np.asarray(start_q)]
    seed = np.asarray(start_q)
    for index in range(1, segments):
        alpha = index / segments
        solved = _solve_grasp_center_pose(
            arm,
            (1.0 - alpha) * np.asarray(start_pad) + alpha * np.asarray(goal_pad),
            axis,
            grip_pct=grip_pct,
            start_q=seed,
            position_limit_m=0.006,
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
            first, second, pad_contact_body=pad_contact_body, held=held
        )
        for first, second in itertools.pairwise(nodes)
    ):
        return None
    return tuple(nodes)


def _arc_carry_route(
    checker: KinematicCollisionChecker,
    arm: Arm,
    start_q: np.ndarray,
    goal_q: np.ndarray,
    start_pad: np.ndarray,
    goal_pad: np.ndarray,
    start_axis: np.ndarray,
    goal_axis: np.ndarray,
    peak_z: float,
    *,
    pad_contact_body: str,
    held: HeldBlock | None,
    lift_tilt_rad: float = 0.0,
) -> tuple[np.ndarray, ...] | None:
    """Fixed-pad arc whose height is a quadratic Bezier peaking at ``peak_z``.

    xy and the pinch-axis yaw follow ``arc_ease`` (``transport_arc_targets``), so the
    block leaves along the (tilted) lift and arrives straight down onto the lower
    (no corner at either junction), rising while it leaves and descending while it
    arrives (no vertical lift to a fixed carry height followed by a horizontal leg).
    The IK nodes are Laplacian-smoothed when the smoothed path stays collision-free.
    """
    yaw_start = math.atan2(float(start_axis[1]), float(start_axis[0]))
    yaw_delta = math.remainder(
        math.atan2(float(goal_axis[1]), float(goal_axis[0])) - yaw_start,
        2.0 * math.pi,
    )
    targets = transport_arc_targets(
        start_pad,
        goal_pad,
        peak_z,
        tilt_rad=lift_tilt_rad,
        step_m=ARC_STEP_M,
        yaw_start=yaw_start,
        yaw_delta=yaw_delta,
        yaw_step_rad=CARRY_AXIS_STEP_RAD,
    )
    nodes = [np.asarray(start_q)]
    seed = np.asarray(start_q)
    for target, yaw in targets[:-1]:
        solved = _solve_grasp_center_pose(
            arm,
            target,
            np.array([math.cos(yaw), math.sin(yaw), 0.0]),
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
    for candidate in (smooth_joint_path(nodes), nodes):
        if all(
            checker.edge_is_free(
                first, second, pad_contact_body=pad_contact_body, held=held
            )
            for first, second in itertools.pairwise(candidate)
        ):
            return tuple(candidate)
    return None


def _round_corner(
    checker: KinematicCollisionChecker,
    before: np.ndarray,
    corner: np.ndarray,
    after: np.ndarray,
) -> tuple[np.ndarray, ...] | None:
    """``round_corner`` under ``checker`` (no pad contact allowed)."""
    return round_corner(before, corner, after, checker.edge_is_free)


def _round_route_corners(
    checker: KinematicCollisionChecker,
    route: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, ...]:
    """Round the interior knots of a detour route (e.g. via a safe node) where the
    checker allows, so the reference does not stop or turn back at the via point."""
    nodes = [np.asarray(q, dtype=float) for q in route]
    if len(nodes) < 3:
        return route
    rounded = [nodes[0]]
    for index in range(1, len(nodes) - 1):
        curve = _round_corner(checker, rounded[-1], nodes[index], nodes[index + 1])
        rounded.extend(curve if curve is not None else (nodes[index],))
    rounded.append(nodes[-1])
    return tuple(rounded)


def _smooth_approach_corner(
    checker: KinematicCollisionChecker,
    arm: Arm,
    route_approach: tuple[np.ndarray, ...],
    route_descend: tuple[np.ndarray, ...],
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]] | None:
    """Round the approach -> descend corner above the pregrasp, keeping the final
    ``DESCEND_STRAIGHT_M`` of the descent straight."""
    pregrasp = np.asarray(route_approach[-1], dtype=float)
    grasp_tcp = arm.rigid_tcp(np.asarray(route_descend[-1])[:5])
    span = float(np.linalg.norm(arm.rigid_tcp(pregrasp[:5]) - grasp_tcp))
    if span <= DESCEND_STRAIGHT_M + 0.005:
        return None
    # Joint-space point on the checked descent where DESCEND_STRAIGHT_M remain.
    nodes = [np.asarray(q, dtype=float) for q in route_descend]
    join = None
    for index in range(1, len(nodes)):
        first, second = nodes[index - 1], nodes[index]
        if (
            float(np.linalg.norm(arm.rigid_tcp(second[:5]) - grasp_tcp))
            > DESCEND_STRAIGHT_M
        ):
            continue
        low, high = 0.0, 1.0
        for _ in range(20):
            middle = 0.5 * (low + high)
            point = (1.0 - middle) * first + middle * second
            if (
                float(np.linalg.norm(arm.rigid_tcp(point[:5]) - grasp_tcp))
                > DESCEND_STRAIGHT_M
            ):
                low = middle
            else:
                high = middle
        join = (index, (1.0 - low) * first + low * second)
        break
    if join is None:
        return None
    index, join_q = join
    before = (
        np.asarray(route_approach[-2], dtype=float)
        if len(route_approach) > 1
        else pregrasp
    )
    curve = _round_corner(checker, before, pregrasp, join_q)
    if curve is None:
        return None
    middle = len(curve) // 2
    approach = (*route_approach[:-1], *curve[: middle + 1])
    descend = (*curve[middle:], join_q, *nodes[index:])
    return approach, descend


def _lift_edge_is_free(
    checker: KinematicCollisionChecker,
    close_q: np.ndarray,
    lift_q: np.ndarray,
    *,
    block_id: str,
    held: HeldBlock | None,
) -> bool:
    """Close → lift edge check with the held block allowed to stay as deep in its
    support as at the grasp pose (the planned grasp places the rigid block several mm
    into the table) but never deeper, and no robot contact."""
    if held is None:
        return checker.edge_is_free(close_q, lift_q, pad_contact_body=block_id)

    def depths(q: np.ndarray) -> dict[tuple[str, str], float] | None:
        """Held-block contact depths at ``q``; ``None`` on any robot contact."""
        found: dict[tuple[str, str], float] = {}
        for contact in checker.contacts(q, pad_contact_body=block_id, held=held):
            if not contact.get("held"):
                return None
            key = (contact["geom1"], contact["geom2"])
            found[key] = max(found.get(key, 0.0), contact["depth_m"])
        return found

    start, goal = np.asarray(close_q), np.asarray(lift_q)
    baseline = depths(start)
    if baseline is None:
        return False
    steps = max(
        1, math.ceil(float(np.max(np.abs(goal - start))) / JOINT_COLLISION_STEP_RAD)
    )
    for alpha in np.linspace(0.0, 1.0, steps + 1)[1:]:
        found = depths((1.0 - alpha) * start + alpha * goal)
        if found is None:
            return False
        for key, depth in found.items():
            if depth > baseline.get(key, 0.0) + 1e-6:
                return False
    return True


def _arc_transport(
    checker: KinematicCollisionChecker,
    arm: Arm,
    close_q: np.ndarray,
    lower_route: tuple[np.ndarray, ...],
    pick_pad: np.ndarray,
    pick_axis: np.ndarray,
    place_pad: np.ndarray,
    place_axis: np.ndarray,
    peak_z: float,
    *,
    block_id: str,
    held: HeldBlock | None,
    lift_tilt_rad: float = 0.0,
) -> tuple[tuple[np.ndarray, ...], ...] | None:
    """(lift, carry, lower) routes and a detail dict of an arc transport, the lift
    tilted toward the place point first, then vertical with the lowest clearances first.

    The lower is the last ``ARC_LOWER_RISES_M`` of the checked box-transport lower
    (vertical or oblique entry), so tight boxes keep the exact collision-free descent;
    a shorter lower (high release, low carry) is kept whole.
    """
    drop_tcp = arm.rigid_tcp(np.asarray(lower_route[-1])[:5])
    lowers = []
    for rise in ARC_LOWER_RISES_M:
        head, tail = split_at_rise(arm, list(lower_route), rise)
        if head:
            lowers.append((rise, (head[-1], *tail)))
    if not lowers:
        # 释放点高、搬运高度低时整段下放不到 5 cm：弧线接整段下放的起点。
        span = float(arm.rigid_tcp(np.asarray(lower_route[0])[:5])[2] - drop_tcp[2])
        lowers = [(span, tuple(np.asarray(q, dtype=float) for q in lower_route))]
    lifts = [(clearance, 0.0) for clearance in ARC_LIFT_CLEARANCES_M]
    if lift_tilt_rad > 0.0:
        lifts.insert(0, (ARC_LIFT_CLEARANCES_M[0], lift_tilt_rad))
    for lift_clearance, tilt in lifts:
        lift_pad = np.asarray(pick_pad, dtype=float) + tilted_lift_offset(
            tilt, lift_clearance, np.asarray(place_pad) - np.asarray(pick_pad)
        )
        lift = _solve_grasp_center_pose(
            arm,
            lift_pad,
            pick_axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=close_q,
            position_limit_m=0.008,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
        )
        if lift is None or not _lift_edge_is_free(
            checker, close_q, lift[0], block_id=block_id, held=held
        ):
            continue
        for rise, lower in lowers:
            end_pad = np.asarray(place_pad, dtype=float) + (
                arm.rigid_tcp(lower[0][:5]) - drop_tcp
            )
            carry = _arc_carry_route(
                checker,
                arm,
                lift[0],
                lower[0],
                lift_pad,
                end_pad,
                pick_axis,
                place_axis,
                max(peak_z, float(end_pad[2])),
                pad_contact_body=block_id,
                held=held,
                lift_tilt_rad=tilt,
            )
            if carry is not None:
                detail = {
                    "lift_clearance_m": lift_clearance,
                    "lift_tilt_rad": tilt,
                    "lower_rise_m": rise,
                }
                return (close_q, lift[0]), carry, lower, detail
    return None


def _radial_xy(env, point: np.ndarray) -> np.ndarray:
    base = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "base")
    return np.asarray(point, float)[:2] - env.data.xpos[base][:2]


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
    style: MotionStyle | None = None,
) -> ObjectPlan | None:
    """First plan by grasp priority class, then geometry level, then grasp within the class."""

    def reject(reason: str) -> None:
        if diagnostics is not None:
            diagnostics[reason] += 1

    if planning_stats is not None:
        planning_stats.object_plan_calls += 1
    max_opening = arm.pad_span_m(OPEN_GRIPPER_PCT) - 0.002
    block = _block_by_name(env, block_id)
    target_box = _box_by_name(env, target_box_id)
    candidates = generate_grasp_candidates(env, block_id)
    ranked_candidates = sorted(
        candidates,
        key=lambda grasp: (
            _target_grasp_priority(grasp, target_box),
            grasp.candidate_id,
        ),
    )
    # 同一优先级的抓取先都试采样几何档，再降档：先抓取后几何档时，首个抓取的斜入不可行就
    # 回退竖直，而同级的另一抓取常能用采样倾角（v5a 诊断：desk 73 个回退物体中 43 个）。
    priority_groups = [
        list(group)
        for _, group in itertools.groupby(
            ranked_candidates,
            key=lambda grasp: _target_grasp_priority(grasp, target_box),
        )
    ]
    levels = _geometry_levels(style)
    spans: tuple[np.ndarray, np.ndarray] | None = None
    if style is not None:
        grid = np.arange(10.0, MAX_STYLED_OPEN_GRIPPER_PCT + 0.5, 1.0)
        spans = (grid, np.array([arm.pad_span_m(pct) for pct in grid]))
    # 放宽档与各几何档位重复的 IK 按参数缓存（_ik_memo）。
    with _ik_memo():
        for tier, pinch_min, wall_clearance in PLANNING_TIERS:
            tier_checker = checker.with_wall_clearance(wall_clearance)
            prefix = "" if tier == "strict" else f"{tier}:"
            for group in priority_groups:
                usable = []
                for grasp in group:
                    if grasp.candidate_id in excluded_grasp_candidates:
                        reject(f"{prefix}excluded_after_dynamic_failure")
                    elif grasp.required_opening_m > max_opening:
                        reject(f"{prefix}gripper_opening")
                    else:
                        usable.append(grasp)
                for geometry, grasp in itertools.product(levels, usable):
                    if planning_stats is not None:
                        planning_stats.candidate_full_plans += 1
                    plan, reason = _plan_object_with_geometry(
                        env,
                        arm,
                        tier_checker,
                        block,
                        target_box,
                        grasp,
                        placement,
                        start_q,
                        geometry,
                        spans,
                        planning_stats,
                        pinch_axis_score_min=pinch_min,
                        tier=tier,
                    )
                    if plan is not None:
                        return plan
                    level = "" if geometry.level == "default" else f"{geometry.level}:"
                    reject(f"{prefix}{level}{reason}")
    return None


def _plan_object_with_geometry(
    env,
    arm: Arm,
    checker: KinematicCollisionChecker,
    block,
    target_box: BoxInstance,
    grasp: GraspCandidate,
    placement: PlacementCandidate,
    start_q: np.ndarray,
    geometry: _PlanGeometry,
    spans: tuple[np.ndarray, np.ndarray] | None,
    planning_stats: _PlanningStats | None,
    *,
    pinch_axis_score_min: float = GRASP_PINCH_AXIS_SCORE_MIN,
    tier: str = "strict",
) -> tuple[ObjectPlan | None, str]:
    block_id = block.name
    open_pct = OPEN_GRIPPER_PCT
    pre_close_pct = None
    if geometry.open_gripper_rad is not None and spans is not None:
        grid, span = spans
        lo, hi = arm.lo[5], arm.hi[5]
        preferred = 100.0 * (geometry.open_gripper_rad - lo) / (hi - lo)
        enough = grid[
            span - 0.002 >= grasp.required_opening_m + STYLED_OPENING_MARGIN_M
        ]
        needed = float(enough[0]) if enough.size else OPEN_GRIPPER_PCT
        open_pct = float(
            np.clip(max(preferred, needed), 0.0, MAX_STYLED_OPEN_GRIPPER_PCT)
        )
        if enough.size and needed < open_pct:
            # 风格化执行在下探末段把夹爪预收到这里（仍比物块宽 STYLED_OPENING_MARGIN_M）。
            pre_close_pct = needed
    pick_axis = np.asarray(grasp.world_pinch_axis)
    pick_fixed_pad = pick_fixed_pad_target(grasp)
    carry_z = CARRY_HEIGHT_M
    if geometry.carry_rise_m is not None:
        carry_z = float(np.clip(pick_fixed_pad[2] + geometry.carry_rise_m, 0.10, 0.19))
    if geometry.approach is None:
        pregrasp_target = pick_fixed_pad + np.array([0.0, 0.0, PREGRASP_HEIGHT_M])
    else:
        # 只在夹爪张合平面内斜向下探：沿夹持轴的水平分量会让一侧夹爪从物块正上方落下。
        tilt, azimuth = geometry.approach
        direction = jaw_plane_direction(
            tilt, azimuth, _radial_xy(env, pick_fixed_pad), pick_axis
        )
        pregrasp_target = pick_fixed_pad - PREGRASP_HEIGHT_M / -direction[2] * direction
    pregrasp = _solve_grasp_center_pose(
        arm,
        pregrasp_target,
        pick_axis,
        grip_pct=open_pct,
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
        grip_pct=open_pct,
        start_q=pregrasp[0] if pregrasp else start_q,
        approach_limit_rad=GRASP_APPROACH_LIMIT_RAD,
        pinch_axis_score_min=pinch_axis_score_min,
        fixed_pad_reference=True,
        signed_pinch_axis=True,
        planning_stats=planning_stats,
    )
    lift = _solve_grasp_center_pose(
        arm,
        np.array([pick_fixed_pad[0], pick_fixed_pad[1], carry_z]),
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
        return None, "pick_ik"

    local_point = np.asarray(grasp.local_point_m)
    local_axis = np.asarray(grasp.local_pinch_axis)
    target_rotation = block_rotation_matrix(
        placement.yaw_rad,
        placement.orientation,
    )
    place_grasp_point = np.asarray(placement.center_m) + target_rotation @ local_point
    place_grasp_point[2] = max(
        place_grasp_point[2],
        _release_object_center_z_m(block, target_box),
    )
    if geometry.release_rise_m is not None:
        place_grasp_point[2] = max(
            place_grasp_point[2],
            min(
                float(np.asarray(grasp.world_point_m)[2]) + geometry.release_rise_m,
                carry_z - 0.03,
            ),
        )
    place_axis = target_rotation @ local_axis
    place_fixed_pad = (
        place_grasp_point
        - (grasp.required_opening_m / 2.0 + GRASP_FACE_CLEARANCE_M) * place_axis
    )
    entry_fixed_pad = None
    hover_fixed_pad = np.array([place_fixed_pad[0], place_fixed_pad[1], carry_z])
    if geometry.place is not None and geometry.place[0] > 1e-6:
        tilt, azimuth = geometry.place
        rise = min(PLACE_ENTRY_HEIGHT_M, carry_z - place_fixed_pad[2] - 0.01)
        if rise > 0.01:
            direction = oblique_direction(
                tilt, azimuth, _radial_xy(env, place_fixed_pad)
            )
            entry_fixed_pad = place_fixed_pad - rise / math.cos(tilt) * direction
            hover_fixed_pad = np.array(
                [entry_fixed_pad[0], entry_fixed_pad[1], carry_z]
            )
    hover = _solve_grasp_center_pose(
        arm,
        hover_fixed_pad,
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
    entry = None
    if entry_fixed_pad is not None:
        entry = _solve_grasp_center_pose(
            arm,
            entry_fixed_pad,
            place_axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            start_q=hover[0] if hover else lift[0],
            position_limit_m=0.008,
            approach_limit_rad=math.radians(70.0),
            fixed_pad_reference=True,
            signed_pinch_axis=True,
            planning_stats=planning_stats,
        )
        if entry is None:
            return None, "place_ik"
    if hover is None or drop is None:
        return None, "place_ik"

    close_q = at_grasp[0].copy()
    close_q[5] = arm.grip_rad(CLOSED_GRIPPER_PCT)
    release_q = drop[0].copy()
    release_q[5] = arm.grip_rad(open_pct)
    retreat_q = hover[0].copy()
    retreat_q[5] = arm.grip_rad(open_pct)
    held = None
    if geometry.check_held_block:
        held = HeldBlock.at_pose(
            arm,
            block_id,
            drop[0],
            place_grasp_point - target_rotation @ local_point,
            block_quaternion_wxyz(placement.yaw_rad, placement.orientation),
        )
    route_approach = _route_with_safe_nodes(
        checker,
        arm,
        start_q,
        pregrasp[0],
        grip_pct=open_pct,
        pinch_axis=pick_axis,
    )
    if geometry.approach is None:
        route_descend = _route_between(
            checker.descent_checker(),
            pregrasp[0],
            at_grasp[0],
            pad_contact_body=block_id,
        )
    else:
        route_descend = _line_route(
            checker.descent_checker(),
            arm,
            pregrasp[0],
            at_grasp[0],
            pregrasp_target,
            pick_fixed_pad,
            pick_axis,
            grip_pct=open_pct,
            pad_contact_body=block_id,
        )
    route_close = _route_between(
        checker,
        at_grasp[0],
        close_q,
        pad_contact_body=block_id,
    )
    route_lift, route_carry, route_lower = _box_transport(
        checker,
        arm,
        close_q,
        lift[0],
        hover[0],
        drop[0],
        entry[0] if entry is not None else None,
        pick_fixed_pad,
        hover_fixed_pad,
        entry_fixed_pad,
        place_fixed_pad,
        pick_axis,
        place_axis,
        carry_z,
        block_id=block_id,
        held=held,
    )
    arc_routes = None
    if geometry.arc and held is not None and route_lower is not None:
        # 抬起与弧线段按抓取时的物块—夹爪关系检查：倾斜下探与倾斜入盒的夹爪姿态不同，
        # 按放置姿态固定的物块在抓取点附近会斜插进桌面几 mm 到几 cm（v4 弧线全部被否）。
        body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, block_id)
        held_at_pick = HeldBlock.at_pose(
            arm,
            block_id,
            close_q,
            env.data.xpos[body].copy(),
            env.data.xquat[body].copy(),
        )
        arc_routes = _arc_transport(
            checker,
            arm,
            close_q,
            route_lower,
            pick_fixed_pad,
            pick_axis,
            place_fixed_pad,
            place_axis,
            carry_z,
            block_id=block_id,
            held=held_at_pick,
            lift_tilt_rad=geometry.lift_tilt_rad,
        )
    if arc_routes is not None:
        route_lift, route_carry, route_lower, arc_detail = arc_routes
    if geometry.arc and route_approach is not None and route_descend is not None:
        route_approach = _round_route_corners(checker, route_approach)
        smoothed = _smooth_approach_corner(checker, arm, route_approach, route_descend)
        if smoothed is not None:
            route_approach, route_descend = smoothed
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
    if any(route is None for route in routes):
        failed = next(
            name
            for name, route in zip(route_names, routes, strict=True)
            if route is None
        )
        return None, f"collision_{failed}"
    segments = list(zip(route_names, routes, strict=True))
    waypoints = _waypoints_with_labels(segments)  # type: ignore[arg-type]
    qpath = [np.asarray(waypoint.qpos_rad) for waypoint in waypoints]
    return ObjectPlan(
        block_id=block_id,
        target_box_id=target_box.name,
        grasp=grasp,
        placement=placement,
        waypoints=waypoints,
        joint_path_length=_route_cost(qpath),
        grasp_position_residual_m=at_grasp[1],
        grasp_pinch_axis_score=at_grasp[2],
        grasp_approach_error_rad=at_grasp[3],
        geometry=None
        if geometry.level == "default" and spans is None and tier == "strict"
        else {
            **geometry.to_dict(),
            "planning_tier": tier,
            "transport_path": "arc" if arc_routes is not None else "box",
            "arc": None if arc_routes is None else arc_detail,
            "open_gripper_pct": open_pct,
            "pre_close_gripper_pct": pre_close_pct,
            "carry_fixed_pad_z_m": carry_z,
            "release_object_center_z_m": float(place_grasp_point[2]),
        },
    ), ""


def _box_transport(
    checker: KinematicCollisionChecker,
    arm: Arm,
    close_q: np.ndarray,
    lift_q: np.ndarray,
    hover_q: np.ndarray,
    drop_q: np.ndarray,
    entry_q: np.ndarray | None,
    pick_fixed_pad: np.ndarray,
    hover_fixed_pad: np.ndarray,
    entry_fixed_pad: np.ndarray | None,
    place_fixed_pad: np.ndarray,
    pick_axis: np.ndarray,
    place_axis: np.ndarray,
    carry_z: float,
    *,
    block_id: str,
    held: HeldBlock | None,
) -> tuple[tuple[np.ndarray, ...] | None, ...]:
    """(lift, carry, lower): vertical lift to ``carry_z``, level carry, then lower."""
    route_lift = _route_between(
        checker,
        close_q,
        lift_q,
        pad_contact_body=block_id,
    )
    route_carry = _cartesian_carry_route(
        checker,
        arm,
        lift_q,
        hover_q,
        pick_fixed_pad,
        hover_fixed_pad,
        pick_axis,
        place_axis,
        pad_contact_body=block_id,
        carry_z=carry_z,
    )
    if route_carry is None:
        route_carry = _route_with_safe_nodes(
            checker,
            arm,
            lift_q,
            hover_q,
            grip_pct=CLOSED_GRIPPER_PCT,
            pinch_axis=place_axis,
            pad_contact_body=block_id,
        )
    if entry_q is None:
        route_lower = (
            (hover_q, drop_q)
            if checker.edge_is_free(
                hover_q, drop_q, pad_contact_body=block_id, held=held
            )
            else None
        )
        if held is None:
            route_lower = _route_between(
                checker,
                hover_q,
                drop_q,
                pad_contact_body=block_id,
            )
    else:
        assert entry_fixed_pad is not None
        tail = _line_route(
            checker,
            arm,
            entry_q,
            drop_q,
            entry_fixed_pad,
            place_fixed_pad,
            place_axis,
            grip_pct=CLOSED_GRIPPER_PCT,
            pad_contact_body=block_id,
            held=held,
        )
        route_lower = (
            None
            if tail is None
            or not checker.edge_is_free(
                hover_q, entry_q, pad_contact_body=block_id, held=held
            )
            else (hover_q, *tail)
        )
    return route_lift, route_carry, route_lower


def _set_block_pose(env, placement: PlacementCandidate) -> None:
    joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{placement.block_id}_free"
    )
    address = int(env.model.jnt_qposadr[joint])
    quaternion = block_quaternion_wxyz(
        placement.yaw_rad,
        placement.orientation,
    )
    env.data.qpos[address : address + 7] = [
        *placement.center_m,
        *quaternion,
    ]
    velocity_address = int(env.model.jnt_dofadr[joint])
    env.data.qvel[velocity_address : velocity_address + 6] = 0.0


def _plan_episode_with_placements(
    env,
    targets: dict[str, str | None],
    object_order: tuple[str, ...],
    placements: dict[str, PlacementCandidate],
    *,
    excluded_grasp_candidates: dict[str, set[str]],
    placement_option_index: int,
    object_plan_cache: dict[tuple[Any, ...], ObjectPlan | None],
    planning_stats: _PlanningStats | None = None,
    style: MotionStyle | None = None,
) -> EpisodePlan | PlanningFailure:
    saved = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy())
    arm = Arm(env.model, env.data)
    initial_q = arm.qpos()
    start_block_qpos = env.data.qpos.copy()
    plans: list[ObjectPlan] = []
    try:
        for block_id in object_order:
            if planning_stats is not None:
                planning_stats.planned_objects += 1
            env.data.qpos[:] = start_block_qpos
            env.data.qvel[:] = 0.0
            for completed in plans:
                _set_block_pose(env, completed.placement)
            mujoco.mj_forward(env.model, env.data)
            checker = KinematicCollisionChecker(env, arm)
            action_start = (
                initial_q if not plans else np.asarray(plans[-1].waypoints[-1].qpos_rad)
            )
            placement = placements[block_id]
            completed_placements = tuple(
                (
                    completed.block_id,
                    completed.placement.center_m,
                    round(completed.placement.yaw_rad, 9),
                    completed.placement.orientation,
                )
                for completed in plans
            )
            cache_key = (
                block_id,
                placement.center_m,
                round(placement.yaw_rad, 9),
                placement.orientation,
                completed_placements,
                tuple(np.round(action_start, 9)),
                tuple(sorted(excluded_grasp_candidates.get(block_id, set()))),
                style,
            )
            diagnostics: Counter[str] = Counter()
            if cache_key not in object_plan_cache:
                target_box_id = targets[block_id]
                assert target_box_id is not None
                object_plan_cache[cache_key] = _plan_one_object(
                    env,
                    arm,
                    checker,
                    block_id,
                    target_box_id,
                    placement,
                    action_start,
                    diagnostics,
                    frozenset(excluded_grasp_candidates.get(block_id, set())),
                    planning_stats,
                    style,
                )
            plan = object_plan_cache[cache_key]
            if plan is None:
                return PlanningFailure(
                    "no_left_to_right_object_plan",
                    {
                        "block_id": block_id,
                        "object_order": list(object_order),
                        "placement_option_index": placement_option_index,
                        "failed_candidate_reasons": dict(diagnostics),
                    },
                )
            plans.append(plan)

        env.data.qpos[:] = start_block_qpos
        env.data.qvel[:] = 0.0
        for completed in plans:
            _set_block_pose(env, completed.placement)
        mujoco.mj_forward(env.model, env.data)
        checker = KinematicCollisionChecker(env, arm)
        action_start = (
            initial_q if not plans else np.asarray(plans[-1].waypoints[-1].qpos_rad)
        )
        final_waypoints = _plan_return_home(checker, arm, action_start)
        if final_waypoints is None:
            return PlanningFailure(
                "no_collision_free_return_home",
                {
                    "object_order": list(object_order),
                    "placement_option_index": placement_option_index,
                },
            )
        final_qpath = [
            action_start,
            *(np.asarray(waypoint.qpos_rad) for waypoint in final_waypoints),
        ]
        return EpisodePlan(
            object_plans=tuple(plans),
            placement_targets=placements,
            total_joint_path_length=(
                sum(plan.joint_path_length for plan in plans) + _route_cost(final_qpath)
            ),
            placement_option_index=placement_option_index,
            final_waypoints=final_waypoints,
            transition_mode="continuous",
        )
    finally:
        env.data.qpos[:], env.data.qvel[:], env.data.ctrl[:] = saved
        mujoco.mj_forward(env.model, env.data)


def _left_to_right_object_order(
    env,
    targets: dict[str, str | None],
) -> tuple[str, ...]:
    """Sort targeted blocks by their initial center x, then by id."""
    targeted = [block_id for block_id, box_id in targets.items() if box_id]
    center_x = {
        block_id: float(
            env.data.xpos[
                mujoco.mj_name2id(
                    env.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    block_id,
                )
            ][0]
        )
        for block_id in targeted
    }
    return tuple(sorted(targeted, key=lambda block_id: (center_x[block_id], block_id)))


def plan_episode(
    env,
    targets: dict[str, str | None],
    *,
    excluded_grasp_candidates: dict[str, set[str]] | None = None,
    style: MotionStyle | None = None,
) -> EpisodePlan | PlanningFailure:
    """Plan box packing and motion in global left-to-right object order.

    ``style`` adds its sampled approach / carry / release geometry with fallbacks
    (see ``_geometry_levels``); ``None`` plans the conservative default geometry.
    """
    planning_started = perf_counter()
    planning_stats = _PlanningStats()

    def finish(
        result: EpisodePlan | PlanningFailure,
    ) -> EpisodePlan | PlanningFailure:
        planning_stats.timings_s["planning_search"] = perf_counter() - planning_started
        return _with_planning_metrics(result, planning_stats)

    unknown = set(targets) - {block.name for block in env.blocks}
    if unknown:
        return finish(
            PlanningFailure(
                "unknown_target_blocks",
                {"blocks": sorted(unknown)},
            )
        )
    object_order = _left_to_right_object_order(env, targets)
    if not object_order:
        return finish(
            EpisodePlan(
                object_plans=(),
                placement_targets={},
                total_joint_path_length=0.0,
            )
        )
    excluded = {} if excluded_grasp_candidates is None else excluded_grasp_candidates
    placement_started = perf_counter()
    placement_options = plan_box_placement_options(
        env,
        targets,
        max_solutions=MAX_PLACEMENT_PLAN_ATTEMPTS,
        planning_stats=planning_stats,
    )
    planning_stats.timings_s["placement_planning"] = perf_counter() - placement_started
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
            object_order,
            placements,
            excluded_grasp_candidates=excluded,
            placement_option_index=option_index,
            object_plan_cache=object_plan_cache,
            planning_stats=planning_stats,
            style=style,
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
                    "target_blocks": list(object_order),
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
                        "option_index": failure.details.get("placement_option_index"),
                        "reason": failure.reason,
                    }
                    for failure in option_failures
                ],
            },
        )
    )


def _replan_continuous_suffix(
    env,
    targets: dict[str, str | None],
    reference_plan: EpisodePlan,
    *,
    excluded_grasp_candidates: dict[str, set[str]],
    start_index: int,
    planning_stats: _PlanningStats,
    style: MotionStyle | None = None,
) -> EpisodePlan | PlanningFailure:
    """Replan a fixed-order suffix from each preceding placement retreat."""
    if not 0 <= start_index <= len(reference_plan.object_plans):
        raise ValueError("start_index is outside the reference plan")
    saved = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy())
    arm = Arm(env.model, env.data)
    initial_q = arm.qpos()
    start_block_qpos = env.data.qpos.copy()
    object_plans = list(reference_plan.object_plans[:start_index])
    action_start = (
        initial_q
        if not object_plans
        else np.asarray(object_plans[-1].waypoints[-1].qpos_rad)
    )
    try:
        for index in range(start_index, len(reference_plan.object_plans)):
            planning_stats.planned_objects += 1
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
                style,
            )
            if planned is None:
                return PlanningFailure(
                    "no_continuous_object_plan",
                    {
                        "block_id": block_id,
                        "object_index": index,
                        "object_order": [
                            item.block_id for item in reference_plan.object_plans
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
                    "placement_option_index": (reference_plan.placement_option_index),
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
            placement_option_index=reference_plan.placement_option_index,
            final_waypoints=final_waypoints,
            transition_mode="continuous",
        )
    finally:
        env.data.qpos[:], env.data.qvel[:], env.data.ctrl[:] = saved
        mujoco.mj_forward(env.model, env.data)


def replan_failed_object(
    env,
    targets: dict[str, str | None],
    plan: EpisodePlan,
    block_id: str,
    *,
    excluded_grasp_candidates: set[str],
    style: MotionStyle | None = None,
) -> EpisodePlan | PlanningFailure:
    """Preserve the successful prefix and replan the failed continuous suffix."""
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

    result = _replan_continuous_suffix(
        env,
        targets,
        plan,
        excluded_grasp_candidates={block_id: set(excluded_grasp_candidates)},
        start_index=index,
        planning_stats=stats,
        style=style,
    )
    stats.timings_s["continuous_suffix_fallback_planning"] = (
        perf_counter() - planning_started
    )
    return _with_planning_metrics(result, stats)


__all__ = [
    "plan_episode",
    "replan_failed_object",
]
