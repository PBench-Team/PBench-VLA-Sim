"""Frozen box layouts and reproducible DESK01 v2 block sampling."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from tasks.desk01_v2.catalog import (
    BLOCK_EXTENT_XY_M,
    BOX_OUTER_X_M,
    BOX_OUTER_Y_M,
    scene_for_task,
)

AssetRole = Literal["box", "block"]
AssetOrientation = Literal["flat", "upright"]

TABLE_X_BOUNDS_M = (-0.225, 0.225)
TABLE_Y_BOUNDS_M = (0.0, 0.450)
TABLE_EDGE_CLEARANCE_M = 0.010
ASSET_CLEARANCE_M = 0.010
INITIAL_ROBOT_CLEARANCE_M = 0.003
BLOCK_REACH_RADIUS_M = (0.115, 0.390)
BOX_WALL_M = 0.010
MAX_LAYOUT_ATTEMPTS = 2_000
MAX_POSE_ATTEMPTS_PER_ASSET = 250
SAMPLING_MODES = ("task_layout", "task_layout_restricted")
CUBOID_UPRIGHT_PROBABILITY = 0.40
BLOCK_HEIGHT_M = 0.030
CUBOID_UPRIGHT_HEIGHT_M = 0.050

TASK_BLOCK_CENTER_Y_MAX_M = {"D4": 0.180}
# 盒子固定在命名盒位（与真机布局一致，不抖动）；只扩大物块采样域（正前方带）。
LAYOUT_VERSION = "desk01_v2_layout_v3_front_band"
TASK_BOX_LAYOUTS_M: dict[str, dict[str, dict[str, tuple[float, float]]]] = {
    "D1": {
        "blue_left_red_right": {
            "small_blue": (-0.090, 0.320),
            "small_red": (0.090, 0.320),
        },
        "blue_right_red_left": {
            "small_blue": (0.090, 0.320),
            "small_red": (-0.090, 0.320),
        },
    },
    "D2": {"medium_left_5cm": {"medium_red": (-0.050, 0.270)}},
    "D3": {"medium_right_5cm": {"medium_blue": (0.050, 0.270)}},
    "D4": {
        "red_left_yellow_right": {
            "medium_red": (-0.090, 0.270),
            "small_yellow": (0.140, 0.270),
        },
        "red_right_yellow_left": {
            "medium_red": (0.090, 0.270),
            "small_yellow": (-0.140, 0.270),
        },
    },
    "D5": {
        "box_middle_right": {"medium_yellow": (0.075, 0.250)},
        "box_middle_left": {"medium_yellow": (-0.075, 0.250)},
    },
}


@dataclass(frozen=True)
class AssetPlacement:
    """One catalog asset materialized at a sampled pose."""

    asset_id: str
    role: AssetRole
    center_m: tuple[float, float, float]
    yaw_rad: float
    orientation: AssetOrientation = "flat"

    @property
    def center_xy(self) -> np.ndarray:
        return np.asarray(self.center_m[:2], dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.asset_id,
            "role": self.role,
            "center_m": list(self.center_m),
            "yaw_rad": self.yaw_rad,
            "orientation": self.orientation,
        }


@dataclass(frozen=True)
class SceneInstance:
    """A reproducible randomized realization of one scene catalog entry."""

    scene_id: str
    layout_seed: int
    boxes: tuple[AssetPlacement, ...]
    blocks: tuple[AssetPlacement, ...]
    task_index: int | None = None
    sampling_mode: str = "task_layout"
    layout_id: str | None = None
    sampling_proposals: int = 0
    sampling_rejections: tuple[tuple[str, int], ...] = ()

    @property
    def placements(self) -> tuple[AssetPlacement, ...]:
        return (*self.boxes, *self.blocks)

    def placement(self, asset_id: str) -> AssetPlacement:
        for item in self.placements:
            if item.asset_id == asset_id:
                return item
        raise KeyError(asset_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "layout_seed": self.layout_seed,
            "task_index": self.task_index,
            "sampling_mode": self.sampling_mode,
            "layout_id": self.layout_id,
            "sampling_proposals": self.sampling_proposals,
            "sampling_rejections": dict(self.sampling_rejections),
            "boxes": [item.to_dict() for item in self.boxes],
            "blocks": [item.to_dict() for item in self.blocks],
        }


def task_layout_ids(scene: dict[str, Any], task_index: int) -> tuple[str, ...]:
    """Return the named box layouts allowed for one scene/task."""
    scene_id = scene["scene_id"]
    if scene_id == "D1":
        expected = {0: "blue_left_red_right", 1: "blue_right_red_left"}
        try:
            return (expected[task_index],)
        except KeyError as exc:
            raise IndexError(f"D1 has no layout for task {task_index}") from exc
    try:
        return tuple(TASK_BOX_LAYOUTS_M[scene_id])
    except KeyError as exc:
        raise ValueError(f"scene {scene_id!r} has no layouts") from exc


def restricted_task_block_center_y_max(scene: dict[str, Any]) -> float:
    try:
        return TASK_BLOCK_CENTER_Y_MAX_M[scene["scene_id"]]
    except KeyError as exc:
        raise ValueError(
            f"scene {scene['scene_id']!r} has no restricted block domain"
        ) from exc


def task_box_placements(
    scene: dict[str, Any],
    task_index: int,
    layout_id: str | None = None,
) -> tuple[AssetPlacement, ...]:
    """Materialize one named D1-D5 box layout (nominal centers, zero yaw)."""
    allowed = task_layout_ids(scene, task_index)
    if layout_id is None:
        if len(allowed) != 1:
            raise ValueError(
                f"{scene['scene_id']}/task{task_index} requires one of {allowed}"
            )
        layout_id = allowed[0]
    if layout_id not in allowed:
        raise ValueError(
            f"layout {layout_id!r} is invalid for "
            f"{scene['scene_id']}/task{task_index}; choose one of {allowed}"
        )
    centers = TASK_BOX_LAYOUTS_M[scene["scene_id"]][layout_id]
    expected_ids = {box["id"] for box in scene["boxes"]}
    if set(centers) != expected_ids:
        raise ValueError(f"layout {layout_id!r} does not match the scene boxes")
    return tuple(
        AssetPlacement(
            asset_id=box["id"],
            role="box",
            center_m=(*centers[box["id"]], 0.0),
            yaw_rad=0.0,
        )
        for box in scene["boxes"]
    )


def _validate_task_layout(
    scene: dict[str, Any],
    task_index: int,
    layout_id: str | None,
    boxes: Sequence[AssetPlacement],
) -> list[str]:
    nominal = task_box_placements(scene, task_index, layout_id)
    if tuple(boxes) != nominal:
        return [f"boxes do not match named layout {layout_id!r}"]
    return []


@dataclass(frozen=True)
class _LocalRect:
    center_xy: tuple[float, float]
    half_xy: tuple[float, float]


# Conservative XY projections of initial-pose robot collision geometry that
# intersects the 0--60 mm asset height band: shoulder at the table edge, the
# closed jaws hanging over the near-center table (y 0.048–0.139 m at home, tip
# 13–20 mm above the table), and
# the wrist camera on its left.  The jaws open only after the first approach has
# lifted them (planner collision checks cover the opening sweep), so the band in
# front of the jaws stays available: real operators place 12.5 % of the blocks
# directly in front of the robot, mostly 0.14–0.20 m from the table edge.
INITIAL_ROBOT_EXCLUSION_RECTS_M = (
    _LocalRect((0.000, 0.025), (0.050, 0.030)),
    _LocalRect((0.006, 0.095), (0.026, 0.047)),
    _LocalRect((-0.060, 0.107), (0.030, 0.035)),
)


def _local_parts(
    role: AssetRole,
    attrs: dict[str, str],
    orientation: AssetOrientation = "flat",
) -> tuple[_LocalRect, ...]:
    if role == "box":
        half = (
            BOX_OUTER_X_M[attrs["size"]] / 2.0,
            BOX_OUTER_Y_M[attrs["size"]] / 2.0,
        )
        return (_LocalRect((0.0, 0.0), half),)

    shape = attrs["shape"]
    if shape == "cuboid" and orientation == "upright":
        extent_x = BLOCK_EXTENT_XY_M[shape][0]
        return (_LocalRect((0.0, 0.0), (extent_x / 2.0, BLOCK_HEIGHT_M / 2.0)),)
    if shape == "l_block":
        # Matches tasks.assets.desk.model._block_collision_xml exactly.
        return (
            _LocalRect((0.0, -0.030), (0.030, 0.010)),
            _LocalRect((-0.020, 0.010), (0.010, 0.030)),
        )
    extent = BLOCK_EXTENT_XY_M[shape]
    return (_LocalRect((0.0, 0.0), (extent[0] / 2.0, extent[1] / 2.0)),)


def _initial_robot_collision_parts(
    role: AssetRole,
    attrs: dict[str, str],
    orientation: AssetOrientation = "flat",
) -> tuple[_LocalRect, ...]:
    """Return asset solids in the robot's initial 0--60 mm height band."""
    if role == "block":
        return _local_parts(role, attrs, orientation)
    outer_x = BOX_OUTER_X_M[attrs["size"]]
    outer_y = BOX_OUTER_Y_M[attrs["size"]]
    return (
        _LocalRect(
            (-outer_x / 2.0 + BOX_WALL_M / 2.0, 0.0),
            (BOX_WALL_M / 2.0, outer_y / 2.0),
        ),
        _LocalRect(
            (outer_x / 2.0 - BOX_WALL_M / 2.0, 0.0),
            (BOX_WALL_M / 2.0, outer_y / 2.0),
        ),
        _LocalRect(
            (0.0, -outer_y / 2.0 + BOX_WALL_M / 2.0),
            ((outer_x - 2.0 * BOX_WALL_M) / 2.0, BOX_WALL_M / 2.0),
        ),
        _LocalRect(
            (0.0, outer_y / 2.0 - BOX_WALL_M / 2.0),
            ((outer_x - 2.0 * BOX_WALL_M) / 2.0, BOX_WALL_M / 2.0),
        ),
    )


def _rotation(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s], [s, c]], dtype=float)


def _rect_world(
    local: _LocalRect,
    center_xy: np.ndarray,
    yaw_rad: float,
    *,
    inflate_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(center, half, axes)`` for one oriented rectangle."""
    axes = _rotation(yaw_rad)
    center = center_xy + axes @ np.asarray(local.center_xy, dtype=float)
    half = np.asarray(local.half_xy, dtype=float) + inflate_m
    return center, half, axes


def _rect_corners(
    local: _LocalRect,
    center_xy: np.ndarray,
    yaw_rad: float,
) -> np.ndarray:
    center, half, axes = _rect_world(local, center_xy, yaw_rad)
    signs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
    return signs * half @ axes.T + center


def _rectangles_overlap(
    first: tuple[np.ndarray, np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> bool:
    """Separating-axis test for two oriented rectangles."""
    center_a, half_a, axes_a = first
    center_b, half_b, axes_b = second
    delta = center_b - center_a
    for axis in (*axes_a.T, *axes_b.T):
        radius_a = float(np.sum(half_a * np.abs(axes_a.T @ axis)))
        radius_b = float(np.sum(half_b * np.abs(axes_b.T @ axis)))
        if abs(float(delta @ axis)) >= radius_a + radius_b:
            return False
    return True


def placement_parts(
    placement: AssetPlacement,
    attrs: dict[str, str],
    *,
    inflate_m: float = 0.0,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """Return world oriented rectangles for an asset's exact collision footprint."""
    return tuple(
        _rect_world(
            part,
            placement.center_xy,
            placement.yaw_rad,
            inflate_m=inflate_m,
        )
        for part in _local_parts(placement.role, attrs, placement.orientation)
    )


def placement_corners(
    placement: AssetPlacement,
    attrs: dict[str, str],
) -> tuple[np.ndarray, ...]:
    """Return each exact footprint part as four world-space corners."""
    return tuple(
        _rect_corners(part, placement.center_xy, placement.yaw_rad)
        for part in _local_parts(placement.role, attrs, placement.orientation)
    )


def placements_overlap(
    first: AssetPlacement,
    first_attrs: dict[str, str],
    second: AssetPlacement,
    second_attrs: dict[str, str],
    *,
    clearance_m: float = ASSET_CLEARANCE_M,
) -> bool:
    """Return whether two footprints intersect after applying pair clearance."""
    inflate = clearance_m / 2.0
    return any(
        _rectangles_overlap(part_a, part_b)
        for part_a in placement_parts(first, first_attrs, inflate_m=inflate)
        for part_b in placement_parts(second, second_attrs, inflate_m=inflate)
    )


def _placement_overlaps_initial_robot_proxy(
    placement: AssetPlacement,
    attrs: dict[str, str],
) -> bool:
    inflate = INITIAL_ROBOT_CLEARANCE_M / 2.0
    asset_parts = tuple(
        _rect_world(
            part,
            placement.center_xy,
            placement.yaw_rad,
            inflate_m=inflate,
        )
        for part in _initial_robot_collision_parts(
            placement.role,
            attrs,
            placement.orientation,
        )
    )
    robot_parts = tuple(
        _rect_world(
            part,
            np.zeros(2),
            0.0,
            inflate_m=inflate,
        )
        for part in INITIAL_ROBOT_EXCLUSION_RECTS_M
    )
    return any(
        _rectangles_overlap(asset_part, robot_part)
        for asset_part in asset_parts
        for robot_part in robot_parts
    )


def placement_overlaps_initial_robot(
    placement: AssetPlacement,
    attrs: dict[str, str],
) -> bool:
    """Conservatively reject low blocks intersecting the initial robot.

    Boxes are thin-walled and may safely surround empty XY space occupied by
    this coarse proxy. Their actual geometry is left to the later MuJoCo
    physics gate.
    """
    return bool(
        placement.role == "block"
        and _placement_overlaps_initial_robot_proxy(placement, attrs)
    )


def _fits_table(placement: AssetPlacement, attrs: dict[str, str]) -> bool:
    x_min = TABLE_X_BOUNDS_M[0] + TABLE_EDGE_CLEARANCE_M
    x_max = TABLE_X_BOUNDS_M[1] - TABLE_EDGE_CLEARANCE_M
    y_min = TABLE_Y_BOUNDS_M[0] + TABLE_EDGE_CLEARANCE_M
    y_max = TABLE_Y_BOUNDS_M[1] - TABLE_EDGE_CLEARANCE_M
    corners = np.vstack(
        [
            _rect_corners(part, placement.center_xy, placement.yaw_rad)
            for part in _local_parts(
                placement.role,
                attrs,
                placement.orientation,
            )
        ]
    )
    return bool(
        np.all((x_min <= corners[:, 0]) & (corners[:, 0] <= x_max))
        and np.all((y_min <= corners[:, 1]) & (corners[:, 1] <= y_max))
    )


def _block_center_is_reachable(placement: AssetPlacement) -> bool:
    if placement.role != "block":
        return True
    radius = float(np.linalg.norm(placement.center_xy))
    return BLOCK_REACH_RADIUS_M[0] <= radius <= BLOCK_REACH_RADIUS_M[1]


def _center_sampling_bounds(
    role: AssetRole,
    attrs: dict[str, str],
    yaw_rad: float,
    orientation: AssetOrientation,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    origin = np.zeros(2)
    corners = np.vstack(
        [
            _rect_corners(part, origin, yaw_rad)
            for part in _local_parts(role, attrs, orientation)
        ]
    )
    x_bounds = (
        TABLE_X_BOUNDS_M[0] + TABLE_EDGE_CLEARANCE_M - float(corners[:, 0].min()),
        TABLE_X_BOUNDS_M[1] - TABLE_EDGE_CLEARANCE_M - float(corners[:, 0].max()),
    )
    y_bounds = (
        TABLE_Y_BOUNDS_M[0] + TABLE_EDGE_CLEARANCE_M - float(corners[:, 1].min()),
        TABLE_Y_BOUNDS_M[1] - TABLE_EDGE_CLEARANCE_M - float(corners[:, 1].max()),
    )
    if x_bounds[0] > x_bounds[1] or y_bounds[0] > y_bounds[1]:
        return None
    return x_bounds, y_bounds


def _attrs_by_id(scene: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        **{box["id"]: box for box in scene["boxes"]},
        **{block["id"]: block for block in scene["blocks"]},
    }


def _sample_pose(
    rng: np.random.Generator,
    role: AssetRole,
    attrs: dict[str, str],
    orientation: AssetOrientation,
) -> AssetPlacement | None:
    yaw = float(rng.uniform(-math.pi, math.pi))
    bounds = _center_sampling_bounds(role, attrs, yaw, orientation)
    if bounds is None:
        return None
    x_bounds, y_bounds = bounds
    x = float(rng.uniform(*x_bounds))
    y = float(rng.uniform(*y_bounds))
    if role == "box":
        z = 0.0
    elif orientation == "upright":
        z = CUBOID_UPRIGHT_HEIGHT_M / 2.0
    else:
        z = BLOCK_HEIGHT_M / 2.0
    return AssetPlacement(
        asset_id=attrs["id"],
        role=role,
        center_m=(x, y, z),
        yaw_rad=yaw,
        orientation=orientation,
    )


def _sample_orientation(
    rng: np.random.Generator,
    role: AssetRole,
    attrs: dict[str, str],
) -> AssetOrientation:
    if role == "block" and attrs["shape"] == "cuboid":
        return "upright" if float(rng.random()) < CUBOID_UPRIGHT_PROBABILITY else "flat"
    return "flat"


def block_rotation_matrix(
    yaw_rad: float,
    orientation: AssetOrientation,
) -> np.ndarray:
    """Return the block-local to world rotation for a sampled pose."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    if orientation == "flat":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if orientation == "upright":
        # Rx(-pi/2) puts the cuboid visual hole (local +Y) against the table.
        return np.array([[c, 0.0, -s], [s, 0.0, c], [0.0, -1.0, 0.0]])
    raise ValueError(f"unsupported block orientation {orientation!r}")


def block_quaternion_wxyz(
    yaw_rad: float,
    orientation: AssetOrientation,
) -> tuple[float, float, float, float]:
    """Return ``Rz(yaw)`` or ``Rz(yaw) * Rx(-pi/2)`` as a quaternion."""
    half_yaw = yaw_rad / 2.0
    c, s = math.cos(half_yaw), math.sin(half_yaw)
    if orientation == "flat":
        return (c, 0.0, 0.0, s)
    if orientation != "upright":
        raise ValueError(f"unsupported block orientation {orientation!r}")
    half_roll = math.sqrt(0.5)
    return (
        c * half_roll,
        -c * half_roll,
        -s * half_roll,
        s * half_roll,
    )


def instantiate_scene(
    scene: dict[str, Any],
    seed: int,
    *,
    task_index: int | None = None,
    sampling_mode: str | None = None,
    layout_id: str | None = None,
) -> SceneInstance:
    """Sample one deterministic, non-overlapping scene instance."""
    if task_index is not None and not 0 <= task_index < len(scene["tasks"]):
        raise IndexError(
            f"task index {task_index} is outside scene {scene['scene_id']}"
        )
    if task_index is None:
        raise ValueError("DESK01 v2 layouts require task_index")
    active_scene = scene_for_task(scene, task_index)
    attrs_by_id = _attrs_by_id(active_scene)
    rng = np.random.default_rng(seed)
    if sampling_mode is None:
        sampling_mode = "task_layout"
    if sampling_mode not in SAMPLING_MODES:
        raise ValueError(f"unsupported sampling mode {sampling_mode!r}")
    task_block_center_y_max: float | None = None
    allowed_layouts = task_layout_ids(active_scene, task_index)
    if layout_id is None and len(allowed_layouts) == 1:
        layout_id = allowed_layouts[0]
    boxes = task_box_placements(active_scene, task_index, layout_id)
    if sampling_mode == "task_layout_restricted":
        task_block_center_y_max = restricted_task_block_center_y_max(active_scene)
    assets: list[tuple[AssetRole, dict[str, str]]] = [
        ("block", block) for block in active_scene["blocks"]
    ]
    proposal_count = 0
    rejections: Counter[str] = Counter()

    for _ in range(MAX_LAYOUT_ATTEMPTS):
        order = list(assets)
        rng.shuffle(order)
        placed: list[AssetPlacement] = list(boxes)
        for role, attrs in order:
            accepted = None
            orientation = _sample_orientation(rng, role, attrs)
            for _ in range(MAX_POSE_ATTEMPTS_PER_ASSET):
                proposal_count += 1
                candidate = _sample_pose(rng, role, attrs, orientation)
                if candidate is None or not _fits_table(candidate, attrs):
                    rejections["outside_table"] += 1
                    continue
                if not _block_center_is_reachable(candidate):
                    rejections["block_reachability"] += 1
                    continue
                if (
                    task_block_center_y_max is not None
                    and candidate.center_m[1] > task_block_center_y_max
                ):
                    rejections["outside_task_layout_restricted_y"] += 1
                    continue
                if role == "block" and placement_overlaps_initial_robot(
                    candidate, attrs
                ):
                    rejections["initial_robot_occupancy"] += 1
                    continue
                if any(
                    placements_overlap(
                        candidate,
                        attrs,
                        existing,
                        attrs_by_id[existing.asset_id],
                    )
                    for existing in placed
                ):
                    rejections["asset_clearance"] += 1
                    continue
                accepted = candidate
                break
            if accepted is None:
                rejections["layout_restart"] += 1
                break
            placed.append(accepted)
        else:
            by_id = {item.asset_id: item for item in placed}
            instance = SceneInstance(
                scene_id=scene["scene_id"],
                layout_seed=int(seed),
                task_index=task_index,
                sampling_mode=sampling_mode,
                layout_id=layout_id,
                sampling_proposals=proposal_count,
                sampling_rejections=tuple(sorted(rejections.items())),
                boxes=tuple(by_id[box["id"]] for box in active_scene["boxes"]),
                blocks=tuple(by_id[block["id"]] for block in active_scene["blocks"]),
            )
            errors = validate_instance_geometry(active_scene, instance)
            if not errors:
                return instance
    raise RuntimeError(
        f"failed to sample a valid layout for scene {scene['scene_id']!r}, seed={seed}"
    )


def validate_instance_geometry(
    scene: dict[str, Any],
    instance: SceneInstance,
) -> list[str]:
    """Validate IDs, table containment, and pairwise clearance."""
    errors: list[str] = []
    if instance.scene_id != scene["scene_id"]:
        errors.append(
            f"instance scene_id={instance.scene_id!r} does not match {scene['scene_id']!r}"
        )
    active_scene = (
        scene_for_task(scene, instance.task_index)
        if instance.task_index is not None
        else scene
    )
    expected_boxes = [box["id"] for box in active_scene["boxes"]]
    expected_blocks = [block["id"] for block in active_scene["blocks"]]
    if [item.asset_id for item in instance.boxes] != expected_boxes:
        errors.append("box IDs/order do not match the scene template")
    if [item.asset_id for item in instance.blocks] != expected_blocks:
        errors.append("block IDs/order do not match the scene template")
    if instance.task_index is not None and not 0 <= instance.task_index < len(
        scene["tasks"]
    ):
        errors.append(
            f"task_index {instance.task_index} is outside the scene task list"
        )

    attrs_by_id = _attrs_by_id(active_scene)
    for item in instance.placements:
        values = (*item.center_m, item.yaw_rad)
        if not np.all(np.isfinite(values)):
            errors.append(f"{item.asset_id}: pose contains non-finite values")
            continue
        attrs = attrs_by_id.get(item.asset_id)
        if item.orientation == "upright" and (
            item.role != "block" or attrs is None or attrs.get("shape") != "cuboid"
        ):
            errors.append(
                f"{item.asset_id}: upright orientation is only valid for cuboids"
            )
            continue
        if attrs is not None and not _fits_table(item, attrs):
            errors.append(f"{item.asset_id}: oriented footprint leaves the table")
        if not _block_center_is_reachable(item):
            errors.append(f"{item.asset_id}: block center is outside calibrated reach")
        if attrs is not None and placement_overlaps_initial_robot(item, attrs):
            errors.append(
                f"{item.asset_id}: footprint intersects initial robot occupancy"
            )

    placements = instance.placements
    for index, first in enumerate(placements):
        if first.asset_id not in attrs_by_id:
            continue
        for second in placements[index + 1 :]:
            if second.asset_id not in attrs_by_id:
                continue
            if placements_overlap(
                first,
                attrs_by_id[first.asset_id],
                second,
                attrs_by_id[second.asset_id],
            ):
                errors.append(
                    f"{first.asset_id}/{second.asset_id}: footprints violate "
                    f"{ASSET_CLEARANCE_M * 1000:.0f} mm clearance"
                )
    if instance.sampling_mode in {"task_layout", "task_layout_restricted"}:
        if instance.task_index is None:
            errors.append(f"{instance.sampling_mode} requires task_index")
        else:
            errors.extend(
                _validate_task_layout(
                    active_scene,
                    instance.task_index,
                    instance.layout_id,
                    instance.boxes,
                )
            )
            if instance.sampling_mode == "task_layout_restricted":
                y_max = restricted_task_block_center_y_max(active_scene)
                for block in instance.blocks:
                    if block.center_m[1] > y_max + 1e-12:
                        errors.append(
                            f"{block.asset_id}: center y exceeds restricted "
                            f"task-layout limit y={y_max:.3f} m"
                        )
    return errors


__all__ = [
    "ASSET_CLEARANCE_M",
    "BLOCK_REACH_RADIUS_M",
    "CUBOID_UPRIGHT_PROBABILITY",
    "SAMPLING_MODES",
    "TABLE_EDGE_CLEARANCE_M",
    "TASK_BLOCK_CENTER_Y_MAX_M",
    "TASK_BOX_LAYOUTS_M",
    "AssetOrientation",
    "AssetPlacement",
    "SceneInstance",
    "block_quaternion_wxyz",
    "block_rotation_matrix",
    "instantiate_scene",
    "placement_corners",
    "placements_overlap",
    "restricted_task_block_center_y_max",
    "task_box_placements",
    "task_layout_ids",
    "validate_instance_geometry",
]
