"""Physical and semantic success criteria for the toaster subtasks.

The helpers in this module deliberately separate three questions:

* is a bread slice stably released at the requested physical target;
* did a mechanism cross from the opposite endpoint to the requested endpoint;
* did the complete task preserve everything it was not meant to change.

This makes the boundary cases usable by both the scripted expert and S2 tests.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Sequence

import mujoco
import numpy as np
from tasks.assets.toaster.model import (
    BREAD_BOX_FLOOR_TOP_LOCAL_Z_M,
    BREAD_BOX_OPENING_HALF_Y_M,
    BREAD_BOX_PARTS,
    BREAD_BOX_RIM_LOCAL_Z_M,
    BREAD_TILT_ANGLE_RAD,
    toaster_slot_collision_geom_names,
)
from tasks.common.placement import body_aabb, collision_geoms, containment_metrics
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, ROBOT_JOINT_NAMES
from tasks.toaster.catalog import (
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    PrimitiveStep,
    TaskSpec,
)
from tasks.toaster.instance import (
    BREAD_COLLISION_HALF_Y_M,
    BREAD_COLLISION_HALF_Z_M,
    BREAD_FREE_JOINT_BY_ID,
    CONTAINER_BODY_BY_POSITION,
    ROCKER_JOINT_NAME,
    SLIDER_JOINT_NAME,
    SWITCH_JOINT_BY_COLOR,
    TOASTER_SLOT_REFERENCE_SITE_BY_SIDE,
)

if TYPE_CHECKING:
    from tasks.toaster.environment import ToasterEnv

SwitchColor = Literal["black", "white"]
SliderDirection = Literal["down", "up"]

MAX_INSERTION_AXIS_ERROR_DEG = 10.0
MAX_PLACEMENT_LONG_AXIS_ERROR_DEG = 5.0
MAX_INSERTION_CARTESIAN_STEP_M = 0.004
MAX_INSERTION_LATERAL_STEP_M = 0.001
# Provisional numerical tolerance: keep the strict current behavior until an
# 87-server insertion trace provides a measured per-frame rebound boundary.
MAX_INSERTION_UPWARD_REBOUND_M = 0.001
LINEAR_SPEED_LIMIT_M_S = 0.05
ANGULAR_SPEED_LIMIT_RAD_S = 0.5
MIN_CONTAINER_SOLID_XY_FRACTION = 0.5

BLACK_ENDPOINT_MAX_RAD = 0.01
WHITE_ENDPOINT_MIN_RAD = 0.15
BLACK_EXIT_MIN_RAD = 0.03
WHITE_EXIT_MAX_RAD = 0.13
SWITCH_DEBOUNCE_FRAMES = 3

SLIDER_DOWN_MAX_M = -0.025
SLIDER_UP_MIN_M = -0.001

SLOT_LONG_AXIS_MARGIN_M = 0.002
SLOT_THICKNESS_AXIS_MARGIN_M = 0.006
MAX_SLOT_SUPPORTED_TILT_DEG = float(np.degrees(BREAD_TILT_ANGLE_RAD)) + 5.0
MAX_SLOT_SUPPORTED_CENTER_Z_M = (
    BREAD_COLLISION_HALF_Z_M + SLOT_THICKNESS_AXIS_MARGIN_M
)
HOME_QPOS_TOLERANCE_RAD = 0.02
PRESERVED_POSITION_TOLERANCE_M = 0.002
PRESERVED_ORIENTATION_TOLERANCE_DEG = 2.0
PRESERVED_JOINT_TOLERANCE = 1e-3


def _rotation_matrix(
    rotation: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Return a validated rotation matrix from a matrix or MuJoCo wxyz quat."""

    values = np.asarray(rotation, dtype=float)
    if values.shape == (4,):
        norm = float(np.linalg.norm(values))
        if not np.isfinite(norm) or not np.isclose(norm, 1.0, atol=1e-6):
            raise ValueError("quaternion must contain finite values and be unit length")
        matrix = np.empty((3, 3), dtype=float)
        mujoco.mju_quat2Mat(matrix.ravel(), values)
        return matrix
    if values.shape != (3, 3):
        raise ValueError("rotation must be a 3x3 matrix or wxyz quaternion")
    if not np.all(np.isfinite(values)):
        raise ValueError("rotation must contain finite values")
    if not np.allclose(values.T @ values, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(values), 1.0, atol=1e-6
    ):
        raise ValueError("rotation matrix must be orthonormal and right handed")
    return values.copy()


def _unsigned_axis_error_deg(axis: np.ndarray, target_axis: np.ndarray) -> float:
    cosine = float(np.clip(abs(np.dot(axis, target_axis)), 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def insertion_orientation_metrics(
    rotation: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    target_rotation: (
        Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None
    ) = None,
    *,
    max_axis_error_deg: float = MAX_INSERTION_AXIS_ERROR_DEG,
) -> dict[str, Any]:
    """Measure the three sign-invariant bread-axis insertion errors.

    Bread local X is its long axis, local Y is its thickness/closing axis, and
    local Z is the insertion axis.  Axis signs are irrelevant for a rectangular
    slice, but swapping axes is never accepted.
    """

    if not np.isfinite(max_axis_error_deg) or max_axis_error_deg < 0.0:
        raise ValueError("max_axis_error_deg must be finite and non-negative")
    actual = _rotation_matrix(rotation)
    target = np.eye(3) if target_rotation is None else _rotation_matrix(target_rotation)
    errors = [
        _unsigned_axis_error_deg(actual[:, axis], target[:, axis]) for axis in range(3)
    ]
    valid = all(error <= max_axis_error_deg + 1e-9 for error in errors)
    long_axis_constrained = errors[0] <= MAX_PLACEMENT_LONG_AXIS_ERROR_DEG + 1e-9
    return {
        "long_axis_error_deg": errors[0],
        "thickness_axis_error_deg": errors[1],
        "insertion_axis_error_deg": errors[2],
        "maximum_axis_error_deg": max(errors),
        "axis_error_limit_deg": float(max_axis_error_deg),
        "orientation_constrained": bool(valid),
        "long_axis_constrained": bool(long_axis_constrained),
    }


def insertion_path_metrics(
    positions_m: Sequence[Sequence[float]] | np.ndarray,
    rotations: Sequence[Sequence[float] | Sequence[Sequence[float]] | np.ndarray],
    *,
    max_step_m: float = MAX_INSERTION_CARTESIAN_STEP_M,
    max_lateral_step_m: float = MAX_INSERTION_LATERAL_STEP_M,
    max_intermediate_axis_error_deg: float = MAX_INSERTION_AXIS_ERROR_DEG,
    long_axis_only: bool = False,
) -> dict[str, Any]:
    """Validate a sampled, downward, orientation-constrained insertion path."""

    positions = np.asarray(positions_m, dtype=float)
    if positions.ndim != 2 or positions.shape[1:] != (3,) or len(positions) < 2:
        raise ValueError("insertion path requires at least two finite 3D positions")
    if not np.all(np.isfinite(positions)):
        raise ValueError("insertion positions must be finite")
    if len(rotations) != len(positions):
        raise ValueError("insertion rotations must match position samples")
    if (
        not np.isfinite(max_step_m)
        or not np.isfinite(max_lateral_step_m)
        or max_step_m <= 0.0
        or max_lateral_step_m < 0.0
        or not np.isfinite(max_intermediate_axis_error_deg)
        or not MAX_INSERTION_AXIS_ERROR_DEG <= max_intermediate_axis_error_deg < 90.0
    ):
        raise ValueError("insertion step limits must be finite and valid")
    deltas = np.diff(positions, axis=0)
    step_lengths = np.linalg.norm(deltas, axis=1)
    lateral_steps = np.linalg.norm(deltas[:, :2], axis=1)
    maximum_upward_step = float(np.max(np.maximum(deltas[:, 2], 0.0)))
    orientation = [
        insertion_orientation_metrics(
            item,
            max_axis_error_deg=max_intermediate_axis_error_deg,
        )
        for item in rotations
    ]
    final_orientation = insertion_orientation_metrics(rotations[-1])
    downward = bool(
        maximum_upward_step <= MAX_INSERTION_UPWARD_REBOUND_M
        and positions[-1, 2] < positions[0, 2]
    )
    step_limited = bool(np.all(step_lengths <= max_step_m + 1e-9))
    vertical = bool(np.all(lateral_steps <= max_lateral_step_m + 1e-9))
    orientation_constrained = bool(
        (
            all(item["long_axis_constrained"] for item in orientation)
            and final_orientation["long_axis_constrained"]
        )
        if long_axis_only
        else (
            all(item["orientation_constrained"] for item in orientation)
            and final_orientation["orientation_constrained"]
        )
    )
    return {
        "success": bool(
            downward and step_limited and vertical and orientation_constrained
        ),
        "downward": downward,
        "step_limited": step_limited,
        "vertical": vertical,
        "orientation_constrained": orientation_constrained,
        "long_axis_only": bool(long_axis_only),
        "orientation_authority": (
            "runtime_projected_long_axis_gate"
            if long_axis_only
            else "complete_world_so3"
        ),
        "maximum_step_m": float(np.max(step_lengths)),
        "maximum_lateral_step_m": float(np.max(lateral_steps)),
        "maximum_upward_step_m": maximum_upward_step,
        "step_limit_m": float(max_step_m),
        "lateral_step_limit_m": float(max_lateral_step_m),
        "upward_rebound_limit_m": MAX_INSERTION_UPWARD_REBOUND_M,
        "orientation_samples": orientation,
        "final_orientation": final_orientation,
        "intermediate_axis_error_limit_deg": float(max_intermediate_axis_error_deg),
    }


def switch_endpoint(rocker_qpos_rad: float) -> SwitchColor | None:
    """Classify only the two accepted rocker endpoint regions."""

    value = float(rocker_qpos_rad)
    if not np.isfinite(value):
        raise ValueError("rocker qpos must be finite")
    if value <= BLACK_ENDPOINT_MAX_RAD:
        return "black"
    if value >= WHITE_ENDPOINT_MIN_RAD:
        return "white"
    return None


def switch_transition_succeeded(
    initial_rocker_qpos_rad: float,
    final_rocker_qpos_rad: float,
    color: SwitchColor,
) -> bool:
    """Require a real crossing from the opposite endpoint to ``color``."""

    if color not in SWITCH_JOINT_BY_COLOR:
        raise ValueError(f"unknown switch color {color!r}")
    opposite: SwitchColor = "white" if color == "black" else "black"
    return bool(
        switch_endpoint(initial_rocker_qpos_rad) == opposite
        and switch_endpoint(final_rocker_qpos_rad) == color
    )


def slider_endpoint(slider_qpos_m: float) -> SliderDirection | None:
    """Classify only the accepted slider endpoint regions."""

    value = float(slider_qpos_m)
    if not np.isfinite(value):
        raise ValueError("slider qpos must be finite")
    if value <= SLIDER_DOWN_MAX_M:
        return "down"
    if value >= SLIDER_UP_MIN_M:
        return "up"
    return None


def slider_transition_succeeded(
    initial_slider_qpos_m: float,
    final_slider_qpos_m: float,
    direction: SliderDirection,
) -> bool:
    """Require a real move from the opposite slider endpoint."""

    if direction not in {"down", "up"}:
        raise ValueError(f"unknown slider direction {direction!r}")
    opposite: SliderDirection = "up" if direction == "down" else "down"
    return bool(
        slider_endpoint(initial_slider_qpos_m) == opposite
        and slider_endpoint(final_slider_qpos_m) == direction
    )


@dataclass
class SwitchEventTracker:
    """Count debounced endpoint-to-endpoint transitions with hysteresis.

    The first stable endpoint establishes a baseline and is not an event.  A
    later endpoint is emitted only after the rocker has left the baseline's
    hysteresis band and remained at the opposite endpoint for ``debounce_frames``.
    """

    debounce_frames: int = SWITCH_DEBOUNCE_FRAMES
    initial_color: SwitchColor | None = None
    stable_color: SwitchColor | None = field(default=None, init=False)
    events: list[SwitchColor] = field(default_factory=list, init=False)
    _pending_color: SwitchColor | None = field(default=None, init=False, repr=False)
    _pending_frames: int = field(default=0, init=False, repr=False)
    _departed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.debounce_frames < 1:
            raise ValueError("debounce_frames must be positive")
        if self.initial_color not in {None, "black", "white"}:
            raise ValueError(f"unknown initial switch color {self.initial_color!r}")
        self.stable_color = self.initial_color

    @property
    def event_count(self) -> int:
        return len(self.events)

    def _left_stable_band(self, qpos: float) -> bool:
        if self.stable_color == "black":
            return qpos >= BLACK_EXIT_MIN_RAD
        if self.stable_color == "white":
            return qpos <= WHITE_EXIT_MAX_RAD
        return False

    def observe(self, rocker_qpos_rad: float) -> SwitchColor | None:
        value = float(rocker_qpos_rad)
        candidate = switch_endpoint(value)
        if self.stable_color is not None and self._left_stable_band(value):
            self._departed = True

        if candidate is None or candidate == self.stable_color:
            self._pending_color = None
            self._pending_frames = 0
            return None
        if self.stable_color is not None and not self._departed:
            return None
        if candidate != self._pending_color:
            self._pending_color = candidate
            self._pending_frames = 1
        else:
            self._pending_frames += 1
        if self._pending_frames < self.debounce_frames:
            return None

        previous = self.stable_color
        self.stable_color = candidate
        self._pending_color = None
        self._pending_frames = 0
        self._departed = False
        if previous is None:
            return None
        self.events.append(candidate)
        return candidate


def switch_events_from_trace(
    rocker_qpos_trace_rad: Sequence[float],
    *,
    debounce_frames: int = SWITCH_DEBOUNCE_FRAMES,
) -> tuple[SwitchColor, ...]:
    tracker = SwitchEventTracker(debounce_frames=debounce_frames)
    for value in rocker_qpos_trace_rad:
        tracker.observe(float(value))
    return tuple(tracker.events)


def step_sequence_matches(
    expected: Sequence[PrimitiveStep], completed: Sequence[PrimitiveStep]
) -> bool:
    """Return true only for an exact, complete primitive sequence."""

    return tuple(completed) == tuple(expected)


def _named_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    item_id = int(mujoco.mj_name2id(model, kind, name))
    if item_id < 0:
        raise KeyError(f"MuJoCo object {name!r} is missing")
    return item_id


def _joint_qpos(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    joint = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return float(data.qpos[model.jnt_qposadr[joint]])


def _bread_body_id(model: mujoco.MjModel, bread: str) -> int:
    try:
        joint_name = BREAD_FREE_JOINT_BY_ID[bread]
    except KeyError as error:
        raise ValueError(f"unknown bread id {bread!r}") from error
    joint = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return int(model.jnt_bodyid[joint])


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    base = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    result: set[int] = set()
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == base:
                result.add(body)
                break
            cursor = int(model.body_parentid[cursor])
    return result


def _bread_contact_flags(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bread_body: int,
    support_geoms: set[int],
) -> tuple[bool, bool]:
    robot_bodies = _robot_body_ids(model)
    supported = False
    robot_contact = False
    for index in range(data.ncon):
        contact = data.contact[index]
        geoms = (int(contact.geom1), int(contact.geom2))
        bodies = tuple(int(model.geom_bodyid[geom]) for geom in geoms)
        if bread_body not in bodies:
            continue
        other = 1 if bodies[0] == bread_body else 0
        supported |= geoms[other] in support_geoms
        robot_contact |= bodies[other] in robot_bodies
    return supported, robot_contact


def _bread_robot_contact_details(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bread_body: int,
) -> list[dict[str, Any]]:
    robot_bodies = _robot_body_ids(model)
    result: list[dict[str, Any]] = []
    for index in range(data.ncon):
        contact = data.contact[index]
        geoms = (int(contact.geom1), int(contact.geom2))
        bodies = tuple(int(model.geom_bodyid[geom]) for geom in geoms)
        if bread_body not in bodies:
            continue
        bread_side = 0 if bodies[0] == bread_body else 1
        robot_side = 1 - bread_side
        if bodies[robot_side] not in robot_bodies:
            continue
        result.append(
            {
                "bread_geom": mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, geoms[bread_side]
                ),
                "robot_geom": mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, geoms[robot_side]
                ),
                "distance_m": float(contact.dist),
                "depth_m": max(0.0, -float(contact.dist)),
                "position_m": np.asarray(contact.pos, dtype=float).tolist(),
            }
        )
    return result


def container_bounds(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    position: str,
) -> dict[str, Any]:
    try:
        body_name = CONTAINER_BODY_BY_POSITION[position]
    except KeyError as error:
        raise ValueError(f"unknown container position {position!r}") from error
    body = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    body_rotation = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
    yaw = float(np.arctan2(body_rotation[1, 0], body_rotation[0, 0]))
    side = body_name.removeprefix("toaster_bread_box_")
    try:
        half_x = float(BREAD_BOX_PARTS[side][2]) - 0.004
    except KeyError as error:
        raise ValueError(f"unknown container body {body_name!r}") from error
    local_heights = (
        body_rotation
        @ np.array(
            [
                [0.0, 0.0, BREAD_BOX_FLOOR_TOP_LOCAL_Z_M],
                [0.0, 0.0, BREAD_BOX_RIM_LOCAL_Z_M],
            ]
        ).T
    )
    bottom_z, rim_z = np.asarray(data.xpos[body, 2]) + local_heights[2]
    return {
        "center_xy_m": np.asarray(data.xpos[body, :2], dtype=float).tolist(),
        "half_opening_xy_m": [half_x, BREAD_BOX_OPENING_HALF_Y_M],
        "yaw_rad": yaw,
        "bottom_z": float(bottom_z),
        "rim_z": float(rim_z),
    }


def bread_container_release_metrics(
    env: ToasterEnv,
    bread: str,
    target: str,
    *,
    center_margin_m: float = 0.002,
    minimum_depth_m: float = 0.008,
    maximum_depth_m: float = 0.012,
) -> dict[str, Any]:
    """Measure whether a held slice is ready for a low container release."""

    if target not in {"front_container", "rear_container"}:
        raise ValueError(f"not a container target: {target!r}")
    position = target.removesuffix("_container")
    container_name = CONTAINER_BODY_BY_POSITION[position]
    bounds_by_name = {
        body_name: container_bounds(env.model, env.data, container_position)
        for container_position, body_name in CONTAINER_BODY_BY_POSITION.items()
    }
    bounds = bounds_by_name[container_name]
    bread_name = f"toaster_bread_{bread}"
    raw = containment_metrics(
        env.model,
        env.data,
        bounds_by_name,
        [f"toaster_bread_{bread_id}" for bread_id in BREAD_FREE_JOINT_BY_ID],
        min_solid_xy_fraction=MIN_CONTAINER_SOLID_XY_FRACTION,
    )[bread_name][container_name]
    body = _bread_body_id(env.model, bread)
    center_xy = np.asarray(env.data.xipos[body, :2], dtype=float)
    bounds_center = np.asarray(bounds["center_xy_m"], dtype=float)
    yaw = float(bounds["yaw_rad"])
    c, s = np.cos(yaw), np.sin(yaw)
    world_to_local = np.array([[c, s], [-s, c]])
    center_local_xy = (center_xy - bounds_center) @ world_to_local.T
    half_opening = np.asarray(bounds["half_opening_xy_m"], dtype=float)
    available_margin = half_opening - np.abs(center_local_xy)
    centered_with_margin = bool(
        np.all(available_margin >= center_margin_m - 1e-12)
    )
    low, _ = body_aabb(env.model, env.data, bread_name)
    insertion_depth_m = float(bounds["rim_z"] - low[2])
    depth_in_range = bool(
        minimum_depth_m - 1e-12
        <= insertion_depth_m
        <= maximum_depth_m + 1e-12
    )
    projected_contained = bool(
        centered_with_margin
        and raw["solid_xy_fraction"] >= MIN_CONTAINER_SOLID_XY_FRACTION
    )
    return {
        "success": bool(projected_contained and depth_in_range),
        "projected_contained": projected_contained,
        "centered_with_margin": centered_with_margin,
        "center_local_xy_m": center_local_xy.tolist(),
        "available_center_margin_xy_m": available_margin.tolist(),
        "required_center_margin_m": center_margin_m,
        "solid_xy_fraction": raw["solid_xy_fraction"],
        "minimum_solid_xy_fraction": MIN_CONTAINER_SOLID_XY_FRACTION,
        "insertion_depth_below_rim_m": insertion_depth_m,
        "minimum_depth_m": minimum_depth_m,
        "maximum_depth_m": maximum_depth_m,
        "depth_in_range": depth_in_range,
        "supported_by_target": raw["supported_by_container"],
        "stable": raw["stable"],
        "speed_m_s": raw["speed_m_s"],
        "angular_speed_rad_s": raw["angular_speed_rad_s"],
        "bounds": bounds,
    }


def _slot_footprint_inside(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bread_body_name: str,
    reference_site: int,
) -> tuple[bool, list[list[float]]]:
    support_rotation = np.asarray(data.site_xmat[reference_site], dtype=float).reshape(
        3, 3
    )
    support_center = np.asarray(data.site_xpos[reference_site], dtype=float)
    support_half = np.asarray(model.site_size[reference_site], dtype=float)[
        :2
    ] + np.array([SLOT_LONG_AXIS_MARGIN_M, SLOT_THICKNESS_AXIS_MARGIN_M])
    points: list[np.ndarray] = []
    signs = np.array(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    )
    for geom in collision_geoms(model, bread_body_name):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("toaster bread collision geoms must be boxes")
        half = np.asarray(model.geom_size[geom], dtype=float)
        rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)
        world = signs * half @ rotation.T + np.asarray(
            data.geom_xpos[geom], dtype=float
        )
        local = (world - support_center) @ support_rotation
        points.extend(local)
    footprint = np.asarray(points, dtype=float)
    inside = bool(np.all(np.abs(footprint[:, :2]) <= support_half + 1e-12))
    return inside, footprint[:, :2].tolist()


def bread_stability_metrics(env: ToasterEnv, bread: str) -> dict[str, Any]:
    """Measure one bread slice's live linear and angular stability."""

    mujoco.mj_forward(env.model, env.data)
    body = _bread_body_id(env.model, bread)
    speed = float(np.linalg.norm(env.data.cvel[body, 3:]))
    angular_speed = float(np.linalg.norm(env.data.cvel[body, :3]))
    return {
        "stable": bool(
            speed <= LINEAR_SPEED_LIMIT_M_S
            and angular_speed <= ANGULAR_SPEED_LIMIT_RAD_S
        ),
        "speed_m_s": speed,
        "angular_speed_rad_s": angular_speed,
    }


def bread_target_metrics(
    env: ToasterEnv,
    bread: str,
    target: str,
) -> dict[str, Any]:
    """Measure one bread slice against one independent slot or container."""

    mujoco.mj_forward(env.model, env.data)
    body = _bread_body_id(env.model, bread)
    body_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, body)
    assert body_name is not None
    rotation = np.asarray(env.data.xmat[body], dtype=float).reshape(3, 3)
    orientation = insertion_orientation_metrics(rotation)
    stability = bread_stability_metrics(env, bread)
    speed = stability["speed_m_s"]
    angular_speed = stability["angular_speed_rad_s"]
    stable = stability["stable"]

    if target.startswith("toaster_") and target.endswith("_slot"):
        side = target.removeprefix("toaster_").removesuffix("_slot")
        try:
            reference_name = TOASTER_SLOT_REFERENCE_SITE_BY_SIDE[side]
        except KeyError as error:
            raise ValueError(f"unknown toaster slot {target!r}") from error
        reference_site = _named_id(env.model, mujoco.mjtObj.mjOBJ_SITE, reference_name)
        support_geoms = {
            _named_id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in toaster_slot_collision_geom_names(side)
        }
        support_contact, robot_contact = _bread_contact_flags(
            env.model, env.data, body, support_geoms
        )
        footprint_inside, footprint = _slot_footprint_inside(
            env.model, env.data, body_name, reference_site
        )
        center_delta = (
            np.asarray(env.data.xpos[body], dtype=float)
            - np.asarray(env.data.site_xpos[reference_site], dtype=float)
        ) @ np.asarray(env.data.site_xmat[reference_site], dtype=float).reshape(3, 3)
        half = np.asarray(env.model.site_size[reference_site], dtype=float)[
            :2
        ] + np.array([SLOT_LONG_AXIS_MARGIN_M, SLOT_THICKNESS_AXIS_MARGIN_M])
        center_inside = bool(np.all(np.abs(center_delta[:2]) <= half + 1e-12))
        center_low_enough = bool(
            abs(float(center_delta[2])) <= MAX_SLOT_SUPPORTED_CENTER_Z_M + 1e-12
        )
        supported_tilt_constrained = bool(
            orientation["long_axis_constrained"]
            and orientation["thickness_axis_error_deg"]
            <= MAX_SLOT_SUPPORTED_TILT_DEG + 1e-9
            and orientation["insertion_axis_error_deg"]
            <= MAX_SLOT_SUPPORTED_TILT_DEG + 1e-9
        )
        slot_supported_low_release = bool(
            center_inside and center_low_enough and supported_tilt_constrained
        )
        released = not robot_contact
        success = bool(
            center_inside
            and (footprint_inside or slot_supported_low_release)
            and support_contact
            and released
            and stable
        )
        return {
            "success": success,
            "bread": bread,
            "target": target,
            "target_kind": "toaster_slot",
            "target_reference_site": reference_name,
            "center_xy_inside": center_inside,
            "center_target_frame_m": center_delta.tolist(),
            "center_half_bounds_xy_m": half.tolist(),
            "center_z_low_enough": center_low_enough,
            "center_z_limit_m": MAX_SLOT_SUPPORTED_CENTER_Z_M,
            "footprint_xy_inside": footprint_inside,
            "footprint_target_frame_xy_m": footprint,
            "slot_supported_low_release": slot_supported_low_release,
            "slot_supported_tilt_constrained": supported_tilt_constrained,
            "slot_supported_tilt_limit_deg": MAX_SLOT_SUPPORTED_TILT_DEG,
            "supported_by_target": support_contact,
            "robot_contact": robot_contact,
            "robot_contact_details": _bread_robot_contact_details(
                env.model, env.data, body
            ),
            "released": released,
            "stable": stable,
            "speed_m_s": speed,
            "angular_speed_rad_s": angular_speed,
            "orientation": orientation,
            "placement_orientation_authority": (
                "slot_footprint_containment_and_runtime_world_pose_gate"
                if footprint_inside
                else "slot_supported_tilt_and_runtime_projected_long_axis_gate"
            ),
        }

    if target in {"front_container", "rear_container"}:
        position = target.removesuffix("_container")
        container_name = CONTAINER_BODY_BY_POSITION[position]
        bounds_by_name = {
            body_name: container_bounds(env.model, env.data, container_position)
            for container_position, body_name in CONTAINER_BODY_BY_POSITION.items()
        }
        bounds = bounds_by_name[container_name]
        raw = containment_metrics(
            env.model,
            env.data,
            bounds_by_name,
            [f"toaster_bread_{bread_id}" for bread_id in BREAD_FREE_JOINT_BY_ID],
            min_solid_xy_fraction=MIN_CONTAINER_SOLID_XY_FRACTION,
        )[body_name][container_name]
        robot_contact_details = _bread_robot_contact_details(env.model, env.data, body)
        success = bool(raw["contained"])
        return {
            "success": success,
            "bread": bread,
            "target": target,
            "target_kind": "container",
            "target_body": container_name,
            "center_xy_inside": raw["center_xy_inside"],
            "solid_xy_fraction": raw["solid_xy_fraction"],
            "solid_below_rim_fraction": raw["solid_below_rim_fraction"],
            "minimum_solid_xy_fraction": raw["minimum_solid_xy_fraction"],
            "supported_by_target": raw["supported_by_container"],
            "support_geom_contact": raw["support_geom_contact"],
            "external_contact": raw["external_contact"],
            "robot_contact": bool(robot_contact_details),
            "robot_contact_details": robot_contact_details,
            "bread_position_m": np.asarray(env.data.xpos[body], dtype=float).tolist(),
            "bread_rotation": np.asarray(env.data.xmat[body], dtype=float)
            .reshape(3, 3)
            .tolist(),
            "released": raw["released"],
            "stable": raw["stable"],
            "speed_m_s": raw["speed_m_s"],
            "angular_speed_rad_s": raw["angular_speed_rad_s"],
            "orientation": orientation,
            "placement_orientation_authority": (
                "container_solid_containment_and_runtime_world_pose_gate"
            ),
            "bounds": bounds,
        }
    raise ValueError(f"unknown bread target {target!r}")


@dataclass(frozen=True)
class TaskState:
    bread_positions_m: Mapping[str, tuple[float, float, float]]
    bread_quaternions_wxyz: Mapping[str, tuple[float, float, float, float]]
    bread_locations: Mapping[str, str | None]
    bread_location_diagnostics: Mapping[str, Mapping[str, Any]]
    rocker_qpos_rad: float
    switch_qpos_m: Mapping[str, float]
    slider_qpos_m: float


def capture_task_state(env: ToasterEnv) -> TaskState:
    """Capture the state needed for transition and preservation checks."""

    mujoco.mj_forward(env.model, env.data)
    positions: dict[str, tuple[float, float, float]] = {}
    quaternions: dict[str, tuple[float, float, float, float]] = {}
    locations: dict[str, str | None] = {}
    location_diagnostics: dict[str, Mapping[str, Any]] = {}
    for bread, joint_name in BREAD_FREE_JOINT_BY_ID.items():
        joint = _named_id(env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        address = int(env.model.jnt_qposadr[joint])
        positions[bread] = tuple(
            float(value) for value in env.data.qpos[address : address + 3]
        )
        quaternions[bread] = tuple(
            float(value) for value in env.data.qpos[address + 3 : address + 7]
        )
        locations[bread], location_diagnostics[bread] = _bread_semantic_location(
            env, bread
        )
    return TaskState(
        bread_positions_m=positions,
        bread_quaternions_wxyz=quaternions,
        bread_locations=locations,
        bread_location_diagnostics=location_diagnostics,
        rocker_qpos_rad=_joint_qpos(env.model, env.data, ROCKER_JOINT_NAME),
        switch_qpos_m={
            color: _joint_qpos(env.model, env.data, joint_name)
            for color, joint_name in SWITCH_JOINT_BY_COLOR.items()
        },
        slider_qpos_m=_joint_qpos(env.model, env.data, SLIDER_JOINT_NAME),
    )


def _quaternion_distance_deg(first: Sequence[float], second: Sequence[float]) -> float:
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    cosine = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(cosine)))


def _bread_semantic_location(
    env: ToasterEnv, bread: str
) -> tuple[str | None, dict[str, Any]]:
    diagnostics: dict[str, Any] = {}
    for target in ("toaster_left_slot", "toaster_right_slot"):
        metrics = bread_target_metrics(env, bread, target)
        center = np.asarray(metrics["center_target_frame_m"], dtype=float)
        center_half = np.asarray(metrics["center_half_bounds_xy_m"], dtype=float)
        within_preservation_envelope = bool(
            abs(float(center[0])) <= float(center_half[0])
            and abs(float(center[1]))
            <= float(center_half[1]) + BREAD_COLLISION_HALF_Y_M
            and metrics["released"]
            and metrics["stable"]
            and abs(float(center[2]))
            <= BREAD_COLLISION_HALF_Z_M + SLOT_THICKNESS_AXIS_MARGIN_M
        )
        diagnostics[target] = {
            "within_preservation_envelope": within_preservation_envelope,
            "center_target_frame_m": center.tolist(),
            "center_half_bounds_xy_m": center_half.tolist(),
            "thickness_overlap_margin_m": BREAD_COLLISION_HALF_Y_M,
            "center_z_limit_m": (
                BREAD_COLLISION_HALF_Z_M + SLOT_THICKNESS_AXIS_MARGIN_M
            ),
            "released": metrics["released"],
            "stable": metrics["stable"],
        }
        if within_preservation_envelope:
            return target, diagnostics
    for target in ("front_container", "rear_container"):
        success = bool(bread_target_metrics(env, bread, target)["success"])
        diagnostics[target] = {"within_preservation_envelope": success}
        if success:
            return target, diagnostics
    return None, diagnostics


def preservation_metrics(
    initial: TaskState,
    final: TaskState,
    spec: TaskSpec,
) -> dict[str, Any]:
    """Check bread/mechanisms which the task did not target."""

    moved_bread = {step.bread for step in spec.steps if isinstance(step, BreadTransfer)}
    changes_slider = any(isinstance(step, MoveSlider) for step in spec.steps)
    bread: dict[str, dict[str, Any]] = {}
    for bread_id in BREAD_FREE_JOINT_BY_ID:
        if bread_id in moved_bread:
            continue
        position_error = float(
            np.linalg.norm(
                np.asarray(final.bread_positions_m[bread_id])
                - np.asarray(initial.bread_positions_m[bread_id])
            )
        )
        orientation_error = _quaternion_distance_deg(
            final.bread_quaternions_wxyz[bread_id],
            initial.bread_quaternions_wxyz[bread_id],
        )
        initial_location = initial.bread_locations[bread_id]
        final_location = final.bread_locations[bread_id]
        slider_slot_effect = bool(
            changes_slider
            and initial_location is not None
            and initial_location.startswith("toaster_")
            and final_location == initial_location
        )
        adjacent_slot_extraction_effect = bool(
            initial_location is not None
            and initial_location.startswith("toaster_")
            and final_location == initial_location
            and any(
                isinstance(step, BreadTransfer)
                and step.source.startswith("toaster_")
                and step.source != initial_location
                for step in spec.steps
            )
        )
        same_slot_effect = slider_slot_effect or adjacent_slot_extraction_effect
        bread[bread_id] = {
            "preserved": bool(
                same_slot_effect
                or (
                    position_error <= PRESERVED_POSITION_TOLERANCE_M
                    and orientation_error <= PRESERVED_ORIENTATION_TOLERANCE_DEG
                )
            ),
            "position_error_m": position_error,
            "orientation_error_deg": orientation_error,
            "initial_location": initial_location,
            "final_location": final_location,
            "initial_location_diagnostics": initial.bread_location_diagnostics[
                bread_id
            ],
            "final_location_diagnostics": final.bread_location_diagnostics[bread_id],
            "authority": (
                "same_slot_after_slider_motion"
                if slider_slot_effect
                else (
                    "same_slot_after_adjacent_extraction"
                    if adjacent_slot_extraction_effect
                    else "strict_pose"
                )
            ),
        }

    changes_switch = any(isinstance(step, PressSwitch) for step in spec.steps)
    switch_error = max(
        abs(final.rocker_qpos_rad - initial.rocker_qpos_rad),
        *(
            abs(final.switch_qpos_m[color] - initial.switch_qpos_m[color])
            for color in SWITCH_JOINT_BY_COLOR
        ),
    )
    slider_error = abs(final.slider_qpos_m - initial.slider_qpos_m)
    switch_preserved = changes_switch or switch_error <= PRESERVED_JOINT_TOLERANCE
    slider_preserved = changes_slider or slider_error <= PRESERVED_JOINT_TOLERANCE
    success = bool(
        all(item["preserved"] for item in bread.values())
        and switch_preserved
        and slider_preserved
    )
    return {
        "success": success,
        "bread": bread,
        "switch_preserved": switch_preserved,
        "switch_max_error": switch_error,
        "slider_preserved": slider_preserved,
        "slider_error_m": slider_error,
    }


def robot_home_metrics(
    env: ToasterEnv,
    expected_qpos_rad: Sequence[float] | None = None,
) -> dict[str, Any]:
    actual = []
    for joint_name in ROBOT_JOINT_NAMES:
        actual.append(_joint_qpos(env.model, env.data, joint_name))
    expected = np.asarray(
        ROBOT_INITIAL_QPOS_RAD if expected_qpos_rad is None else expected_qpos_rad,
        dtype=float,
    )
    if expected.shape != (6,):
        raise ValueError("expected_qpos_rad must have shape (6,)")
    errors = np.abs(np.asarray(actual) - expected)
    maximum = float(np.max(errors))
    return {
        "success": maximum <= HOME_QPOS_TOLERANCE_RAD,
        "maximum_qpos_error_rad": maximum,
        "qpos_error_rad": errors.tolist(),
        "tolerance_rad": HOME_QPOS_TOLERANCE_RAD,
        "actual_qpos_rad": actual,
        "expected_qpos_rad": expected.tolist(),
    }


def evaluate_step(
    env: ToasterEnv,
    step: PrimitiveStep,
    *,
    initial_state: TaskState,
) -> dict[str, Any]:
    """Evaluate one primitive from its recorded initial state to ``env``."""

    if isinstance(step, BreadTransfer):
        return bread_target_metrics(env, step.bread, step.target)
    if isinstance(step, PressSwitch):
        final = _joint_qpos(env.model, env.data, ROCKER_JOINT_NAME)
        success = switch_transition_succeeded(
            initial_state.rocker_qpos_rad, final, step.color
        )
        return {
            "success": success,
            "kind": step.kind,
            "color": step.color,
            "initial_rocker_qpos_rad": initial_state.rocker_qpos_rad,
            "final_rocker_qpos_rad": final,
            "initial_endpoint": switch_endpoint(initial_state.rocker_qpos_rad),
            "final_endpoint": switch_endpoint(final),
        }
    if isinstance(step, MoveSlider):
        final = _joint_qpos(env.model, env.data, SLIDER_JOINT_NAME)
        success = slider_transition_succeeded(
            initial_state.slider_qpos_m, final, step.direction
        )
        return {
            "success": success,
            "kind": step.kind,
            "direction": step.direction,
            "initial_slider_qpos_m": initial_state.slider_qpos_m,
            "final_slider_qpos_m": final,
            "initial_endpoint": slider_endpoint(initial_state.slider_qpos_m),
            "final_endpoint": slider_endpoint(final),
        }
    raise TypeError(f"unsupported toaster primitive {type(step).__name__}")


def evaluate_task(
    env: ToasterEnv,
    spec: TaskSpec,
    *,
    initial_state: TaskState,
    completed_steps: Sequence[PrimitiveStep],
    unexpected_contacts: Sequence[Any] = (),
    object_reset_count: int = 0,
    step_results: Sequence[Mapping[str, Any]] | None = None,
    robot_home_qpos_rad: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Evaluate final task state plus execution-level invariants."""

    if object_reset_count < 0:
        raise ValueError("object_reset_count must be non-negative")
    if step_results is None:
        evaluated_steps = [
            evaluate_step(env, step, initial_state=initial_state) for step in spec.steps
        ]
    else:
        evaluated_steps = [dict(result) for result in step_results]
        if len(evaluated_steps) != len(spec.steps):
            raise ValueError("step_results must match the complete task sequence")
    final_state = capture_task_state(env)
    preservation = preservation_metrics(initial_state, final_state, spec)
    home = robot_home_metrics(env, robot_home_qpos_rad)
    sequence_valid = step_sequence_matches(spec.steps, completed_steps)
    success = bool(
        all(result["success"] for result in evaluated_steps)
        and sequence_valid
        and preservation["success"]
        and home["success"]
        and not unexpected_contacts
        and object_reset_count == 0
    )
    if not all(result["success"] for result in evaluated_steps):
        failure_reason = "step_success_false"
    elif not sequence_valid:
        failure_reason = "wrong_step_sequence"
    elif not preservation["success"]:
        failure_reason = "non_target_state_changed"
    elif unexpected_contacts:
        failure_reason = "unexpected_robot_contact"
    elif object_reset_count:
        failure_reason = "object_reset_during_episode"
    elif not home["success"]:
        failure_reason = "robot_not_home"
    else:
        failure_reason = None
    return {
        "success": success,
        "task_id": spec.task_id,
        "failure_reason": failure_reason,
        "step_results": evaluated_steps,
        "sequence_valid": sequence_valid,
        "preservation": preservation,
        "robot_home": home,
        "unexpected_contacts": list(unexpected_contacts),
        "object_reset_count": object_reset_count,
    }


__all__ = [
    "ANGULAR_SPEED_LIMIT_RAD_S",
    "BLACK_ENDPOINT_MAX_RAD",
    "BLACK_EXIT_MIN_RAD",
    "HOME_QPOS_TOLERANCE_RAD",
    "LINEAR_SPEED_LIMIT_M_S",
    "MAX_INSERTION_AXIS_ERROR_DEG",
    "MAX_INSERTION_CARTESIAN_STEP_M",
    "MAX_INSERTION_LATERAL_STEP_M",
    "MAX_INSERTION_UPWARD_REBOUND_M",
    "MAX_PLACEMENT_LONG_AXIS_ERROR_DEG",
    "MIN_CONTAINER_SOLID_XY_FRACTION",
    "PRESERVED_JOINT_TOLERANCE",
    "PRESERVED_ORIENTATION_TOLERANCE_DEG",
    "PRESERVED_POSITION_TOLERANCE_M",
    "SLIDER_DOWN_MAX_M",
    "SLIDER_UP_MIN_M",
    "SWITCH_DEBOUNCE_FRAMES",
    "SliderDirection",
    "SwitchColor",
    "SwitchEventTracker",
    "TaskState",
    "WHITE_ENDPOINT_MIN_RAD",
    "WHITE_EXIT_MAX_RAD",
    "bread_container_release_metrics",
    "bread_stability_metrics",
    "bread_target_metrics",
    "capture_task_state",
    "container_bounds",
    "evaluate_step",
    "evaluate_task",
    "insertion_orientation_metrics",
    "insertion_path_metrics",
    "preservation_metrics",
    "robot_home_metrics",
    "slider_endpoint",
    "slider_transition_succeeded",
    "step_sequence_matches",
    "switch_endpoint",
    "switch_events_from_trace",
    "switch_transition_succeeded",
]
