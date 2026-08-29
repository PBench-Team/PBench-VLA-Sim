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
    SLIDER_RANGE_M,
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, ROBOT_JOINT_NAMES
from tasks.toaster_v2.catalog import (
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    PrimitiveStep,
    TaskSpec,
)
from tasks.toaster_v2.instance import (
    BREAD_FREE_JOINT_BY_ID,
    CONTAINER_BODY_BY_POSITION,
    ROCKER_JOINT_NAME,
    SLIDER_JOINT_NAME,
    SWITCH_JOINT_BY_COLOR,
    TOASTER_SLOT_REFERENCE_SITE_BY_SIDE,
)

if TYPE_CHECKING:
    from tasks.toaster_v2.environment import ToasterEnv

SwitchColor = Literal["black", "white"]
SliderDirection = Literal["down", "up"]

LINEAR_SPEED_LIMIT_M_S = 0.05
ANGULAR_SPEED_LIMIT_RAD_S = 0.5

# A slice is placed when the seat's own floor is holding it up.  Everything the
# older geometric gates tried to express - is it deep enough, is it upright
# enough, is its footprint inside the mouth - follows from that one fact, and a
# slice caught on a rim, wedged against a wall or leaning on the toaster body
# fails it without needing a separate rule.  Measured over the 26 covered
# placements the two populations are 0% and 45-144% of the slice's own weight,
# with nothing in between, and the floor contacts sit 1-2 mm above the seat
# floor against 26-54 mm for every rim and wall contact.
FLOOR_CONTACT_HEIGHT_M = 0.010
MIN_FLOOR_SUPPORT_FRACTION = 0.2

BLACK_ENDPOINT_MAX_RAD = 0.01
WHITE_ENDPOINT_MIN_RAD = 0.15
BLACK_EXIT_MIN_RAD = 0.03
WHITE_EXIT_MAX_RAD = 0.13
SWITCH_DEBOUNCE_FRAMES = 3

# Within a millimetre of either hard stop, whatever the stroke happens to be.
SLIDER_ENDPOINT_TOLERANCE_M = 0.001
SLIDER_DOWN_MAX_M = SLIDER_RANGE_M[0] + SLIDER_ENDPOINT_TOLERANCE_M
SLIDER_UP_MIN_M = SLIDER_RANGE_M[1] - SLIDER_ENDPOINT_TOLERANCE_M

HOME_QPOS_TOLERANCE_RAD = 0.02
# Only reachable for a slice that starts outside every seat, which none of the
# initial profiles does; a seated slice is preserved by keeping its seat.
PRESERVED_POSITION_TOLERANCE_M = 0.002
PRESERVED_ORIENTATION_TOLERANCE_DEG = 2.0
PRESERVED_JOINT_TOLERANCE = 1e-3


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


def _geom_ids(model: mujoco.MjModel, names: Sequence[str]) -> set[int]:
    ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names}
    ids.discard(-1)
    return ids


def seat_geometry(env: ToasterEnv) -> dict[str, dict[str, Any]]:
    """Mouth centre, floor height and collision geoms of every seat.

    The two toaster slots share one collision asset, so a contact is credited to
    whichever mouth centre it lies nearest to; the slots are 84 mm apart and the
    containers are separate bodies, so nothing here needs a tuned bound.
    """

    mujoco.mj_forward(env.model, env.data)
    seats: dict[str, dict[str, Any]] = {}
    for side, site_name in TOASTER_SLOT_REFERENCE_SITE_BY_SIDE.items():
        site = _named_id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        seats[f"toaster_{side}_slot"] = {
            "kind": "toaster_slot",
            "mouth_center_xy_m": np.asarray(env.data.site_xpos[site][:2], dtype=float),
            "floor_z": float(env.data.site_xpos[site][2]),
            "geoms": _geom_ids(env.model, toaster_slot_collision_geom_names(side)),
        }
    for position, body_name in CONTAINER_BODY_BY_POSITION.items():
        bounds = container_bounds(env.model, env.data, position)
        side = body_name.removeprefix("toaster_bread_box_")
        seats[f"{position}_container"] = {
            "kind": "container",
            "mouth_center_xy_m": np.asarray(bounds["center_xy_m"], dtype=float),
            "floor_z": float(bounds["bottom_z"]),
            "geoms": _geom_ids(env.model, bread_box_collision_geom_names(side)),
            "bounds": bounds,
        }
    return seats


def floor_support_metrics(
    env: ToasterEnv,
    bread: str,
    target: str,
    seats: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """How much of the slice's own weight the seat's floor is carrying."""

    seats = seat_geometry(env) if seats is None else seats
    try:
        seat = seats[target]
    except KeyError as error:
        raise ValueError(f"unknown bread target {target!r}") from error
    same_kind = {
        name: other for name, other in seats.items() if other["kind"] == seat["kind"]
    }
    body = _bread_body_id(env.model, bread)
    weight = float(env.model.body_mass[body]) * abs(float(env.model.opt.gravity[2]))
    lifted = 0.0
    contacts: list[dict[str, Any]] = []
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        bodies = (
            int(env.model.geom_bodyid[contact.geom1]),
            int(env.model.geom_bodyid[contact.geom2]),
        )
        if body not in bodies:
            continue
        seat_geom = int(contact.geom2 if bodies[0] == body else contact.geom1)
        if seat_geom not in seat["geoms"]:
            continue
        height = float(contact.pos[2]) - float(seat["floor_z"])
        if abs(height) > FLOOR_CONTACT_HEIGHT_M:
            continue
        position_xy = np.asarray(contact.pos, dtype=float)[:2]
        nearest = min(
            same_kind,
            key=lambda name: float(
                np.linalg.norm(position_xy - same_kind[name]["mouth_center_xy_m"])
            ),
        )
        if nearest != target:
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(env.model, env.data, index, wrench)
        # mj_contactForce reports the force on geom2's body, in the contact frame.
        world = np.asarray(contact.frame, dtype=float).reshape(3, 3).T @ wrench[:3]
        if bodies[0] == body:
            world = -world
        lift = max(float(world[2]), 0.0)
        lifted += lift
        contacts.append(
            {
                "seat_geom": mujoco.mj_id2name(
                    env.model, mujoco.mjtObj.mjOBJ_GEOM, seat_geom
                ),
                "height_above_floor_m": height,
                "upward_force_n": lift,
            }
        )
    fraction = lifted / weight if weight > 0.0 else 0.0
    return {
        "supported": bool(fraction >= MIN_FLOOR_SUPPORT_FRACTION),
        "support_fraction": fraction,
        "support_force_n": lifted,
        "weight_n": weight,
        "minimum_support_fraction": MIN_FLOOR_SUPPORT_FRACTION,
        "floor_z": float(seat["floor_z"]),
        "contacts": contacts,
    }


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
    """Is the slice sitting in ``target``, with the robot out of the way?

    Three questions, in the order a person would ask them: is the seat's floor
    holding the slice up, has the gripper let go, and has everything stopped
    moving.  Nothing here measures an angle - a slice caught on a rim, wedged
    against a wall or lying across the mouth is not held by the floor, so it
    fails the first question without needing a rule of its own.
    """

    mujoco.mj_forward(env.model, env.data)
    body = _bread_body_id(env.model, bread)
    support = floor_support_metrics(env, bread, target)
    stability = bread_stability_metrics(env, bread)
    robot_contact_details = _bread_robot_contact_details(env.model, env.data, body)
    released = not robot_contact_details
    return {
        "success": bool(support["supported"] and released and stability["stable"]),
        "bread": bread,
        "target": target,
        "supported_by_floor": support["supported"],
        "floor_support_fraction": support["support_fraction"],
        "floor_support_force_n": support["support_force_n"],
        "bread_weight_n": support["weight_n"],
        "minimum_floor_support_fraction": MIN_FLOOR_SUPPORT_FRACTION,
        "floor_contacts": support["contacts"],
        "released": released,
        "robot_contact": bool(robot_contact_details),
        "robot_contact_details": robot_contact_details,
        "stable": stability["stable"],
        "speed_m_s": stability["speed_m_s"],
        "angular_speed_rad_s": stability["angular_speed_rad_s"],
        "bread_position_m": np.asarray(env.data.xpos[body], dtype=float).tolist(),
    }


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
    """Which seat, if any, is currently holding this slice up."""

    seats = seat_geometry(env)
    diagnostics: dict[str, Any] = {}
    location: str | None = None
    for target in seats:
        support = floor_support_metrics(env, bread, target, seats=seats)
        diagnostics[target] = {
            "supported_by_floor": support["supported"],
            "floor_support_fraction": support["support_fraction"],
        }
        if support["supported"] and location is None:
            location = target
    return location, diagnostics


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
        # A slice the task never touched has to stay where it was.  Staying in
        # the same seat is what that means for a seated slice: the slider and
        # the neighbouring extraction do jostle it, and rightly so.  The pose
        # test is only the fallback for a slice that was in no seat to start.
        if initial_location is None:
            preserved = bool(
                final_location is None
                and position_error <= PRESERVED_POSITION_TOLERANCE_M
                and orientation_error <= PRESERVED_ORIENTATION_TOLERANCE_DEG
            )
            authority = "unseated_pose"
        else:
            preserved = bool(final_location == initial_location)
            authority = "same_seat"
        bread[bread_id] = {
            "preserved": preserved,
            "position_error_m": position_error,
            "orientation_error_deg": orientation_error,
            "initial_location": initial_location,
            "final_location": final_location,
            "initial_location_diagnostics": initial.bread_location_diagnostics[
                bread_id
            ],
            "final_location_diagnostics": final.bread_location_diagnostics[bread_id],
            "authority": authority,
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
    "FLOOR_CONTACT_HEIGHT_M",
    "LINEAR_SPEED_LIMIT_M_S",
    "MIN_FLOOR_SUPPORT_FRACTION",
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
    "bread_stability_metrics",
    "bread_target_metrics",
    "capture_task_state",
    "container_bounds",
    "evaluate_step",
    "evaluate_task",
    "floor_support_metrics",
    "preservation_metrics",
    "robot_home_metrics",
    "seat_geometry",
    "slider_endpoint",
    "slider_transition_succeeded",
    "step_sequence_matches",
    "switch_endpoint",
    "switch_events_from_trace",
    "switch_transition_succeeded",
]
