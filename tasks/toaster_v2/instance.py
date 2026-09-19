"""Deterministic initial-state instances for the toaster task catalog.

This module is the only task-level adapter for the toaster asset's historical
left/right names.  Catalog, planning, success, and collection code should use
the semantic color/position keys exported here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Mapping, cast

from tasks.assets.toaster.model import (
    BREAD_COLLISION_HALF_X_M,
    BREAD_COLLISION_HALF_Y_M,
    BREAD_COLLISION_HALF_Z_M,
    BREAD_COLLISION_LOCAL_Z_M,
    BREAD_TILT_ANGLE_RAD,
    CONTAINER_BREAD_LEAN_RAD,
    TILTED_TOASTER_BREAD_Z_M,
    TOASTER_TILTED_Y_OFFSET_M,
    TOASTER_TILTED_Z_OFFSET_M,
    ToasterScene,
    container_initial_bread_pose,
    toaster_initial_bread_pose,
)
from tasks.toaster_v2.catalog import (
    BREAD_IDS,
    CONTAINERS,
    INITIAL_PROFILES,
    PROFILE_SEATS,
    TOASTER_SLOTS,
    BreadId,
    TaskSpec,
    get_task,
    initial_profile_for,
)
from tasks.toaster_v2.layout import (
    DEFAULT_LAYOUT_ID,
    layout_id_for_scene,
    scene_for_layout,
)

if TYPE_CHECKING:
    import mujoco

SwitchState = Literal["black_pressed", "white_pressed"]
SliderState = Literal["up", "down"]

# Semantic names -> existing MuJoCo asset names.  The apparent inversion is
# intentional: the imported CAD names describe source-file sides, whereas the
# task contract describes the controls as seen by the robot/user.
SWITCH_JOINT_BY_COLOR: Mapping[str, str] = MappingProxyType(
    {
        "black": "toaster_right_button_joint",
        "white": "toaster_left_button_joint",
    }
)
SWITCH_BODY_BY_COLOR: Mapping[str, str] = MappingProxyType(
    {
        "black": "toaster_right_button",
        "white": "toaster_left_button",
    }
)
SWITCH_GEOM_BY_COLOR: Mapping[str, str] = MappingProxyType(
    {
        "black": "toaster_right_button_collision",
        "white": "toaster_left_button_collision",
    }
)
CONTAINER_BODY_BY_POSITION: Mapping[str, str] = MappingProxyType(
    {
        "front": "toaster_bread_box_left",
        "rear": "toaster_bread_box_right",
    }
)
BREAD_FREE_JOINT_BY_ID: Mapping[str, str] = MappingProxyType(
    {
        "left": "toaster_bread_left_free",
        "right": "toaster_bread_right_free",
    }
)
BREAD_GEOM_BY_ID: Mapping[str, str] = MappingProxyType(
    {
        "left": "toaster_bread_left_collision",
        "right": "toaster_bread_right_collision",
    }
)
TOASTER_SLOT_REFERENCE_SITE_BY_SIDE: Mapping[str, str] = MappingProxyType(
    {
        "left": "toaster_bread_slot_left_reference",
        "right": "toaster_bread_slot_right_reference",
    }
)

SLIDER_GEOM_NAME = "toaster_slider_handle_collision"
SLIDER_JOINT_NAME = "toaster_slider_joint"
ROCKER_JOINT_NAME = "toaster_interlock_rocker_joint"

# The ordered S2 scan rejected 30 and 25 degrees and accepted 20 degrees.
BREAD_TILT_CANDIDATES_DEG = (30, 25, 20, 15)
BREAD_TILT_SELECTION_STATUS = "frozen"
VERTICAL_BREAD_QUATERNION_WXYZ = (1.0, 0.0, 0.0, 0.0)


def _float_tuple(raw: object, length: int, field_name: str) -> tuple[float, ...]:
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{field_name} must contain {length} finite numbers")
    try:
        values = tuple(raw)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(
            f"{field_name} must contain {length} finite numbers"
        ) from error
    if len(values) != length:
        raise ValueError(f"{field_name} must contain {length} finite numbers")
    if any(isinstance(value, bool) for value in values):
        raise ValueError(f"{field_name} must contain {length} finite numbers")
    try:
        floats = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field_name} must contain {length} finite numbers"
        ) from error
    if not all(math.isfinite(value) for value in floats):
        raise ValueError(f"{field_name} must contain finite values")
    return floats


def _require_exact_keys(
    raw: Mapping[str, Any], expected: set[str], context: str
) -> None:
    actual = set(raw)
    if actual != expected:
        raise ValueError(
            f"{context} fields differ: missing={sorted(expected - actual)!r}, "
            f"extra={sorted(actual - expected)!r}"
        )


@dataclass(frozen=True)
class BreadPose:
    """World pose of one bread body; quaternion order is MuJoCo ``wxyz``."""

    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        position = _float_tuple(self.position_m, 3, "bread position_m")
        quaternion = _float_tuple(self.quaternion_wxyz, 4, "bread quaternion_wxyz")
        norm = math.sqrt(sum(value * value for value in quaternion))
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"bread quaternion_wxyz must have unit length, got {norm:.9g}"
            )
        object.__setattr__(
            self, "position_m", cast(tuple[float, float, float], position)
        )
        object.__setattr__(
            self,
            "quaternion_wxyz",
            cast(tuple[float, float, float, float], quaternion),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "position_m": list(self.position_m),
            "quaternion_wxyz": list(self.quaternion_wxyz),
        }

    @classmethod
    def from_dict(cls, raw: object) -> BreadPose:
        if not isinstance(raw, Mapping):
            raise ValueError("bread pose must be an object")
        values = cast(Mapping[str, Any], raw)
        _require_exact_keys(values, {"position_m", "quaternion_wxyz"}, "bread pose")
        return cls(
            position_m=cast(tuple[float, float, float], values["position_m"]),
            quaternion_wxyz=cast(
                tuple[float, float, float, float],
                values["quaternion_wxyz"],
            ),
        )


@dataclass(frozen=True)
class ToasterInstance:
    """Complete task-specific object/mechanism state after robot reset."""

    bread_poses: dict[BreadId, BreadPose]
    switch_state: SwitchState
    slider_state: SliderState

    def __post_init__(self) -> None:
        if not isinstance(self.bread_poses, Mapping):
            raise ValueError("bread_poses must be an object")
        if set(self.bread_poses) != {"left", "right"}:
            raise ValueError("bread_poses must contain exactly left and right")
        if not all(isinstance(pose, BreadPose) for pose in self.bread_poses.values()):
            raise ValueError("bread_poses values must be BreadPose objects")
        if self.switch_state not in {"black_pressed", "white_pressed"}:
            raise ValueError(f"unknown switch state {self.switch_state!r}")
        if self.slider_state not in {"up", "down"}:
            raise ValueError(f"unknown slider state {self.slider_state!r}")
        # Own the mapping and preserve a stable serialization order.
        object.__setattr__(
            self,
            "bread_poses",
            {
                "left": self.bread_poses["left"],
                "right": self.bread_poses["right"],
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bread_poses": {
                bread: self.bread_poses[bread].to_dict() for bread in ("left", "right")
            },
            "switch_state": self.switch_state,
            "slider_state": self.slider_state,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ToasterInstance:
        if not isinstance(raw, Mapping):
            raise ValueError("toaster instance must be an object")
        values = cast(Mapping[str, Any], raw)
        _require_exact_keys(
            values,
            {"bread_poses", "switch_state", "slider_state"},
            "toaster instance",
        )
        raw_poses = values["bread_poses"]
        if not isinstance(raw_poses, Mapping):
            raise ValueError("bread_poses must be an object")
        poses = cast(Mapping[str, Any], raw_poses)
        if set(poses) != {"left", "right"}:
            raise ValueError("bread_poses must contain exactly left and right")
        switch_state = values["switch_state"]
        slider_state = values["slider_state"]
        if not isinstance(switch_state, str):
            raise ValueError("switch state must be a string")
        if not isinstance(slider_state, str):
            raise ValueError("slider state must be a string")
        return cls(
            bread_poses={
                "left": BreadPose.from_dict(poses["left"]),
                "right": BreadPose.from_dict(poses["right"]),
            },
            switch_state=cast(SwitchState, switch_state),
            slider_state=cast(SliderState, slider_state),
        )


def _toaster_poses(scene: ToasterScene) -> dict[BreadId, BreadPose]:
    poses: dict[BreadId, BreadPose] = {}
    for side in ("left", "right"):
        position, quaternion = toaster_initial_bread_pose(scene, side)
        poses[side] = BreadPose(position_m=position, quaternion_wxyz=quaternion)
    return poses


def _container_poses(scene: ToasterScene) -> dict[BreadId, BreadPose]:
    # Identity is tied to the destination slot: the front-source slice goes to
    # the left slot first, and the rear-source slice goes to the right slot.
    poses: dict[BreadId, BreadPose] = {}
    for side in ("left", "right"):
        position, quaternion = container_initial_bread_pose(scene, side)
        poses[cast(BreadId, side)] = BreadPose(
            position_m=position, quaternion_wxyz=quaternion
        )
    return poses


SEAT_POSE_SOURCE: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "toaster_left_slot": ("toaster", "left"),
        "toaster_right_slot": ("toaster", "right"),
        "front_container": ("container", "left"),
        "rear_container": ("container", "right"),
    }
)


def seated_bread_pose(scene: ToasterScene, location: str) -> BreadPose:
    """Where a slice comes to rest in one seat, whichever slice it is.

    This is the pose the layout itself uses to lay a slice out, so it doubles as
    the pose a placement is aiming for.
    """

    try:
        owner, side = SEAT_POSE_SOURCE[location]
    except KeyError as error:
        raise ValueError(f"unknown bread location {location!r}") from error
    if owner == "toaster":
        return _toaster_poses(scene)[cast(BreadId, side)]
    return _container_poses(scene)[cast(BreadId, side)]


# ``catalog.PROFILE_SEATS`` says where the two slices start; this table only
# carries the two mechanism endpoints that go with each profile name.
_PROFILE_MECHANISM: Mapping[str, tuple[SwitchState, SliderState]] = MappingProxyType(
    {
        "toaster_tilted_white_up": ("white_pressed", "up"),
        "toaster_tilted_black_up": ("black_pressed", "up"),
        "toaster_tilted_black_down": ("black_pressed", "down"),
        "containers_tilted_white_up": ("white_pressed", "up"),
        "containers_tilted_black_up": ("black_pressed", "up"),
        "containers_tilted_black_down": ("black_pressed", "down"),
        "front_left_tilted_white_up": ("white_pressed", "up"),
        "front_right_tilted_white_up": ("white_pressed", "up"),
        "left_front_tilted_black_down": ("black_pressed", "down"),
    }
)


def profile_seats(initial_profile: str) -> dict[BreadId, str]:
    """Where each slice starts in this profile, as catalog bread locations."""

    try:
        seats = PROFILE_SEATS[initial_profile]
    except (KeyError, TypeError) as error:
        raise KeyError(
            f"unknown toaster initial profile {initial_profile!r}"
        ) from error
    return {"left": seats[0], "right": seats[1]}


def profile_mechanisms(initial_profile: str) -> tuple[SwitchState, SliderState]:
    """The switch and slider endpoints this profile starts at."""

    try:
        return _PROFILE_MECHANISM[initial_profile]
    except (KeyError, TypeError) as error:
        raise KeyError(
            f"unknown toaster initial profile {initial_profile!r}"
        ) from error


# How far a slice may be nudged off its seat.  The toaster and the containers
# are bolted down and only ever sit at the four registered layouts, but the
# slices are what the operator puts there by hand and they land somewhere
# slightly different every time - the real dataset's own grasps scatter by
# millimetres for exactly this reason.  So this, not the scene, is the toaster
# task's spatial-diversity axis.
#
# The replay follows a nudged slice: ``retarget.grasp_slice_offsets`` moves the
# grasp anchor by the same shift, so this is a compensated perturbation like the
# object offset, not a tracking error the grip has to absorb.
# The jitter is expressed in the *slice's own* frame, not the world's, because
# a seat is not equally free in every direction:
#
#   along  - the slice's long horizontal axis (width, half-extent 25 mm):
#            sliding sideways inside the seat, which is where the room is.
#   across - the slice's face normal (thickness, half-extent 5.5 mm): the slot's
#            funnel is 21 mm at the bottom against an 11 mm slice, so there are
#            only a couple of millimetres a side here.
#
# A world-frame nudge mixes the two and drives the slice into the seat wall: at
# 8 mm only 11/30 container samples stayed put and MuJoCo reported unstable
# QACC.  That was geometry, not a tolerance.
#
# The windows below are where the slice still settles on its own and the replay
# still comes out clean; the slice-frame sweep that set them (6 samples x 32
# cells x 2 axes x 2/4/8/12 mm) reads:
#
#   seat       axis      2mm   4mm   8mm  12mm   (settled / clean)
#   container  along    100/73 100/83 100/73 100/83
#   container  across    93/56  70/26  33/16  16/0
#   slot       along    100/86 100/79  66/53  29/25
#   slot       across    76/66  69/59  51/48  41/34
#
# Container "along" never found its limit inside the sweep; it is held at 12 mm
# because that is as far as the measurement goes, not because it failed there.
# "across" is the tight axis in both seats - it is the direction the seat walls
# are in - so both are held at 1 mm.  The room is on "along", which is also the
# axis a human placement actually varies.
SLICE_JITTER_WINDOW_M = MappingProxyType(
    {
        "container": (0.012, 0.001),
        "slot": (0.004, 0.001),
    }
)
SLICE_JITTER_AXES = ("along", "across")


def _rotate(quaternion_wxyz: tuple[float, float, float, float],
            vector: tuple[float, float, float]) -> tuple[float, float, float]:
    """Rotate a vector by a wxyz quaternion, without pulling in MuJoCo."""

    w, x, y, z = quaternion_wxyz
    vx, vy, vz = vector
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def seat_kind(location: str) -> str:
    """Whether one bread location is a container or a toaster slot."""

    if location in CONTAINERS:
        return "container"
    if location in TOASTER_SLOTS:
        return "slot"
    raise ValueError(f"unknown bread location {location!r}")


def sample_slice_jitter(
    rng, initial_profile: str, *, scale: float = 1.0
) -> dict[BreadId, tuple[float, float]]:
    """Draw one ``(along, across)`` nudge per slice, in the slice's own frame.

    The window comes from the seat the profile uses, so a caller cannot spend the
    containers' sideways room on a slice wedged in a slot.
    """

    if scale < 0.0:
        raise ValueError("scale must not be negative")
    seats = profile_seats(initial_profile)
    jitter: dict[BreadId, tuple[float, float]] = {}
    for bread in BREAD_IDS:
        along, across = SLICE_JITTER_WINDOW_M[seat_kind(seats[bread])]
        along, across = along * scale, across * scale
        jitter[bread] = (
            float(rng.uniform(-along, along)),
            float(rng.uniform(-across, across)),
        )
    return jitter


def instance_from_profile(
    initial_profile: str,
    *,
    scene: ToasterScene = scene_for_layout(DEFAULT_LAYOUT_ID),
    slice_jitter: Mapping[str, tuple[float, float]] | None = None,
) -> ToasterInstance:
    """Materialize one stable profile key in the selected scene.

    ``slice_jitter`` nudges each slice off the seat the profile puts it on, as
    ``(along, across)`` in the slice's own frame.  With no jitter this is the
    exact pose every calibrated clip was scanned against.
    """

    switch_state, slider_state = profile_mechanisms(initial_profile)
    bread_poses = {
        bread: seated_bread_pose(scene, location)
        for bread, location in profile_seats(initial_profile).items()
    }
    if slice_jitter:
        unknown = sorted(set(slice_jitter) - set(BREAD_IDS))
        if unknown:
            raise ValueError(f"unknown bread ids in slice_jitter: {unknown!r}")
        moved = {}
        for bread, pose in bread_poses.items():
            if bread not in slice_jitter:
                moved[bread] = pose
                continue
            along, across = (float(value) for value in slice_jitter[bread])
            shift = _rotate(pose.quaternion_wxyz, (along, across, 0.0))
            moved[bread] = BreadPose(
                position_m=(
                    pose.position_m[0] + shift[0],
                    pose.position_m[1] + shift[1],
                    pose.position_m[2] + shift[2],
                ),
                quaternion_wxyz=pose.quaternion_wxyz,
            )
        bread_poses = moved
    return ToasterInstance(
        bread_poses=bread_poses,
        switch_state=switch_state,
        slider_state=slider_state,
    )


def instance_for_task(
    task: str | TaskSpec,
    *,
    scene: ToasterScene = scene_for_layout(DEFAULT_LAYOUT_ID),
    slice_jitter: Mapping[str, tuple[float, float]] | None = None,
    episode: int | None = None,
) -> ToasterInstance:
    """Return a new independent instance for a catalog task or task id.

    Which slices sit where depends on the table the task is collected on, and
    four cells split between two placements episode by episode, so the scene
    picks the layout and ``episode`` picks within the cell.
    """

    spec = get_task(task) if isinstance(task, str) else task
    if not isinstance(spec, TaskSpec):
        raise TypeError("task must be a toaster task id or TaskSpec")
    profile = initial_profile_for(
        layout_id_for_scene(scene), spec.task_id, episode=episode
    )
    return instance_from_profile(profile, scene=scene, slice_jitter=slice_jitter)


# The inspection/planning terminology uses this spelling; keep it as a direct
# alias so callers do not create a second source of profile semantics.
instantiate_task = instance_for_task


def initial_state_config() -> dict[str, Any]:
    """Serializable constants for S2/collection configuration snapshots."""

    return {
        "profiles": {
            profile: instance_from_profile(profile).to_dict()
            for profile in INITIAL_PROFILES
        },
        "semantic_asset_names": {
            "switch_joint_by_color": dict(SWITCH_JOINT_BY_COLOR),
            "container_body_by_position": dict(CONTAINER_BODY_BY_POSITION),
            "bread_free_joint_by_id": dict(BREAD_FREE_JOINT_BY_ID),
        },
        "bread_tilt_angle_rad": BREAD_TILT_ANGLE_RAD,
        "bread_tilt_candidates_deg": list(BREAD_TILT_CANDIDATES_DEG),
        "container_bread_lean_rad": dict(CONTAINER_BREAD_LEAN_RAD),
        "toaster_tilted_y_offset_m": TOASTER_TILTED_Y_OFFSET_M,
        "toaster_tilted_z_offset_m": TOASTER_TILTED_Z_OFFSET_M,
    }


def _joint_id(model: Any, joint_name: str) -> int:
    import mujoco

    joint_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name))
    if joint_id < 0:
        raise KeyError(f"MuJoCo joint {joint_name!r} is missing")
    return joint_id


def _set_joint_endpoint(model: Any, data: Any, joint_name: str, upper: bool) -> None:
    joint_id = _joint_id(model, joint_name)
    qpos_address = int(model.jnt_qposadr[joint_id])
    dof_address = int(model.jnt_dofadr[joint_id])
    data.qpos[qpos_address] = float(model.jnt_range[joint_id, int(upper)])
    data.qvel[dof_address] = 0.0
    data.qfrc_applied[dof_address] = 0.0


def apply_instance(
    model: "mujoco.MjModel", data: "mujoco.MjData", instance: ToasterInstance
) -> None:
    """Apply a task instance immediately after ``reset_task_data``.

    The function changes only the two bread freejoints and the three toaster
    mechanisms.  Robot qpos/control and unrelated scene state remain untouched.
    """

    import mujoco

    if not isinstance(instance, ToasterInstance):
        raise TypeError("instance must be a ToasterInstance")
    for bread in ("left", "right"):
        joint_id = _joint_id(model, BREAD_FREE_JOINT_BY_ID[bread])
        qpos_address = int(model.jnt_qposadr[joint_id])
        dof_address = int(model.jnt_dofadr[joint_id])
        pose = instance.bread_poses[bread]
        data.qpos[qpos_address : qpos_address + 3] = pose.position_m
        data.qpos[qpos_address + 3 : qpos_address + 7] = pose.quaternion_wxyz
        data.qvel[dof_address : dof_address + 6] = 0.0
        data.qfrc_applied[dof_address : dof_address + 6] = 0.0

    white_pressed = instance.switch_state == "white_pressed"
    _set_joint_endpoint(model, data, ROCKER_JOINT_NAME, white_pressed)
    _set_joint_endpoint(model, data, SWITCH_JOINT_BY_COLOR["black"], white_pressed)
    _set_joint_endpoint(model, data, SWITCH_JOINT_BY_COLOR["white"], white_pressed)
    _set_joint_endpoint(model, data, SLIDER_JOINT_NAME, instance.slider_state == "up")
    mujoco.mj_forward(model, data)


__all__ = [
    "BREAD_COLLISION_HALF_X_M",
    "SLICE_JITTER_AXES",
    "SLICE_JITTER_WINDOW_M",
    "BREAD_COLLISION_HALF_Y_M",
    "BREAD_COLLISION_HALF_Z_M",
    "BREAD_COLLISION_LOCAL_Z_M",
    "BREAD_FREE_JOINT_BY_ID",
    "BREAD_GEOM_BY_ID",
    "BREAD_TILT_ANGLE_RAD",
    "BREAD_TILT_CANDIDATES_DEG",
    "BREAD_TILT_SELECTION_STATUS",
    "CONTAINER_BODY_BY_POSITION",
    "CONTAINER_BREAD_LEAN_RAD",
    "ROCKER_JOINT_NAME",
    "SEAT_POSE_SOURCE",
    "SLIDER_GEOM_NAME",
    "SLIDER_JOINT_NAME",
    "SWITCH_BODY_BY_COLOR",
    "SWITCH_GEOM_BY_COLOR",
    "SWITCH_JOINT_BY_COLOR",
    "SliderState",
    "SwitchState",
    "TILTED_TOASTER_BREAD_Z_M",
    "TOASTER_TILTED_Y_OFFSET_M",
    "TOASTER_TILTED_Z_OFFSET_M",
    "TOASTER_SLOT_REFERENCE_SITE_BY_SIDE",
    "ToasterInstance",
    "VERTICAL_BREAD_QUATERNION_WXYZ",
    "BreadPose",
    "apply_instance",
    "initial_state_config",
    "instance_for_task",
    "sample_slice_jitter",
    "profile_mechanisms",
    "profile_seats",
    "seat_kind",
    "instance_from_profile",
    "instantiate_task",
    "seated_bread_pose",
]
