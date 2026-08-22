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
    TILTED_TOASTER_BREAD_Z_M,
    TOASTER_TILTED_Y_OFFSET_M,
    TOASTER_TILTED_Z_OFFSET_M,
    ToasterScene,
    toaster_initial_bread_pose,
    toaster_slot_center_m,
)
from tasks.toaster.catalog import (
    INITIAL_PROFILES,
    BreadId,
    TaskSpec,
    get_task,
)
from tasks.toaster.layout import DEFAULT_LAYOUT_ID, scene_for_layout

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

SLIDER_JOINT_NAME = "toaster_slider_joint"
ROCKER_JOINT_NAME = "toaster_interlock_rocker_joint"

# The ordered S2 scan rejected 30 and 25 degrees and accepted 20 degrees.
BREAD_TILT_CANDIDATES_DEG = (30, 25, 20, 15)
BREAD_TILT_SELECTION_STATUS = "frozen"
CONTAINER_FLOOR_TOP_Z_M = 0.004
CONTAINER_TILTED_X_OFFSET_BY_POSITION: Mapping[str, float] = MappingProxyType(
    {"front": 0.0005, "rear": 0.0}
)
CONTAINER_TILTED_Y_OFFSET_BY_POSITION: Mapping[str, float] = MappingProxyType(
    {"front": 0.0035, "rear": 0.005}
)
CONTAINER_TILTED_Z_CLEARANCE_BY_POSITION: Mapping[str, float] = MappingProxyType(
    {"front": 0.002, "rear": 0.002}
)


def _tilted_body_z(support_top_z_m: float) -> float:
    angle = BREAD_TILT_ANGLE_RAD
    return support_top_z_m + (
        math.sin(angle) * BREAD_COLLISION_HALF_Y_M
        + math.cos(angle) * (BREAD_COLLISION_HALF_Z_M - BREAD_COLLISION_LOCAL_Z_M)
    )


TILTED_CONTAINER_BREAD_Z_M = _tilted_body_z(
    CONTAINER_FLOOR_TOP_Z_M
    + max(CONTAINER_TILTED_Z_CLEARANCE_BY_POSITION.values())
)
TILTED_BREAD_QUATERNION_WXYZ = (
    math.cos(BREAD_TILT_ANGLE_RAD / 2.0),
    math.sin(BREAD_TILT_ANGLE_RAD / 2.0),
    0.0,
    0.0,
)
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


def _tilted_pose(center_xy: tuple[float, float], support_top_z_m: float) -> BreadPose:
    return BreadPose(
        position_m=(*center_xy, _tilted_body_z(support_top_z_m)),
        quaternion_wxyz=TILTED_BREAD_QUATERNION_WXYZ,
    )


def _toaster_poses(
    scene: ToasterScene, *, tilted: bool
) -> dict[BreadId, BreadPose]:
    if tilted:
        poses: dict[BreadId, BreadPose] = {}
        for side in ("left", "right"):
            position, quaternion = toaster_initial_bread_pose(scene, side)
            poses[side] = BreadPose(
                position_m=position,
                quaternion_wxyz=quaternion,
            )
        return poses
    yaw_half = scene.toaster_yaw_rad / 2.0
    quaternion = (math.cos(yaw_half), 0.0, 0.0, math.sin(yaw_half))
    return {
        side: BreadPose(
            position_m=toaster_slot_center_m(scene, side),
            quaternion_wxyz=quaternion,
        )
        for side in ("left", "right")
    }


def _container_poses(scene: ToasterScene) -> dict[BreadId, BreadPose]:
    # Identity is tied to the destination slot: the front-source slice goes to
    # the left slot first, and the rear-source slice goes to the right slot.
    front_center = scene.bread_box_left_center_m
    rear_center = scene.bread_box_right_center_m
    return {
        "left": _tilted_pose(
            (
                front_center[0]
                + CONTAINER_TILTED_X_OFFSET_BY_POSITION["front"],
                front_center[1]
                + CONTAINER_TILTED_Y_OFFSET_BY_POSITION["front"],
            ),
            CONTAINER_FLOOR_TOP_Z_M
            + CONTAINER_TILTED_Z_CLEARANCE_BY_POSITION["front"],
        ),
        "right": _tilted_pose(
            (
                rear_center[0]
                + CONTAINER_TILTED_X_OFFSET_BY_POSITION["rear"],
                rear_center[1]
                + CONTAINER_TILTED_Y_OFFSET_BY_POSITION["rear"],
            ),
            CONTAINER_FLOOR_TOP_Z_M
            + CONTAINER_TILTED_Z_CLEARANCE_BY_POSITION["rear"],
        ),
    }


_PROFILE_STATE: Mapping[
    str,
    tuple[
        Literal["toaster_tilted", "toaster_inserted", "containers_tilted"],
        SwitchState,
        SliderState,
    ],
] = MappingProxyType(
    {
        "toaster_tilted_white_up": (
            "toaster_tilted",
            "white_pressed",
            "up",
        ),
        "containers_tilted_white_up": (
            "containers_tilted",
            "white_pressed",
            "up",
        ),
        "toaster_inserted_white_up": (
            "toaster_inserted",
            "white_pressed",
            "up",
        ),
        "toaster_tilted_black_up": (
            "toaster_tilted",
            "black_pressed",
            "up",
        ),
        "toaster_inserted_black_up": (
            "toaster_inserted",
            "black_pressed",
            "up",
        ),
        "toaster_tilted_black_down": (
            "toaster_tilted",
            "black_pressed",
            "down",
        ),
    }
)


def instance_from_profile(
    initial_profile: str,
    *,
    scene: ToasterScene = scene_for_layout(DEFAULT_LAYOUT_ID),
) -> ToasterInstance:
    """Materialize one stable profile key in the selected scene."""

    try:
        bread_layout, switch_state, slider_state = _PROFILE_STATE[initial_profile]
    except (KeyError, TypeError) as error:
        raise KeyError(
            f"unknown toaster initial profile {initial_profile!r}"
        ) from error
    if bread_layout == "containers_tilted":
        bread_poses = _container_poses(scene)
    else:
        bread_poses = _toaster_poses(
            scene,
            tilted=bread_layout == "toaster_tilted",
        )
    return ToasterInstance(
        bread_poses=bread_poses,
        switch_state=switch_state,
        slider_state=slider_state,
    )


def instance_for_task(
    task: str | TaskSpec,
    *,
    scene: ToasterScene = scene_for_layout(DEFAULT_LAYOUT_ID),
) -> ToasterInstance:
    """Return a new independent instance for a catalog task or task id."""

    spec = get_task(task) if isinstance(task, str) else task
    if not isinstance(spec, TaskSpec):
        raise TypeError("task must be a toaster task id or TaskSpec")
    return instance_from_profile(spec.initial_profile, scene=scene)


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
    "BREAD_COLLISION_HALF_Y_M",
    "BREAD_COLLISION_HALF_Z_M",
    "BREAD_COLLISION_LOCAL_Z_M",
    "BREAD_FREE_JOINT_BY_ID",
    "BREAD_GEOM_BY_ID",
    "BREAD_TILT_ANGLE_RAD",
    "BREAD_TILT_CANDIDATES_DEG",
    "BREAD_TILT_SELECTION_STATUS",
    "CONTAINER_BODY_BY_POSITION",
    "CONTAINER_FLOOR_TOP_Z_M",
    "CONTAINER_TILTED_Y_OFFSET_BY_POSITION",
    "CONTAINER_TILTED_X_OFFSET_BY_POSITION",
    "CONTAINER_TILTED_Z_CLEARANCE_BY_POSITION",
    "ROCKER_JOINT_NAME",
    "SLIDER_JOINT_NAME",
    "SWITCH_BODY_BY_COLOR",
    "SWITCH_GEOM_BY_COLOR",
    "SWITCH_JOINT_BY_COLOR",
    "SliderState",
    "SwitchState",
    "TILTED_BREAD_QUATERNION_WXYZ",
    "TILTED_CONTAINER_BREAD_Z_M",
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
    "instance_from_profile",
    "instantiate_task",
]
