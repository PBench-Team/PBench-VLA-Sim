"""MuJoCo assembly for the microwave v16 CAD asset."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
from so101_nexus_core import get_so101_menagerie_model_path

from tasks.common.scene_base import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    SKYBOX_TEXTURE_XML,
    apply_common_model_config,
    rig_worldbody_xml,
    table_geom_xml,
)

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
COLLISION = HERE / "collision"
ROBOT_XML = get_so101_menagerie_model_path()

PHYSICS_TIMESTEP_S = 0.001
ASSEMBLY_ORIGIN_M = (0.1071, 0.0554, 0.0)
RIGHT_DOOR_PIVOT_M = (0.207, -0.0045, 0.075)
LEVER_PIVOT_M = (0.024, 0.019, 0.078)
DRAWER_RANGE_M = (0.0, 0.110)
RIGHT_DOOR_RANGE_RAD = (0.0, math.radians(100.0))
LEVER_RANGE_RAD = (math.radians(-90.0), math.radians(30.0))

STATIC_PARTS = ("cabinet", "back")
DRAWER_PARTS = ("drawer",)
RIGHT_DOOR_PARTS = ("right_door", "m4x25_1", "m4x25_2")
LEVER_PARTS = ("lever_knob", "inner_retaining_washer", "m4_1")
COLLISION_PARTS = STATIC_PARTS + DRAWER_PARTS + ("right_door", "lever_knob")

STATIC_COLLISION = (
    'contype="1" conaffinity="1" condim="3" '
    'friction="1.2 0.005 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" '
    'rgba="0.7 0.7 0.7 0.20" mass="0"'
)
DYNAMIC_COLLISION = (
    'contype="1" conaffinity="1" condim="6" '
    'friction="1.0 0.01 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" '
    'rgba="0.7 0.7 0.7 0.20" density="1000"'
)


@dataclass(frozen=True)
class MicrowavePose:
    """Placement and visual articulation of the imported CAD assembly."""

    center_xy_m: tuple[float, float] = (0.0831, 0.290)
    yaw_rad: float = 0.0
    drawer_extension_m: float = 0.0
    right_door_angle_rad: float = 0.0
    lever_angle_rad: float = 0.0


DEFAULT_POSE = MicrowavePose()


def _manifest_files() -> dict[str, dict]:
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    return {Path(entry["file"]).stem: entry for entry in manifest["files"]}


FILES = _manifest_files()


def _collision_assets() -> dict[str, dict]:
    manifest = json.loads((COLLISION / "manifest.json").read_text(encoding="utf-8"))
    return {entry["name"]: entry for entry in manifest["assets"]}


COLLISION_ASSETS = _collision_assets()


def _quat_z(angle_rad: float) -> str:
    half = angle_rad / 2.0
    return f"{math.cos(half):.9f} 0 0 {math.sin(half):.9f}"


def _vector(values: tuple[float, float, float]) -> str:
    return " ".join(f"{value:.9f}" for value in values)


def _rgba(name: str) -> str:
    return " ".join(f"{value:.9f}" for value in FILES[name]["rgba"])


def mesh_assets_xml() -> str:
    """Return visual and generated convex collision mesh assets."""

    visual = "\n".join(
        f'<mesh name="microwave_{name}" file="{(RAW / entry["file"]).resolve()}"/>'
        for name, entry in FILES.items()
    )
    collision = "\n".join(
        f'<mesh name="microwave_collision_{name}_{index:03d}" '
        f'file="{(COLLISION / part["file"]).resolve()}"/>'
        for name, asset in COLLISION_ASSETS.items()
        for index, part in enumerate(asset["parts"])
    )
    return f"{visual}\n{collision}"


def _geom_xml(name: str, position_m: tuple[float, float, float]) -> str:
    return (
        f'<geom name="microwave_{name}_visual" type="mesh" '
        f'mesh="microwave_{name}" pos="{_vector(position_m)}" '
        f'rgba="{_rgba(name)}" contype="0" conaffinity="0" '
        'group="2" mass="0"/>'
    )


def _group_geoms(names: tuple[str, ...], position_m: tuple[float, float, float]) -> str:
    return "\n".join(_geom_xml(name, position_m) for name in names)


def collision_geom_names(asset_name: str) -> tuple[str, ...]:
    """Return deterministic collision geom names for one decomposed CAD part."""

    if asset_name not in COLLISION_ASSETS:
        raise ValueError(f"unsupported microwave collision asset {asset_name!r}")
    return tuple(
        f"microwave_{asset_name}_part_{index:03d}_collision"
        for index in range(int(COLLISION_ASSETS[asset_name]["part_count"]))
    )


def _collision_geoms_xml(
    asset_name: str,
    position_m: tuple[float, float, float],
    *,
    dynamic: bool,
) -> str:
    attributes = DYNAMIC_COLLISION if dynamic else STATIC_COLLISION
    return "\n".join(
        f'<geom name="{geom_name}" type="mesh" '
        f'mesh="microwave_collision_{asset_name}_{index:03d}" '
        f'pos="{_vector(position_m)}" {attributes}/>'
        for index, geom_name in enumerate(collision_geom_names(asset_name))
    )


def _group_collision_geoms(
    names: tuple[str, ...],
    position_m: tuple[float, float, float],
    *,
    dynamic: bool,
) -> str:
    return "\n".join(
        _collision_geoms_xml(name, position_m, dynamic=dynamic) for name in names
    )


def assembly_xml(pose: MicrowavePose = DEFAULT_POSE) -> str:
    """Return the articulated body tree in its CAD home configuration."""

    origin = ASSEMBLY_ORIGIN_M
    mesh_at_origin = tuple(-value for value in origin)
    door_body = tuple(RIGHT_DOOR_PIVOT_M[index] - origin[index] for index in range(3))
    door_mesh = tuple(-value for value in RIGHT_DOOR_PIVOT_M)
    lever_body = tuple(LEVER_PIVOT_M[index] - origin[index] for index in range(3))
    lever_mesh = tuple(-value for value in LEVER_PIVOT_M)
    x, y = pose.center_xy_m
    return f"""
    <body name="microwave" pos="{x:.9f} {y:.9f} 0"
          quat="{_quat_z(pose.yaw_rad)}">
      {_group_geoms(STATIC_PARTS, mesh_at_origin)}
      {_group_collision_geoms(STATIC_PARTS, mesh_at_origin, dynamic=False)}
      <body name="microwave_drawer">
        <joint name="microwave_drawer_joint" type="slide" axis="0 -1 0"
               range="{DRAWER_RANGE_M[0]} {DRAWER_RANGE_M[1]}" limited="true"
               damping="0.3" frictionloss="0.15"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        {_group_geoms(DRAWER_PARTS, mesh_at_origin)}
        {_group_collision_geoms(DRAWER_PARTS, mesh_at_origin, dynamic=True)}
        <geom name="microwave_drawer_inner_handle_collision" type="box"
              pos="0.020000000 -0.070000000 0.085000000"
              size="0.030000000 0.003000000 0.010000000"
              contype="1" conaffinity="1" condim="6"
              friction="1.5 0.01 0.0001" solref="0.005 1"
              solimp="0.99 0.999 0.001" density="1000"
              rgba="0.7 0.7 0.7 0.20" group="3"/>
        <site name="microwave_drawer_handle_site"
              pos="0.012400000 -0.052400000 0.060000000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_drawer_hook_site"
              pos="0.012400000 -0.035400000 0.050000000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_drawer_inner_handle_site"
              pos="0.020000000 -0.064000000 0.090000000" size="0.002"
              rgba="0 1 0 0"/>
      </body>
      <body name="microwave_right_door" pos="{_vector(door_body)}">
        <joint name="microwave_right_door_joint" type="hinge" axis="0 0 1"
               range="{RIGHT_DOOR_RANGE_RAD[0]} {RIGHT_DOOR_RANGE_RAD[1]}"
               limited="true" damping="0.03" frictionloss="0.01"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        {_group_geoms(RIGHT_DOOR_PARTS, door_mesh)}
        {_collision_geoms_xml("right_door", door_mesh, dynamic=True)}
        <site name="microwave_door_handle_site"
              pos="-0.137000000 -0.034100000 0.001000000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_door_handle_slot_site"
              pos="-0.145000000 -0.036100000 0.033000000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_door_handle_upper_hook_site"
              pos="-0.139700000 -0.037700000 0.034000000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_door_upper_left_frame_site"
              pos="-0.122000000 0.004500000 0.069500000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_door_upper_site"
              pos="-0.127000000 -0.000500000 0.058000000" size="0.002"
              rgba="0 1 0 0"/>
      </body>
      <body name="microwave_lever" pos="{_vector(lever_body)}">
        <joint name="microwave_lever_joint" type="hinge" axis="0 1 0"
               range="{LEVER_RANGE_RAD[0]} {LEVER_RANGE_RAD[1]}" limited="true"
               damping="0.008" frictionloss="0.005"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        {_group_geoms(LEVER_PARTS, lever_mesh)}
        {_collision_geoms_xml("lever_knob", lever_mesh, dynamic=True)}
        <site name="microwave_lever_grasp_site"
              pos="0 -0.047000000 0" size="0.002" rgba="0 1 0 0"/>
      </body>
    </body>"""


def scene_xml(
    model_name: str = "microwave_asset_preview",
    pose: MicrowavePose = DEFAULT_POSE,
) -> str:
    """Build a common SO101 scene containing the articulated asset."""

    return f"""
<mujoco model="{model_name}">
  <option timestep="{PHYSICS_TIMESTEP_S}" gravity="0 0 -9.81"
          integrator="implicitfast" cone="elliptic" impratio="10"
          noslip_iterations="5"/>
  <compiler angle="radian"/>
  <include file="{ROBOT_XML.resolve()}"/>
  <asset>
    {SKYBOX_TEXTURE_XML}
    {mesh_assets_xml()}
  </asset>
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.45 0.45 0.45"
               specular="0 0 0"/>
    <global offwidth="{CAMERA_WIDTH}" offheight="{CAMERA_HEIGHT}"/>
  </visual>
  <worldbody>
{rig_worldbody_xml()}
{table_geom_xml()}
{assembly_xml(pose)}
  </worldbody>
  <contact>
    <exclude body1="microwave" body2="microwave_drawer"/>
    <exclude body1="microwave" body2="microwave_right_door"/>
    <exclude body1="microwave" body2="microwave_lever"/>
  </contact>
</mujoco>
"""


def _set_initial_joint_positions(model: mujoco.MjModel, pose: MicrowavePose) -> None:
    values = {
        "microwave_drawer_joint": pose.drawer_extension_m,
        "microwave_right_door_joint": pose.right_door_angle_rad,
        "microwave_lever_joint": pose.lever_angle_rad,
    }
    for name, value in values.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        low, high = model.jnt_range[joint]
        if value < low or value > high:
            raise ValueError(f"initial {name} position {value} outside [{low}, {high}]")
        model.qpos0[model.jnt_qposadr[joint]] = value


def compile_model(
    model_name: str = "microwave_asset_preview",
    pose: MicrowavePose = DEFAULT_POSE,
) -> mujoco.MjModel:
    """Compile the articulated scene and apply its initial joint positions."""

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=ROBOT_XML.parent, delete=False
    ) as file:
        file.write(scene_xml(model_name, pose))
        path = Path(file.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)
    apply_common_model_config(model, override_wrist_camera=False)
    # These are the three intended grasp surfaces.  The common scene config
    # normalizes generic sliding friction to 0.6; restore a rubber-on-plastic
    # grasp coefficient here so a closed SO101 jaw can transmit mechanism
    # motion without relying on excessive normal force.
    for asset_name in ("drawer", "right_door", "lever_knob"):
        for geom_name in collision_geom_names(asset_name):
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            model.geom_friction[geom, 0] = 1.5
    _set_initial_joint_positions(model, pose)
    model.opt.timestep = PHYSICS_TIMESTEP_S
    return model


__all__ = [
    "ASSEMBLY_ORIGIN_M",
    "COLLISION",
    "COLLISION_PARTS",
    "DRAWER_RANGE_M",
    "LEVER_PIVOT_M",
    "LEVER_RANGE_RAD",
    "RIGHT_DOOR_PIVOT_M",
    "RIGHT_DOOR_RANGE_RAD",
    "MicrowavePose",
    "assembly_xml",
    "collision_geom_names",
    "compile_model",
    "mesh_assets_xml",
    "scene_xml",
]
