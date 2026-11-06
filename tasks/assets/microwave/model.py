"""MuJoCo assembly for the 2026-08-23 microwave CAD asset."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco

from tasks.common.robot_asset import SO101_MODEL_XML
from tasks.common.scene_base import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    NOSLIP_ITERATIONS,
    SKYBOX_TEXTURE_XML,
    SLIDING_FRICTION,
    apply_common_model_config,
    rig_worldbody_xml,
    table_geom_xml,
)

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
COLLISION = HERE / "collision"
ROBOT_XML = SO101_MODEL_XML

PHYSICS_TIMESTEP_S = 0.001
ASSEMBLY_BOUNDS_M = (
    (-0.086129457, -0.188999996, -0.077523112),
    (0.115844041, 0.003, 0.052476883),
)
# Fixed at the rear-right of the common table; Z puts the lowest cabinet point
# on the tabletop.  X/Y are the original layout (lever pivot on world X=0,
# root Y 0.426) shifted by (0, +15) mm: replaying the real microwave_v21
# pos_action through the real servo model and joint zero offsets, this
# robot-microwave offset passes the most episodes (2026-11-03,
# artifacts/tasks/microwave/202611031703_kinematic_v1).  Refit (0, -5) mm for the
# series link compliance (so101.xml *_flex), 244 -> 251/324 passing in the fit, 248 in the
# production rerun (2026-11-05, artifacts/tasks/toaster_v2/202611051400_series_compliance).
MICROWAVE_ROOT_POSITION_M = (
    0.05643296983696519,
    0.436,
    0.0775231122970581,
)
DOOR_PIVOT_M = (0.1158705443777144, -0.150, -0.012523116543889)
LEVER_PIVOT_M = (-0.05643296983696519, -0.1306, -0.0020412166792996844)
DRAWER_RANGE_M = (0.0, 0.110)
DOOR_RANGE_RAD = (0.0, math.radians(150.0))
# The STEP mesh is the right endpoint.  Rotating it -90 degrees around +Y
# produces the symmetric left endpoint; -45 degrees is vertical.
LEVER_RANGE_RAD = (-math.pi / 2.0, 0.0)
LEVER_VERTICAL_RAD = -math.pi / 4.0
LEVER_UPPER_SITE_AT_RIGHT_M = (
    0.018384776310850223,
    0.0,
    0.018384776310850247,
)

TIRAMISU_HALF_SIZE_M = (0.017664943, 0.017653674, 0.011351420)
TIRAMISU_INITIAL_CENTER_M = (-0.120, 0.220, 0.011851420)
TIRAMISU_MASS_KG = 0.015

DRAWER_OPENING_CENTER_LOCAL_M = (0.034221, -0.074)
DRAWER_OPENING_HALF_XY_M = (0.055650, 0.070)
DRAWER_HANDLE_LOCAL_Y_M = -0.146
DRAWER_FLOOR_TOP_LOCAL_Z_M = -0.064523116
DRAWER_RIM_LOCAL_Z_M = -0.013523117

STATIC_PARTS = ("body", "back", "top", "left", "knob_bg", "limit_block")
DRAWER_PARTS = ("drawer",)
DOOR_PARTS = ("door",)
LEVER_PARTS = ("lever_knob",)
COLLISION_PARTS = STATIC_PARTS + DRAWER_PARTS + DOOR_PARTS + LEVER_PARTS

# The gripper geoms use condim=6 for object grasps.  Keep that behavior on the
# tiramisu, drawer and lever, but use ordinary tangential contact when these
# same geoms rub across the door or the cabinet's upper front lip.  camera_box*
# belongs to the same priority=1 collision class and can hit the lip while the
# arm withdraws, so it is included in this microwave-local rule.
MICROWAVE_RELEASE_ROBOT_GEOMS = (
    "fixed_jaw_box1",
    "fixed_jaw_box2",
    "fixed_jaw_box3",
    "fixed_jaw_box4",
    "fixed_jaw_box5",
    "fixed_jaw_box6",
    "fixed_jaw_box7",
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
    "fixed_jaw_mesh0",
    "moving_jaw_box1",
    "moving_jaw_box2",
    "moving_jaw_box3",
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
    "moving_jaw_mesh0",
    "moving_jaw_mesh1",
    "camera_box1",
    "camera_box2",
)
MICROWAVE_RELEASE_ASSETS = ("top", "door")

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
    """Initial appliance root pose and articulation."""

    drawer_extension_m: float = 0.0
    door_angle_rad: float = 0.0
    lever_angle_rad: float = LEVER_VERTICAL_RAD
    root_position_m: tuple[float, float, float] = MICROWAVE_ROOT_POSITION_M
    root_yaw_rad: float = 0.0

    @property
    def right_door_angle_rad(self) -> float:
        """Compatibility alias for the earlier microwave task draft."""

        return self.door_angle_rad


DEFAULT_POSE = MicrowavePose()


def _manifest_files() -> dict[str, dict]:
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    return {Path(entry["file"]).stem: entry for entry in manifest["files"]}


FILES = _manifest_files()


def _collision_assets() -> dict[str, dict]:
    manifest = json.loads((COLLISION / "manifest.json").read_text(encoding="utf-8"))
    return {entry["name"]: entry for entry in manifest["assets"]}


COLLISION_ASSETS = _collision_assets()


def _vector(values: tuple[float, ...]) -> str:
    return " ".join(f"{value:.9f}" for value in values)


def _rgba(name: str) -> str:
    return _vector(tuple(FILES[name]["rgba"]))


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


def _robot_surface_release_pairs_xml() -> str:
    """Remove torsional/rolling constraints on robot-to-door/upper-shell contact."""

    targets = tuple(
        geom
        for asset_name in MICROWAVE_RELEASE_ASSETS
        for geom in collision_geom_names(asset_name)
    )
    return "\n".join(
        f'    <pair geom1="{robot}" geom2="{target}" condim="3" '
        f'friction="{SLIDING_FRICTION} {SLIDING_FRICTION} 0.005 0.0005 0.0005" '
        # Preserve the priority=1 gripper impedance.  The shorter time constant
        # matches the microwave surface and expels the archived 2.8 mm overlap;
        # changing only condim leaves that deeply interlocked snapshot trapped.
        'solref="0.005 1" '
        'solimp="0.9 0.95 0.001 0.5 2"/>'
        for robot in MICROWAVE_RELEASE_ROBOT_GEOMS
        for target in targets
    )


def assembly_xml(pose: MicrowavePose = DEFAULT_POSE) -> str:
    """Return the fixed appliance layout and its three articulated mechanisms."""

    zero = (0.0, 0.0, 0.0)
    door_mesh = tuple(-value for value in DOOR_PIVOT_M)
    lever_mesh = tuple(-value for value in LEVER_PIVOT_M)
    return f"""
    <body name="microwave" pos="{_vector(pose.root_position_m)}"
          quat="{math.cos(pose.root_yaw_rad / 2.0):.9f} 0 0 {math.sin(pose.root_yaw_rad / 2.0):.9f}">
      {_group_geoms(STATIC_PARTS, zero)}
      {_group_collision_geoms(STATIC_PARTS, zero, dynamic=False)}
      <body name="microwave_drawer">
        <joint name="microwave_drawer_joint" type="slide" axis="0 -1 0"
               range="{DRAWER_RANGE_M[0]} {DRAWER_RANGE_M[1]}" limited="true"
               damping="0.3" frictionloss="0.20"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        {_group_geoms(DRAWER_PARTS, zero)}
        {_group_collision_geoms(DRAWER_PARTS, zero, dynamic=True)}
        <site name="microwave_drawer_handle_site"
              pos="0.034221000 {DRAWER_HANDLE_LOCAL_Y_M:.9f} -0.040500000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_drawer_handle_top_site"
              pos="0.034221000 {DRAWER_HANDLE_LOCAL_Y_M:.9f} {DRAWER_RIM_LOCAL_Z_M:.9f}" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_drawer_interior_site"
              pos="0.034221000 -0.074000000 -0.064523116" size="0.002"
              rgba="0 1 0 0"/>
      </body>
      <body name="microwave_right_door" pos="{_vector(DOOR_PIVOT_M)}">
        <!-- 真机门随夹爪走、松手即停；damping=0 时一拨就滑行到底。0.02 让滑行 <3°。 -->
        <joint name="microwave_right_door_joint" type="hinge" axis="0 0 1"
               range="{DOOR_RANGE_RAD[0]} {DOOR_RANGE_RAD[1]}"
               limited="true" damping="0.02" frictionloss="0.003"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        {_group_geoms(DOOR_PARTS, door_mesh)}
        {_group_collision_geoms(DOOR_PARTS, door_mesh, dynamic=True)}
        <site name="microwave_door_handle_site"
              pos="-0.133900000 -0.035000000 0.001500000" size="0.002"
              rgba="0 1 0 0"/>
        <site name="microwave_door_upper_left_site"
              pos="-0.135800000 -0.001000000 0.057000000" size="0.002"
              rgba="0 1 0 0"/>
      </body>
      <body name="microwave_lever" pos="{_vector(LEVER_PIVOT_M)}">
        <joint name="microwave_lever_joint" type="hinge" axis="0 1 0"
               range="{LEVER_RANGE_RAD[0]} {LEVER_RANGE_RAD[1]}" limited="true"
               damping="0.064" frictionloss="0.02"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        {_group_geoms(LEVER_PARTS, lever_mesh)}
        {_group_collision_geoms(LEVER_PARTS, lever_mesh, dynamic=True)}
        <site name="microwave_lever_grasp_site"
              pos="0 -0.045000000 0" size="0.002" rgba="0 1 0 0"/>
        <site name="microwave_lever_upper_site"
              pos="{_vector(LEVER_UPPER_SITE_AT_RIGHT_M)}" size="0.002"
              rgba="0 1 0 0"/>
      </body>
    </body>"""


def tiramisu_xml() -> str:
    half = _vector(TIRAMISU_HALF_SIZE_M)
    return f"""
    <body name="tiramisu" pos="{_vector(TIRAMISU_INITIAL_CENTER_M)}">
      <freejoint name="tiramisu_free"/>
      <geom name="tiramisu_visual" type="mesh" mesh="microwave_tiramisu"
            rgba="{_rgba("tiramisu")}" contype="0" conaffinity="0"
            group="2" mass="0"/>
      <geom name="tiramisu_collision" type="box" size="{half}"
            mass="{TIRAMISU_MASS_KG}" contype="1" conaffinity="1" condim="6"
            friction="1.2 0.01 0.0001" solref="0.005 1"
            solimp="0.99 0.999 0.001" group="3"
            rgba="0.7 0.5 0.3 0.20"/>
    </body>"""


def scene_xml(
    model_name: str = "microwave_asset_preview",
    pose: MicrowavePose = DEFAULT_POSE,
    *,
    include_tiramisu: bool = True,
) -> str:
    tiramisu = tiramisu_xml() if include_tiramisu else ""
    return f"""
<mujoco model="{model_name}">
  <option timestep="{PHYSICS_TIMESTEP_S}" gravity="0 0 -9.81"
          integrator="implicitfast" cone="elliptic" impratio="10"
          noslip_iterations="{NOSLIP_ITERATIONS}"/>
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
{tiramisu}
  </worldbody>
  <contact>
    <exclude body1="microwave" body2="microwave_drawer"/>
    <exclude body1="microwave" body2="microwave_right_door"/>
    <exclude body1="microwave" body2="microwave_lever"/>
{_robot_surface_release_pairs_xml()}
  </contact>
</mujoco>
"""


def _validate_pose(model: mujoco.MjModel, pose: MicrowavePose) -> None:
    values = {
        "microwave_drawer_joint": pose.drawer_extension_m,
        "microwave_right_door_joint": pose.door_angle_rad,
        "microwave_lever_joint": pose.lever_angle_rad,
    }
    for name, value in values.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        low, high = model.jnt_range[joint]
        if value < low or value > high:
            raise ValueError(f"initial {name} position {value} outside [{low}, {high}]")


def set_initial_joint_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: MicrowavePose,
) -> None:
    """Apply task articulation without changing each joint's CAD reference."""

    _validate_pose(model, pose)
    values = {
        "microwave_drawer_joint": pose.drawer_extension_m,
        "microwave_right_door_joint": pose.door_angle_rad,
        "microwave_lever_joint": pose.lever_angle_rad,
    }
    for name, value in values.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)


def compile_model(
    model_name: str = "microwave_asset_preview",
    pose: MicrowavePose = DEFAULT_POSE,
    *,
    include_tiramisu: bool = True,
) -> mujoco.MjModel:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=ROBOT_XML.parent, delete=False
    ) as file:
        file.write(scene_xml(model_name, pose, include_tiramisu=include_tiramisu))
        path = Path(file.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)
    apply_common_model_config(model)
    for asset_name in ("drawer", "door", "lever_knob"):
        for geom_name in collision_geom_names(asset_name):
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            model.geom_friction[geom, 0] = 1.5
    tiramisu = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tiramisu_collision")
    if tiramisu >= 0:
        model.geom_friction[tiramisu, 0] = 1.2
    _validate_pose(model, pose)
    model.opt.timestep = PHYSICS_TIMESTEP_S
    return model


# Compatibility names retained for the existing S2 expert draft.
RIGHT_DOOR_PIVOT_M = DOOR_PIVOT_M
RIGHT_DOOR_RANGE_RAD = DOOR_RANGE_RAD

__all__ = [
    "ASSEMBLY_BOUNDS_M",
    "COLLISION",
    "COLLISION_PARTS",
    "DOOR_PIVOT_M",
    "DOOR_RANGE_RAD",
    "DRAWER_FLOOR_TOP_LOCAL_Z_M",
    "DRAWER_HANDLE_LOCAL_Y_M",
    "DRAWER_OPENING_CENTER_LOCAL_M",
    "DRAWER_OPENING_HALF_XY_M",
    "DRAWER_RANGE_M",
    "DRAWER_RIM_LOCAL_Z_M",
    "LEVER_PIVOT_M",
    "LEVER_RANGE_RAD",
    "LEVER_UPPER_SITE_AT_RIGHT_M",
    "LEVER_VERTICAL_RAD",
    "MICROWAVE_RELEASE_ASSETS",
    "MICROWAVE_RELEASE_ROBOT_GEOMS",
    "MICROWAVE_ROOT_POSITION_M",
    "TIRAMISU_HALF_SIZE_M",
    "TIRAMISU_INITIAL_CENTER_M",
    "MicrowavePose",
    "assembly_xml",
    "collision_geom_names",
    "compile_model",
    "mesh_assets_xml",
    "scene_xml",
    "set_initial_joint_positions",
]
