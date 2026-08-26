"""MuJoCo assembly for the Onshape toaster and bread box."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from so101_nexus_core import get_so101_menagerie_model_path

from tasks.common.scene_base import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    ROBOT_JOINT_NAMES,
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
MUJOCO_ARENA_MEMORY = "32M"
# The first five joints keep the values Menagerie resolves.  Raising them to
# kv 4.0 / damping 2.0 does cut the replay tremor by a third (joint-acceleration
# RMS 48.5 -> 32.1) but drops S2 from 34/40 to 18/40: every clip's millimetre
# calibration was scanned against this plant, so changing it invalidates them.
# Evidence: artifacts/tasks/toaster/202608261620_real_retarget/FINDINGS.md 8.
ARM_ACTUATOR_KV = 2.731
ARM_JOINT_DAMPING = 0.60

BREAD_CENTERS_M = {
    "left": (-0.042, 0.0, 0.13069),
    "right": (0.042, 0.0, 0.13069),
}
BREAD_COLLISION_HALF_M = (0.025, 0.0055, 0.0360)
BREAD_COLLISION_HALF_X_M, BREAD_COLLISION_HALF_Y_M, BREAD_COLLISION_HALF_Z_M = (
    BREAD_COLLISION_HALF_M
)
BREAD_COLLISION_LOCAL_Z_M = 0.00231
BREAD_MASS_KG = 0.025
BREAD_TILT_ANGLE_RAD = float(np.deg2rad(20.0))
TOASTER_SLOT_FLOOR_TOP_Z_M = 0.097
# Seat the pickup pose against the generated slot guide with its top leaning
# toward the robot (local -Y for the toaster).
TOASTER_TILTED_Y_OFFSET_M = -0.012
TOASTER_TILTED_Z_OFFSET_M = -0.0005
TILTED_TOASTER_BREAD_Z_M = TOASTER_SLOT_FLOOR_TOP_Z_M + TOASTER_TILTED_Z_OFFSET_M + (
    np.sin(BREAD_TILT_ANGLE_RAD) * BREAD_COLLISION_HALF_Y_M
    + np.cos(BREAD_TILT_ANGLE_RAD)
    * (BREAD_COLLISION_HALF_Z_M - BREAD_COLLISION_LOCAL_Z_M)
)
BREAD_BOX_PARTS = {
    "left": ("bread_box_part_1", 0.0205, 0.0265),
    "right": ("bread_box_part_2", -0.0280395, 0.0249605),
}
# The two bread-box meshes share one CAD frame.  Their outer X bounds are
# [-47, 6] mm and [3.079, 53] mm, so the 2.921 mm overlap is the designed
# interlock rather than a gap to remove.  Keep their CAD-relative centers under
# one assembly body; the legacy left/right child names remain semantic handles.
BREAD_BOX_ASSEMBLY_SOURCE_CENTER_X_M = 0.003
BREAD_BOX_PART_LOCAL_CENTER_X_M = {
    side: -mesh_offset_x - BREAD_BOX_ASSEMBLY_SOURCE_CENTER_X_M
    for side, (_mesh_name, mesh_offset_x, _half_width) in BREAD_BOX_PARTS.items()
}
TOASTER_STATIC_COLLISION_ASSETS = (
    "base_plate",
    "toaster_body",
    "top_cover",
    "bread_slot_guide",
    "button_frame",
    "slider_rail",
)
TOASTER_SLOT_COLLISION_ASSETS = (
    "toaster_body",
    "top_cover",
    "bread_slot_guide",
)
TOASTER_UPPER_ASSEMBLY_OFFSET_Z_M = 0.030
BREAD_BOX_OPENING_HALF_Y_M = 0.039
BREAD_BOX_FLOOR_TOP_LOCAL_Z_M = -0.001
BREAD_BOX_RIM_LOCAL_Z_M = 0.053

# Full collision-free CAD stroke.
SLIDER_RANGE_M = (-0.026, 0.0)
BUTTON_TRAVEL_M = 0.008
ROCKER_RANGE_RAD = (0.0, 0.160)
ROCKER_LEVER_ARM_M = BUTTON_TRAVEL_M / ROCKER_RANGE_RAD[1]

# A z=40 mm cross-section of button_frame.stl puts the two aperture centers at
# x=+/-36 mm. The two button STL files do not share the same x origin, so each
# needs its own translation to center its 38 mm face in the matching 42 mm hole.
BUTTON_WHITE_FRAME_M = (-0.014, -0.0655, 0.070)
BUTTON_BLACK_FRAME_M = (-0.036, -0.0655, 0.070)
ROCKER_PIVOT_M = (0.0, -0.030, 0.070)

STATIC_COLLISION = (
    'contype="1" conaffinity="1" condim="3" '
    'friction="1.2 0.005 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" rgba="0.7 0.7 0.7 0.20"'
)
DYNAMIC_COLLISION = (
    'contype="1" conaffinity="1" condim="6" '
    'friction="1 0.01 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" rgba="0.7 0.7 0.7 0.20"'
)


@dataclass(frozen=True)
class ToasterScene:
    """Placement of the toaster and the connected two-part bread-box assembly."""

    toaster_center_xy_m: tuple[float, float] = (0.124, 0.331)
    toaster_yaw_rad: float = 0.0
    bread_box_center_m: tuple[float, float, float] = (-0.116, 0.270, 0.005)
    bread_box_yaw_rad: float = float(np.pi / 2.0)

    def _bread_box_part_center_m(self, side: str) -> tuple[float, float, float]:
        local_x = BREAD_BOX_PART_LOCAL_CENTER_X_M[side]
        cosine = float(np.cos(self.bread_box_yaw_rad))
        sine = float(np.sin(self.bread_box_yaw_rad))
        return (
            self.bread_box_center_m[0] + cosine * local_x,
            self.bread_box_center_m[1] + sine * local_x,
            self.bread_box_center_m[2],
        )

    @property
    def bread_box_left_center_m(self) -> tuple[float, float, float]:
        return self._bread_box_part_center_m("left")

    @property
    def bread_box_right_center_m(self) -> tuple[float, float, float]:
        return self._bread_box_part_center_m("right")


def _quat_z(yaw_rad: float) -> str:
    half = yaw_rad / 2.0
    return f"{np.cos(half):.9f} 0 0 {np.sin(half):.9f}"


def toaster_slot_center_m(
    scene: ToasterScene, side: str
) -> tuple[float, float, float]:
    """Return one bread-slot center in world coordinates."""

    center = BREAD_CENTERS_M[side]
    yaw = scene.toaster_yaw_rad
    cosine = float(np.cos(yaw))
    sine = float(np.sin(yaw))
    return (
        scene.toaster_center_xy_m[0] + cosine * center[0] - sine * center[1],
        scene.toaster_center_xy_m[1] + sine * center[0] + cosine * center[1],
        center[2],
    )


def toaster_initial_bread_pose(
    scene: ToasterScene, side: str
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return the supported 20-degree pickup pose for a bread slice in a slot."""

    slot_center = toaster_slot_center_m(scene, side)
    yaw = scene.toaster_yaw_rad
    cosine = float(np.cos(yaw))
    sine = float(np.sin(yaw))
    position = (
        slot_center[0] - sine * TOASTER_TILTED_Y_OFFSET_M,
        slot_center[1] + cosine * TOASTER_TILTED_Y_OFFSET_M,
        float(TILTED_TOASTER_BREAD_Z_M),
    )
    yaw_half = yaw / 2.0
    tilt_half = BREAD_TILT_ANGLE_RAD / 2.0
    yaw_cosine = float(np.cos(yaw_half))
    yaw_sine = float(np.sin(yaw_half))
    tilt_cosine = float(np.cos(tilt_half))
    tilt_sine = float(np.sin(tilt_half))
    quaternion = (
        yaw_cosine * tilt_cosine,
        yaw_cosine * tilt_sine,
        yaw_sine * tilt_sine,
        yaw_sine * tilt_cosine,
    )
    return position, quaternion


def _collision_assets() -> dict[str, dict]:
    manifest = json.loads((COLLISION / "manifest.json").read_text(encoding="utf-8"))
    return {asset["name"]: asset for asset in manifest["assets"]}


COLLISION_ASSETS = _collision_assets()


def bread_box_collision_geom_names(side: str) -> tuple[str, ...]:
    mesh_name = BREAD_BOX_PARTS[side][0]
    count = int(COLLISION_ASSETS[mesh_name]["part_count"])
    return tuple(
        f"toaster_bread_box_{side}_part_{index:03d}_collision"
        for index in range(count)
    )


def toaster_static_collision_geom_names(asset_name: str | None = None) -> tuple[str, ...]:
    """Return generated collision geom names for the static toaster CAD."""

    assets = TOASTER_STATIC_COLLISION_ASSETS if asset_name is None else (asset_name,)
    if any(name not in TOASTER_STATIC_COLLISION_ASSETS for name in assets):
        raise ValueError(f"unsupported static toaster collision asset {asset_name!r}")
    return tuple(
        f"toaster_{name}_part_{index:03d}_collision"
        for name in assets
        for index in range(int(COLLISION_ASSETS[name]["part_count"]))
    )


def toaster_slot_collision_geom_names(side: str) -> tuple[str, ...]:
    """Return generated shell parts whose source bounds overlap one bread slot."""

    if side not in BREAD_CENTERS_M:
        raise ValueError(f"unsupported toaster slot side {side!r}")
    center_x = BREAD_CENTERS_M[side][0]
    low_x, high_x = center_x - 0.030, center_x + 0.030
    return tuple(
        f"toaster_{asset_name}_part_{index:03d}_collision"
        for asset_name in TOASTER_SLOT_COLLISION_ASSETS
        for index, part in enumerate(COLLISION_ASSETS[asset_name]["parts"])
        if float(part["bounds_m"][1][0]) >= low_x
        and float(part["bounds_m"][0][0]) <= high_x
    )


def _mesh_assets_xml() -> str:
    names = (
        "base_plate",
        "bread_box_part_1",
        "bread_box_part_2",
        "bread_left",
        "bread_right",
        "bread_slot_guide",
        "button_frame",
        "button_left",
        "button_right",
        "interlock_rocker_left_pressed",
        "slider_handle",
        "slider_rail",
        "slider_shoe",
        "toaster_body",
        "top_cover",
    )
    visual_assets = "\n".join(
        f'<mesh name="toaster_{name}" file="{(RAW / f"{name}.stl").resolve()}"/>'
        for name in names
    )
    collision_assets = "\n".join(
        f'<mesh name="toaster_collision_{asset_name}_{index:03d}" '
        f'file="{(COLLISION / part["file"]).resolve()}"/>'
        for asset_name, asset in COLLISION_ASSETS.items()
        for index, part in enumerate(asset["parts"])
    )
    return f"{visual_assets}\n{collision_assets}"


def _generated_static_collision_xml() -> str:
    geoms = []
    for asset_name in TOASTER_STATIC_COLLISION_ASSETS:
        offset_z = (
            0.0
            if asset_name == "base_plate"
            else TOASTER_UPPER_ASSEMBLY_OFFSET_Z_M
        )
        for index, geom_name in enumerate(
            toaster_static_collision_geom_names(asset_name)
        ):
            geoms.append(
                f'<geom name="{geom_name}" type="mesh" '
                f'mesh="toaster_collision_{asset_name}_{index:03d}" '
                f'pos="0 0 {offset_z}" mass="0" {STATIC_COLLISION}/>'
            )
    return "\n".join(geoms)


def _toaster_xml(scene: ToasterScene) -> str:
    x, y = scene.toaster_center_xy_m
    pivot = ROCKER_PIVOT_M
    return f"""
    <body name="toaster" pos="{x} {y} 0" quat="{_quat_z(scene.toaster_yaw_rad)}">
      <geom name="toaster_base_plate_visual" type="mesh" mesh="toaster_base_plate"
            material="toaster_dark" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_body_visual" type="mesh" mesh="toaster_toaster_body"
            pos="0 0 0.03"
            material="toaster_gold" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_top_cover_visual" type="mesh" mesh="toaster_top_cover"
            pos="0 0 0.03"
            material="toaster_gray" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_bread_guide_visual" type="mesh" mesh="toaster_bread_slot_guide"
            pos="0 0 0.03"
            material="toaster_dark" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_button_frame_visual" type="mesh" mesh="toaster_button_frame"
            pos="0 0 0.03"
            material="toaster_gold" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_slider_rail_visual" type="mesh" mesh="toaster_slider_rail"
            pos="0 0 0.03"
            material="toaster_blue" contype="0" conaffinity="0" group="2" mass="0"/>
      {_generated_static_collision_xml()}
      <site name="toaster_bread_slot_left_reference" type="box"
            size="0.026 0.0067 0.002" pos="-0.042 0 0.095" rgba="0 0 0 0"/>
      <site name="toaster_bread_slot_right_reference" type="box"
            size="0.026 0.0067 0.002" pos="0.042 0 0.095" rgba="0 0 0 0"/>

      <body name="toaster_slider" pos="0 0 0.03">
        <joint name="toaster_slider_joint" type="slide" axis="0 0 1"
               range="{SLIDER_RANGE_M[0]} {SLIDER_RANGE_M[1]}" limited="true"
               damping="0.3" frictionloss="0.8"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        <geom name="toaster_slider_handle_visual" type="mesh" mesh="toaster_slider_handle"
              material="toaster_blue" contype="0" conaffinity="0" group="2" mass="0"/>
        <geom name="toaster_slider_shoe_visual" type="mesh" mesh="toaster_slider_shoe"
              material="toaster_blue" contype="0" conaffinity="0" group="2" mass="0"/>
        <geom name="toaster_slider_handle_collision" type="box"
              size="0.018 0.027 0.011" pos="-0.105 -0.020 0.053"
              mass="0.025" {DYNAMIC_COLLISION}/>
        <geom name="toaster_slider_shoe_collision" type="box"
              size="0.002 0.013 0.014" pos="-0.0847 -0.020 0.053"
              mass="0.005" contype="0" conaffinity="0" group="3"/>
      </body>

      <body name="toaster_left_button"
            pos="{BUTTON_WHITE_FRAME_M[0]} {BUTTON_WHITE_FRAME_M[1]} {BUTTON_WHITE_FRAME_M[2]}">
        <joint name="toaster_left_button_joint" type="slide" axis="0 1 0"
               range="0 {BUTTON_TRAVEL_M}" limited="true"
               damping="0.03" frictionloss="0.02"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        <geom name="toaster_left_button_visual" type="mesh" mesh="toaster_button_left"
              material="toaster_white" contype="0" conaffinity="0" group="2" mass="0"/>
        <geom name="toaster_left_button_collision" type="box"
              size="0.018 0.008 0.0125" pos="0.050 -0.002 0"
              mass="0.020" {DYNAMIC_COLLISION}/>
      </body>

      <body name="toaster_right_button"
            pos="{BUTTON_BLACK_FRAME_M[0]} {BUTTON_BLACK_FRAME_M[1] + BUTTON_TRAVEL_M} {BUTTON_BLACK_FRAME_M[2]}">
        <joint name="toaster_right_button_joint" type="slide" axis="0 -1 0"
               range="0 {BUTTON_TRAVEL_M}" limited="true"
               damping="0.03" frictionloss="0.02"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        <geom name="toaster_right_button_visual" type="mesh" mesh="toaster_button_right"
              material="toaster_black" contype="0" conaffinity="0" group="2" mass="0"/>
        <geom name="toaster_right_button_collision" type="box"
              size="0.018 0.008 0.0125" pos="0 -0.002 0"
              mass="0.020" {DYNAMIC_COLLISION}/>
      </body>

      <body name="toaster_interlock_rocker"
            pos="{pivot[0]} {pivot[1]} {pivot[2]}">
        <joint name="toaster_interlock_rocker_joint" type="hinge" axis="0 0 1"
               range="{ROCKER_RANGE_RAD[0]} {ROCKER_RANGE_RAD[1]}" limited="true"
               damping="0.002" frictionloss="0.002"
               solreflimit="0.001 1" solimplimit="0.9999 0.99999 0.001"/>
        <geom name="toaster_interlock_rocker_visual" type="mesh"
              mesh="toaster_interlock_rocker_left_pressed"
              pos="0 0.03 -0.04"
              material="toaster_rocker" contype="0" conaffinity="0" group="2" mass="0"/>
        <inertial pos="0 0 0" mass="0.008" diaginertia="0.000002 0.000002 0.000004"/>
        <site name="toaster_rocker_pivot" pos="0 0 0" size="0.002"
              rgba="0.2 0.2 0.2 1"/>
      </body>
    </body>"""


def _bread_xml(scene: ToasterScene, side: str) -> str:
    center = BREAD_CENTERS_M[side]
    world_center, quaternion = toaster_initial_bread_pose(scene, side)
    half = BREAD_COLLISION_HALF_M
    return f"""
    <body name="toaster_bread_{side}"
          pos="{world_center[0]} {world_center[1]} {world_center[2]}"
          quat="{quaternion[0]} {quaternion[1]} {quaternion[2]} {quaternion[3]}">
      <freejoint name="toaster_bread_{side}_free"/>
      <geom name="toaster_bread_{side}_visual" type="mesh" mesh="toaster_bread_{side}"
            pos="{-center[0]} 0 -0.10069"
            material="toaster_bread" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_bread_{side}_collision" type="box"
            size="{half[0]} {half[1]} {half[2]}" pos="0 0 {BREAD_COLLISION_LOCAL_Z_M}"
            mass="{BREAD_MASS_KG}"
            {DYNAMIC_COLLISION}/>
    </body>"""


def _bread_box_collision_xml(side: str, mesh_offset_x: float) -> str:
    mesh_name = BREAD_BOX_PARTS[side][0]
    return "\n".join(
        f'<geom name="{geom_name}" type="mesh" '
        f'mesh="toaster_collision_{mesh_name}_{index:03d}" '
        f'pos="{mesh_offset_x} 0.04 0" mass="0" {STATIC_COLLISION}/>'
        for index, geom_name in enumerate(bread_box_collision_geom_names(side))
    )


def _bread_box_part_xml(side: str) -> str:
    mesh_name, mesh_offset_x, _half_width = BREAD_BOX_PARTS[side]
    local_center_x = BREAD_BOX_PART_LOCAL_CENTER_X_M[side]
    return f"""
    <body name="toaster_bread_box_{side}"
          pos="{local_center_x} 0 0">
      <geom name="toaster_bread_box_{side}_visual" type="mesh"
            mesh="toaster_{mesh_name}"
            pos="{mesh_offset_x} 0.04 0"
            material="toaster_box_gray"
            contype="0" conaffinity="0" group="2" mass="0"/>
      {_bread_box_collision_xml(side, mesh_offset_x)}
    </body>"""


def _bread_box_xml(scene: ToasterScene) -> str:
    center = scene.bread_box_center_m
    return f"""
    <body name="toaster_bread_box_assembly"
          pos="{center[0]} {center[1]} {center[2]}"
          quat="{_quat_z(scene.bread_box_yaw_rad)}">
      {_bread_box_part_xml("left")}
      {_bread_box_part_xml("right")}
    </body>"""


def scene_xml(model_name: str, scene: ToasterScene) -> str:
    return f"""
<mujoco model="{model_name}">
  <size memory="{MUJOCO_ARENA_MEMORY}"/>
  <option timestep="{PHYSICS_TIMESTEP_S}" gravity="0 0 -9.81"
          integrator="implicitfast" cone="elliptic" impratio="10"
          noslip_iterations="5"/>
  <compiler angle="radian"/>
  <include file="{ROBOT_XML.resolve()}"/>
  <asset>
    {SKYBOX_TEXTURE_XML}
    {_mesh_assets_xml()}
    <material name="toaster_gold" rgba="0.82 0.57 0.10 1"/>
    <material name="toaster_gray" rgba="0.42 0.46 0.49 1"/>
    <material name="toaster_dark" rgba="0.08 0.09 0.10 1"/>
    <material name="toaster_blue" rgba="0.02 0.22 0.62 1"/>
    <material name="toaster_black" rgba="0.015 0.015 0.015 1"/>
    <material name="toaster_white" rgba="0.85 0.85 0.82 1"/>
    <material name="toaster_rocker" rgba="0.55 0.57 0.60 1"/>
    <material name="toaster_bread" rgba="0.92 0.67 0.15 1"/>
    <material name="toaster_box_gray" rgba="0.32 0.35 0.38 1"/>
  </asset>
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.45 0.45 0.45" specular="0 0 0"/>
    <global offwidth="{CAMERA_WIDTH}" offheight="{CAMERA_HEIGHT}"/>
  </visual>
  <worldbody>
{rig_worldbody_xml()}
{table_geom_xml()}
{_toaster_xml(scene)}
{_bread_xml(scene, "left")}
{_bread_xml(scene, "right")}
{_bread_box_xml(scene)}
  </worldbody>
  <contact>
    <exclude body1="toaster" body2="toaster_slider"/>
    <exclude body1="toaster" body2="toaster_left_button"/>
    <exclude body1="toaster" body2="toaster_right_button"/>
  </contact>
  <equality>
    <joint name="toaster_left_button_rocker_coupling"
           joint1="toaster_left_button_joint"
           joint2="toaster_interlock_rocker_joint"
           polycoef="0 {ROCKER_LEVER_ARM_M} 0 0 0"
           solref="0.001 1" solimp="0.9999 0.99999 0.001"/>
    <joint name="toaster_right_button_rocker_coupling"
           joint1="toaster_right_button_joint"
           joint2="toaster_interlock_rocker_joint"
           polycoef="0 {ROCKER_LEVER_ARM_M} 0 0 0"
           solref="0.001 1" solimp="0.9999 0.99999 0.001"/>
  </equality>
</mujoco>
"""


def _apply_arm_damping(model: mujoco.MjModel) -> None:
    """Raise the first five joints' damping and actuator kv above Menagerie's."""

    for name in ROBOT_JOINT_NAMES[:5]:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if joint < 0 or actuator < 0:
            raise ValueError(f"model is missing arm joint {name!r}")
        model.dof_damping[model.jnt_dofadr[joint]] = ARM_JOINT_DAMPING
        model.actuator_biasprm[actuator, 2] = -ARM_ACTUATOR_KV


def compile_model(model_name: str, scene: ToasterScene) -> mujoco.MjModel:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=ROBOT_XML.parent, delete=False
    ) as file:
        file.write(scene_xml(model_name, scene))
        path = Path(file.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)
    apply_common_model_config(model)
    _apply_arm_damping(model)
    model.opt.timestep = PHYSICS_TIMESTEP_S
    return model


__all__ = [
    "ARM_ACTUATOR_KV",
    "ARM_JOINT_DAMPING",
    "BREAD_CENTERS_M",
    "BREAD_COLLISION_HALF_X_M",
    "BREAD_COLLISION_HALF_Y_M",
    "BREAD_COLLISION_HALF_Z_M",
    "BREAD_COLLISION_LOCAL_Z_M",
    "BREAD_TILT_ANGLE_RAD",
    "BREAD_BOX_FLOOR_TOP_LOCAL_Z_M",
    "BREAD_BOX_OPENING_HALF_Y_M",
    "BREAD_BOX_PART_LOCAL_CENTER_X_M",
    "BREAD_BOX_PARTS",
    "BREAD_BOX_RIM_LOCAL_Z_M",
    "BUTTON_TRAVEL_M",
    "ROCKER_RANGE_RAD",
    "SLIDER_RANGE_M",
    "TOASTER_STATIC_COLLISION_ASSETS",
    "TOASTER_SLOT_COLLISION_ASSETS",
    "TOASTER_UPPER_ASSEMBLY_OFFSET_Z_M",
    "TILTED_TOASTER_BREAD_Z_M",
    "TOASTER_SLOT_FLOOR_TOP_Z_M",
    "TOASTER_TILTED_Y_OFFSET_M",
    "TOASTER_TILTED_Z_OFFSET_M",
    "ToasterScene",
    "bread_box_collision_geom_names",
    "toaster_slot_collision_geom_names",
    "toaster_static_collision_geom_names",
    "compile_model",
    "scene_xml",
    "toaster_initial_bread_pose",
    "toaster_slot_center_m",
]
