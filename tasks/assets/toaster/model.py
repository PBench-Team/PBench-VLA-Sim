"""MuJoCo assembly for the Onshape toaster and bread box."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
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
ROBOT_XML = get_so101_menagerie_model_path()

PHYSICS_TIMESTEP_S = 0.001

TOASTER_HALF_EXTENT_M = np.array([0.090, 0.0675, 0.0555])
TOASTER_CENTER_Z_M = TOASTER_HALF_EXTENT_M[2]
BREAD_CENTERS_M = {
    "left": np.array([-0.042, 0.0, 0.10069]),
    "right": np.array([0.042, 0.0, 0.10069]),
}
BREAD_COLLISION_HALF_M = np.array([0.025, 0.0055, 0.0360])
BREAD_MASS_KG = 0.025

# The handle proxy bottoms on the 16 mm-high base after 26 mm of travel.
# This is the full collision-free CAD assembly stroke, not an arbitrary limit.
SLIDER_RANGE_M = (-0.026, 0.0)
BUTTON_TRAVEL_M = 0.008
ROCKER_RANGE_RAD = (0.0, 0.160)
ROCKER_LEVER_ARM_M = BUTTON_TRAVEL_M / ROCKER_RANGE_RAD[1]

# A z=40 mm cross-section of button_frame.stl puts the two aperture centers at
# x=+/-36 mm. The two button STL files do not share the same x origin, so each
# needs its own translation to center its 38 mm face in the matching 42 mm hole.
BUTTON_WHITE_FRAME_M = np.array([-0.014, -0.0655, 0.040])
BUTTON_BLACK_FRAME_M = np.array([-0.036, -0.0655, 0.040])
ROCKER_PIVOT_M = np.array([0.0, -0.030, 0.040])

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
    """Placement of the toaster and its separate two-compartment bread box."""

    toaster_center_xy_m: tuple[float, float] = (-0.065, 0.290)
    toaster_yaw_rad: float = 0.0
    bread_box_origin_m: tuple[float, float, float] = (0.145, 0.330, 0.005)
    bread_box_yaw_rad: float = 0.0


def _quat_z(yaw_rad: float) -> str:
    half = yaw_rad / 2.0
    return f"{np.cos(half):.9f} 0 0 {np.sin(half):.9f}"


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
    return "\n".join(
        f'<mesh name="toaster_{name}" file="{(RAW / f"{name}.stl").resolve()}"/>'
        for name in names
    )


def _static_shell_collision_xml() -> str:
    """Primitive shell proxy with open bread slots and open button apertures."""
    boxes = (
        ("base", (0.090, 0.0675, 0.008), (0.0, 0.0, 0.008)),
        ("back", (0.085, 0.005, 0.032), (0.0, 0.0625, 0.046)),
        ("left_side_front", (0.005, 0.005, 0.032), (-0.085, -0.0525, 0.046)),
        ("left_side_back", (0.005, 0.025, 0.032), (-0.085, 0.0325, 0.046)),
        ("right_side", (0.005, 0.0575, 0.032), (0.085, 0.0, 0.046)),
        ("front_lower", (0.080, 0.005, 0.006), (0.0, -0.0625, 0.014)),
        ("front_upper", (0.080, 0.005, 0.005), (0.0, -0.0625, 0.077)),
        ("top_front", (0.080, 0.012, 0.005), (0.0, -0.050, 0.102)),
        ("top_back", (0.080, 0.012, 0.005), (0.0, 0.050, 0.102)),
        ("top_left", (0.011, 0.038, 0.005), (-0.079, 0.0, 0.102)),
        ("top_right", (0.011, 0.038, 0.005), (0.079, 0.0, 0.102)),
        ("button_frame_bottom", (0.071, 0.022, 0.0095), (0.0, -0.0423, 0.0175)),
        ("button_frame_top", (0.071, 0.022, 0.0095), (0.0, -0.0423, 0.0625)),
        ("button_frame_left", (0.007, 0.022, 0.013), (-0.064, -0.0423, 0.040)),
        ("button_frame_center", (0.015, 0.022, 0.013), (0.0, -0.0423, 0.040)),
        ("button_frame_right", (0.007, 0.022, 0.013), (0.064, -0.0423, 0.040)),
        ("bread_support_left", (0.026, 0.0067, 0.002), (-0.042, 0.0, 0.065)),
        ("bread_support_right", (0.026, 0.0067, 0.002), (0.042, 0.0, 0.065)),
    )
    return "\n".join(
        (
            f'<geom name="toaster_collision_{name}" type="box" '
            f'size="{size[0]} {size[1]} {size[2]}" '
            f'pos="{pos[0]} {pos[1]} {pos[2]}" {STATIC_COLLISION}/>'
        )
        for name, size, pos in boxes
    )


def _toaster_xml(scene: ToasterScene) -> str:
    x, y = scene.toaster_center_xy_m
    button_z = BUTTON_WHITE_FRAME_M[2]
    pivot = ROCKER_PIVOT_M
    rocker_mesh_offset = -pivot
    return f"""
    <body name="toaster" pos="{x} {y} 0" quat="{_quat_z(scene.toaster_yaw_rad)}">
      <geom name="toaster_base_plate_visual" type="mesh" mesh="toaster_base_plate"
            material="toaster_dark" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_body_visual" type="mesh" mesh="toaster_toaster_body"
            material="toaster_gold" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_top_cover_visual" type="mesh" mesh="toaster_top_cover"
            material="toaster_gray" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_bread_guide_visual" type="mesh" mesh="toaster_bread_slot_guide"
            material="toaster_dark" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_button_frame_visual" type="mesh" mesh="toaster_button_frame"
            material="toaster_gold" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_slider_rail_visual" type="mesh" mesh="toaster_slider_rail"
            material="toaster_blue" contype="0" conaffinity="0" group="2" mass="0"/>
      {_static_shell_collision_xml()}

      <body name="toaster_slider">
        <joint name="toaster_slider_joint" type="slide" axis="0 0 1"
               range="{SLIDER_RANGE_M[0]} {SLIDER_RANGE_M[1]}" limited="true"
               damping="0.3" frictionloss="0.5"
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
            pos="{BUTTON_WHITE_FRAME_M[0]} {BUTTON_WHITE_FRAME_M[1]} {button_z}">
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
            pos="{BUTTON_BLACK_FRAME_M[0]} {BUTTON_BLACK_FRAME_M[1] + BUTTON_TRAVEL_M} {button_z}">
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
              pos="{rocker_mesh_offset[0]} {rocker_mesh_offset[1]} {rocker_mesh_offset[2]}"
              material="toaster_rocker" contype="0" conaffinity="0" group="2" mass="0"/>
        <inertial pos="0 0 0" mass="0.008" diaginertia="0.000002 0.000002 0.000004"/>
        <site name="toaster_rocker_pivot" pos="0 0 0" size="0.002"
              rgba="0.2 0.2 0.2 1"/>
      </body>
    </body>"""


def _bread_xml(scene: ToasterScene, side: str) -> str:
    center = BREAD_CENTERS_M[side]
    yaw = scene.toaster_yaw_rad
    rotation = np.array(
        [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]], dtype=float
    )
    world_xy = np.asarray(scene.toaster_center_xy_m) + rotation @ center[:2]
    mesh_offset = -center
    half = BREAD_COLLISION_HALF_M
    return f"""
    <body name="toaster_bread_{side}"
          pos="{world_xy[0]} {world_xy[1]} {center[2]}" quat="{_quat_z(yaw)}">
      <freejoint name="toaster_bread_{side}_free"/>
      <geom name="toaster_bread_{side}_visual" type="mesh" mesh="toaster_bread_{side}"
            pos="{mesh_offset[0]} {mesh_offset[1]} {mesh_offset[2]}"
            material="toaster_bread" contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_bread_{side}_collision" type="box"
            size="{half[0]} {half[1]} {half[2]}" pos="0 0 0.00231"
            mass="{BREAD_MASS_KG}"
            {DYNAMIC_COLLISION}/>
    </body>"""


def _bread_box_collision_xml() -> str:
    boxes = (
        ("floor", (0.050, 0.043, 0.002), (0.003, -0.040, -0.003)),
        ("left", (0.002, 0.043, 0.029), (-0.045, -0.040, 0.024)),
        ("right", (0.002, 0.043, 0.029), (0.051, -0.040, 0.024)),
        ("front", (0.050, 0.002, 0.029), (0.003, -0.081, 0.024)),
        ("back", (0.050, 0.002, 0.029), (0.003, 0.001, 0.024)),
        ("divider", (0.002, 0.039, 0.025), (0.003, -0.040, 0.024)),
    )
    return "\n".join(
        (
            f'<geom name="toaster_bread_box_{name}_collision" type="box" '
            f'size="{size[0]} {size[1]} {size[2]}" '
            f'pos="{pos[0]} {pos[1]} {pos[2]}" {STATIC_COLLISION}/>'
        )
        for name, size, pos in boxes
    )


def _bread_box_xml(scene: ToasterScene) -> str:
    origin = scene.bread_box_origin_m
    return f"""
    <body name="toaster_bread_box" pos="{origin[0]} {origin[1]} {origin[2]}"
          quat="{_quat_z(scene.bread_box_yaw_rad)}">
      <geom name="toaster_bread_box_part_1_visual" type="mesh"
            mesh="toaster_bread_box_part_1" material="toaster_box_gray"
            contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="toaster_bread_box_part_2_visual" type="mesh"
            mesh="toaster_bread_box_part_2" material="toaster_box_gray"
            contype="0" conaffinity="0" group="2" mass="0"/>
      {_bread_box_collision_xml()}
    </body>"""


def scene_xml(model_name: str, scene: ToasterScene) -> str:
    return f"""
<mujoco model="{model_name}">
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
    model.opt.timestep = PHYSICS_TIMESTEP_S
    return model


__all__ = [
    "BREAD_CENTERS_M",
    "BUTTON_TRAVEL_M",
    "ROCKER_RANGE_RAD",
    "SLIDER_RANGE_M",
    "ToasterScene",
    "compile_model",
    "scene_xml",
]
