"""Shared physical assembly for the DESK_STL boxes and blocks."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import mujoco
import numpy as np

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

if TYPE_CHECKING:
    from collections.abc import Sequence

HERE = Path(__file__).resolve().parent
ROBOT_XML = SO101_MODEL_XML

DESK_PHYSICS_TIMESTEP_S = 0.001
BOX_WALL_M = 0.010
BOX_FLOOR_M = 0.005
BOX_HEIGHT_M = 0.060
# Rx(-pi/2): the cube STL hole (local +Y) faces the table, as on the real blocks.
CUBE_VISUAL_HOLE_DOWN_QUAT = "0.707106781 -0.707106781 0 0"

BOX_SPECS = {
    "large": {
        "file": "box_large.stl",
        "outer_m": np.array([0.300, 0.200, BOX_HEIGHT_M]),
    },
    "medium": {
        "file": "box_medium.stl",
        "outer_m": np.array([0.200, 0.200, BOX_HEIGHT_M]),
    },
    "small": {
        "file": "box_small.stl",
        "outer_m": np.array([0.100, 0.100, BOX_HEIGHT_M]),
    },
}

BLOCK_SPECS = {
    "cube": {
        "file": "cube.stl",
        "extent_m": np.array([0.030, 0.030, 0.030]),
        "mass_kg": 0.030,
    },
    "cuboid": {
        "file": "cuboid.stl",
        "extent_m": np.array([0.030, 0.050, 0.030]),
        "mass_kg": 0.045,
    },
    "l_block": {
        "file": "l_block.stl",
        "extent_m": np.array([0.060, 0.080, 0.030]),
        "mass_kg": 0.060,
    },
}

COLORS = {
    "black": "0.035 0.035 0.035 1",
    "red": "0.90 0.08 0.06 1",
    "yellow": "0.95 0.72 0.04 1",
    "green": "0.08 0.68 0.12 1",
    "blue": "0.06 0.22 0.90 1",
    "gray": "0.55 0.58 0.62 1",
    "white": "0.94 0.94 0.90 1",
}

STATIC_COLLISION = (
    'contype="1" conaffinity="1" condim="3" '
    'friction="1.5 0.005 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" rgba="0.7 0.7 0.7 0.25"'
)
DYNAMIC_COLLISION = (
    'contype="1" conaffinity="1" condim="6" '
    'friction="1 0.05 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" rgba="0.7 0.7 0.7 0.25"'
)

# Stable collision names from the pinned SO101 asset.  Explicit pairs below
# change only gripper-to-container-wall contacts; object grasp contacts retain
# the original six-dimensional friction model used by the training data.
GRIPPER_COLLISION_GEOMS = (
    "fixed_jaw_box1", "fixed_jaw_box2", "fixed_jaw_box3", "fixed_jaw_box4",
    "fixed_jaw_box5", "fixed_jaw_box6", "fixed_jaw_box7",
    "fixed_jaw_sph_tip1", "fixed_jaw_sph_tip2", "fixed_jaw_sph_tip3",
    "fixed_jaw_mesh0", "moving_jaw_box1", "moving_jaw_box2",
    "moving_jaw_box3", "moving_jaw_sph_tip1", "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3", "moving_jaw_mesh0", "moving_jaw_mesh1",
)
BOX_WALL_SUFFIXES = ("left", "right", "front", "back")


@dataclass(frozen=True)
class BoxInstance:
    """One static box placed on the common table."""

    name: str
    kind: str
    center_xy: tuple[float, float]
    color: str
    yaw_rad: float = 0.0
    center_z_m: float = 0.0


@dataclass(frozen=True)
class BlockInstance:
    """One free block placed with its bounding-box center in world coordinates."""

    name: str
    shape: str
    center_m: tuple[float, float, float]
    color: str
    yaw_rad: float = 0.0
    orientation: Literal["flat", "upright"] = "flat"
    quaternion_wxyz: tuple[float, float, float, float] | None = None


def box_opening_m(kind: str) -> np.ndarray:
    """Return the conservative rectangular top opening in XY."""
    outer = BOX_SPECS[kind]["outer_m"][:2]
    return outer - 2.0 * BOX_WALL_M


def box_interior(box: BoxInstance, clearance_m: float = 0.0) -> dict[str, object]:
    """Return the oriented usable opening through the box rim.

    ``center_xy_m`` / ``half_opening_xy_m`` / ``yaw_rad`` are authoritative.
    The world-axis bounds are retained as a diagnostic AABB for callers that
    display the region, but containment code must use the oriented fields.
    """
    half = box_opening_m(box.kind) / 2.0 - clearance_m
    center = np.asarray(box.center_xy, dtype=float)
    c, s = np.cos(box.yaw_rad), np.sin(box.yaw_rad)
    rotation = np.array([[c, -s], [s, c]])
    local_corners = np.array(
        [
            [-half[0], -half[1]],
            [-half[0], half[1]],
            [half[0], half[1]],
            [half[0], -half[1]],
        ]
    )
    world_corners = local_corners @ rotation.T + center
    return {
        "center_xy_m": center.tolist(),
        "half_opening_xy_m": half.tolist(),
        "yaw_rad": float(box.yaw_rad),
        "x_min": float(world_corners[:, 0].min()),
        "x_max": float(world_corners[:, 0].max()),
        "y_min": float(world_corners[:, 1].min()),
        "y_max": float(world_corners[:, 1].max()),
        "bottom_z": box.center_z_m + BOX_FLOOR_M,
        "rim_z": box.center_z_m + BOX_HEIGHT_M,
    }


def _mesh_assets(boxes: Sequence[BoxInstance], blocks: Sequence[BlockInstance]) -> str:
    assets = []
    for kind in sorted({box.kind for box in boxes}):
        path = (HERE / "raw" / BOX_SPECS[kind]["file"]).resolve()
        assets.append(
            f'<mesh name="desk_box_{kind}_visual" file="{path}" '
            'scale="0.001 0.001 0.001"/>'
        )
    for shape in sorted({block.shape for block in blocks}):
        path = (HERE / "raw" / BLOCK_SPECS[shape]["file"]).resolve()
        assets.append(
            f'<mesh name="desk_block_{shape}_visual" file="{path}" '
            'scale="0.001 0.001 0.001"/>'
        )
    return "\n".join(assets)


def _box_xml(box: BoxInstance) -> str:
    spec = BOX_SPECS[box.kind]
    outer = spec["outer_m"]
    x, y = box.center_xy
    half_yaw = box.yaw_rad / 2.0
    quat = f"{np.cos(half_yaw):.9f} 0 0 {np.sin(half_yaw):.9f}"
    visual_pos = (-outer[0] / 2.0, -outer[1] / 2.0, 0.0)
    wall_z = BOX_FLOOR_M + (BOX_HEIGHT_M - BOX_FLOOR_M) / 2.0
    wall_half_z = (BOX_HEIGHT_M - BOX_FLOOR_M) / 2.0
    return f"""
    <body name="{box.name}" pos="{x:.8f} {y:.8f} {box.center_z_m:.8f}" quat="{quat}">
      <geom name="{box.name}_visual" type="mesh" mesh="desk_box_{box.kind}_visual"
            pos="{visual_pos[0]:.8f} {visual_pos[1]:.8f} 0"
            rgba="{COLORS[box.color]}" contype="0" conaffinity="0"
            group="2" mass="0"/>
      <geom name="{box.name}_floor" type="box"
            size="{outer[0] / 2.0:.8f} {outer[1] / 2.0:.8f} {BOX_FLOOR_M / 2.0:.8f}"
            pos="0 0 {BOX_FLOOR_M / 2.0:.8f}" {STATIC_COLLISION}/>
      <geom name="{box.name}_left" type="box"
            size="{BOX_WALL_M / 2.0:.8f} {outer[1] / 2.0:.8f} {wall_half_z:.8f}"
            pos="{-outer[0] / 2.0 + BOX_WALL_M / 2.0:.8f} 0 {wall_z:.8f}"
            {STATIC_COLLISION}/>
      <geom name="{box.name}_right" type="box"
            size="{BOX_WALL_M / 2.0:.8f} {outer[1] / 2.0:.8f} {wall_half_z:.8f}"
            pos="{outer[0] / 2.0 - BOX_WALL_M / 2.0:.8f} 0 {wall_z:.8f}"
            {STATIC_COLLISION}/>
      <geom name="{box.name}_front" type="box"
            size="{(outer[0] - 2.0 * BOX_WALL_M) / 2.0:.8f}
                  {BOX_WALL_M / 2.0:.8f} {wall_half_z:.8f}"
            pos="0 {-outer[1] / 2.0 + BOX_WALL_M / 2.0:.8f} {wall_z:.8f}"
            {STATIC_COLLISION}/>
      <geom name="{box.name}_back" type="box"
            size="{(outer[0] - 2.0 * BOX_WALL_M) / 2.0:.8f}
                  {BOX_WALL_M / 2.0:.8f} {wall_half_z:.8f}"
            pos="0 {outer[1] / 2.0 - BOX_WALL_M / 2.0:.8f} {wall_z:.8f}"
            {STATIC_COLLISION}/>
    </body>"""


def _block_collision_xml(block: BlockInstance) -> str:
    spec = BLOCK_SPECS[block.shape]
    extent = spec["extent_m"]
    if block.shape != "l_block":
        half = extent / 2.0
        return (
            f'<geom name="{block.name}_collision" type="box" '
            f'size="{half[0]:.8f} {half[1]:.8f} {half[2]:.8f}" '
            f'mass="{spec["mass_kg"]:.8f}" {DYNAMIC_COLLISION}/>'
        )

    # Exact 60 x 80 mm L footprint: a 60 x 20 bar plus a 20 x 60 extension.
    piece_mass = spec["mass_kg"] / 2.0
    return f"""
      <geom name="{block.name}_collision_horizontal" type="box"
            size="0.030 0.010 0.015" pos="0 -0.030 0"
            mass="{piece_mass:.8f}" {DYNAMIC_COLLISION}/>
      <geom name="{block.name}_collision_vertical" type="box"
            size="0.010 0.030 0.015" pos="-0.020 0.010 0"
            mass="{piece_mass:.8f}" {DYNAMIC_COLLISION}/>"""


def _block_xml(block: BlockInstance) -> str:
    spec = BLOCK_SPECS[block.shape]
    extent = spec["extent_m"]
    center = block.center_m
    if block.quaternion_wxyz is None:
        half_yaw = block.yaw_rad / 2.0
        quaternion = (np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw))
    else:
        quaternion = block.quaternion_wxyz
    quat = " ".join(f"{value:.9f}" for value in quaternion)
    visual_pos = -extent / 2.0
    visual_quat = ""
    if block.shape == "cube":
        # The collision box is symmetric, so only the visual turns.
        visual_pos = np.array([-extent[0], -extent[1], extent[2]]) / 2.0
        visual_quat = f'quat="{CUBE_VISUAL_HOLE_DOWN_QUAT}" '
    return f"""
    <body name="{block.name}" pos="{center[0]:.8f} {center[1]:.8f} {center[2]:.8f}"
          quat="{quat}">
      <freejoint name="{block.name}_free"/>
      <geom name="{block.name}_visual" type="mesh" mesh="desk_block_{block.shape}_visual"
            pos="{visual_pos[0]:.8f} {visual_pos[1]:.8f} {visual_pos[2]:.8f}"
            {visual_quat}rgba="{COLORS[block.color]}" contype="0" conaffinity="0"
            group="2" mass="0"/>
      {_block_collision_xml(block)}
    </body>"""


def _gripper_box_wall_pairs_xml(boxes: Sequence[BoxInstance]) -> str:
    """Use ordinary tangential friction when a gripper withdraws past a rim."""
    return "\n".join(
        f'    <pair geom1="{gripper}" geom2="{box.name}_{wall}" condim="3" '
        f'friction="{SLIDING_FRICTION} {SLIDING_FRICTION} 0.005 0.0005 0.0005" '
        # The remaining values are the legacy effective values selected by the
        # priority=1 gripper geoms before this pair was introduced.
        'solref="0.01 1" '
        'solimp="0.9 0.95 0.001 0.5 2"/>'
        for box in boxes
        for wall in BOX_WALL_SUFFIXES
        for gripper in GRIPPER_COLLISION_GEOMS
    )


def scene_xml(
    model_name: str,
    boxes: Sequence[BoxInstance],
    blocks: Sequence[BlockInstance],
) -> str:
    """Build a DESK_STL scene on the authoritative common table."""
    assets = _mesh_assets(boxes, blocks)
    world = "\n".join(
        [*(_box_xml(box) for box in boxes), *(_block_xml(b) for b in blocks)]
    )
    contact_pairs = _gripper_box_wall_pairs_xml(boxes)
    return f"""
<mujoco model="{model_name}">
  <option timestep="{DESK_PHYSICS_TIMESTEP_S}" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="10" noslip_iterations="{NOSLIP_ITERATIONS}"/>
  <compiler angle="radian"/>
  <include file="{ROBOT_XML.resolve()}"/>
  <asset>
    {SKYBOX_TEXTURE_XML}
{assets}
  </asset>
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.45 0.45 0.45" specular="0 0 0"/>
    <global offwidth="{CAMERA_WIDTH}" offheight="{CAMERA_HEIGHT}"/>
  </visual>
  <worldbody>
{rig_worldbody_xml()}
{table_geom_xml()}
{world}
  </worldbody>
  <contact>
{contact_pairs}
  </contact>
</mujoco>
"""


def compile_model(
    model_name: str,
    boxes: Sequence[BoxInstance],
    blocks: Sequence[BlockInstance],
) -> mujoco.MjModel:
    """Compile one task scene and apply the shared SO101 configuration."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=ROBOT_XML.parent, delete=False
    ) as file:
        file.write(scene_xml(model_name, boxes, blocks))
        path = Path(file.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)

    apply_common_model_config(model)
    # The included SO101 model declares a 5 ms timestep after this scene's
    # <option>, so enforce the desk task's intended 1 ms physics rate here.
    model.opt.timestep = DESK_PHYSICS_TIMESTEP_S
    return model
