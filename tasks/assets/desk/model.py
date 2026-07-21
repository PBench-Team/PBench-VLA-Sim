"""Shared physical assembly for the DESK_STL boxes and blocks."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from so101_nexus_core import get_so101_simulation_dir

from tasks.common.scene_base import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    SKYBOX_TEXTURE_XML,
    apply_common_model_config,
    common_worldbody_xml,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

HERE = Path(__file__).resolve().parent
ROBOT_XML = get_so101_simulation_dir() / "so101_new_calib.xml"

BOX_WALL_M = 0.010
BOX_FLOOR_M = 0.005
BOX_HEIGHT_M = 0.060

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
    "red": "0.90 0.08 0.06 1",
    "yellow": "0.95 0.72 0.04 1",
    "green": "0.08 0.68 0.12 1",
    "blue": "0.06 0.22 0.90 1",
    "gray": "0.55 0.58 0.62 1",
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


@dataclass(frozen=True)
class BoxInstance:
    """One static box placed on the common table."""

    name: str
    kind: str
    center_xy: tuple[float, float]
    color: str


@dataclass(frozen=True)
class BlockInstance:
    """One free block placed with its bounding-box center in world coordinates."""

    name: str
    shape: str
    center_m: tuple[float, float, float]
    color: str
    yaw_rad: float = 0.0


def box_opening_m(kind: str) -> np.ndarray:
    """Return the conservative rectangular top opening in XY."""
    outer = BOX_SPECS[kind]["outer_m"][:2]
    return outer - 2.0 * BOX_WALL_M


def box_interior(box: BoxInstance, clearance_m: float = 0.0) -> dict[str, float]:
    """Return usable world bounds through the box rim."""
    half = box_opening_m(box.kind) / 2.0 - clearance_m
    center = np.asarray(box.center_xy, dtype=float)
    return {
        "x_min": float(center[0] - half[0]),
        "x_max": float(center[0] + half[0]),
        "y_min": float(center[1] - half[1]),
        "y_max": float(center[1] + half[1]),
        "bottom_z": BOX_FLOOR_M,
        "rim_z": BOX_HEIGHT_M,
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
    visual_pos = (-outer[0] / 2.0, -outer[1] / 2.0, 0.0)
    wall_z = BOX_FLOOR_M + (BOX_HEIGHT_M - BOX_FLOOR_M) / 2.0
    wall_half_z = (BOX_HEIGHT_M - BOX_FLOOR_M) / 2.0
    return f"""
    <body name="{box.name}" pos="{x:.8f} {y:.8f} 0">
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
    half_yaw = block.yaw_rad / 2.0
    quat = f"{np.cos(half_yaw):.9f} 0 0 {np.sin(half_yaw):.9f}"
    visual_pos = -extent / 2.0
    return f"""
    <body name="{block.name}" pos="{center[0]:.8f} {center[1]:.8f} {center[2]:.8f}"
          quat="{quat}">
      <freejoint name="{block.name}_free"/>
      <geom name="{block.name}_visual" type="mesh" mesh="desk_block_{block.shape}_visual"
            pos="{visual_pos[0]:.8f} {visual_pos[1]:.8f} {visual_pos[2]:.8f}"
            rgba="{COLORS[block.color]}" contype="0" conaffinity="0"
            group="2" mass="0"/>
      {_block_collision_xml(block)}
    </body>"""


def scene_xml(
    model_name: str,
    boxes: Sequence[BoxInstance],
    blocks: Sequence[BlockInstance],
) -> str:
    """Build a DESK_STL scene on the authoritative common table."""
    assets = _mesh_assets(boxes, blocks)
    world = "\n".join([*(_box_xml(box) for box in boxes), *(_block_xml(b) for b in blocks)])
    return f"""
<mujoco model="{model_name}">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="10" noslip_iterations="5"/>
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
{common_worldbody_xml()}
{world}
  </worldbody>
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

    gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    model.actuator_forcerange[gripper] = [-2.94, 2.94]
    apply_common_model_config(model)
    return model


def body_aabb(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the world AABB over collision geoms attached to a body."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    lows, highs = [], []
    for geom_id in range(model.ngeom):
        if model.geom_bodyid[geom_id] != body_id or model.geom_contype[geom_id] == 0:
            continue
        center, half = model.geom_aabb[geom_id, :3], model.geom_aabb[geom_id, 3:]
        corners = center + half * np.array(
            [
                [sx, sy, sz]
                for sx in (-1, 1)
                for sy in (-1, 1)
                for sz in (-1, 1)
            ]
        )
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        world = (rotation @ corners.T).T + data.geom_xpos[geom_id]
        lows.append(world.min(axis=0))
        highs.append(world.max(axis=0))
    if not lows:
        raise ValueError(f"body {body_name!r} has no collision geoms")
    return np.min(lows, axis=0), np.max(highs, axis=0)
