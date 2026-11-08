"""MuJoCo assembly for the tic-tac-toe board and cube pieces."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from tasks.assets.desk.model import CUBE_VISUAL_HOLE_DOWN_QUAT
from tasks.common.robot_asset import SO101_MODEL_XML
from tasks.common.scene_base import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    NOSLIP_ITERATIONS,
    SKYBOX_TEXTURE_XML,
    apply_common_model_config,
    rig_worldbody_xml,
    table_geom_xml,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

HERE = Path(__file__).resolve().parent
ROBOT_XML = SO101_MODEL_XML
BOARD_MESH = (HERE / "raw" / "tic_tac_toe_board.stl").resolve()
CUBE_MESH = (HERE.parent / "desk" / "raw" / "cube.stl").resolve()

PHYSICS_TIMESTEP_S = 0.001
BOARD_EXTENT_M = 0.200
BOARD_FLOOR_M = 0.005
BOARD_WALL_HEIGHT_M = 0.018
OUTER_WALL_M = 0.0035
DIVIDER_WALL_M = 0.0035
DIVIDER_CENTER_M = 0.03275
CELL_INNER_HALF_M = 0.031
CUBE_EXTENT_M = 0.030
CUBE_HALF_M = CUBE_EXTENT_M / 2.0
CUBE_MASS_KG = 0.030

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

COLORS = {
    "board": "0.52 0.55 0.58 1",
    "black": "0.035 0.035 0.035 1",
    "white": "0.94 0.94 0.90 1",
}


@dataclass(frozen=True)
class BoardInstance:
    center_xy: tuple[float, float]
    yaw_rad: float = 0.0
    center_z_m: float = 0.0


@dataclass(frozen=True)
class PieceInstance:
    name: str
    side: str
    center_m: tuple[float, float, float]
    yaw_rad: float = 0.0
    initial_cell: int | None = None
    quaternion_wxyz: tuple[float, float, float, float] | None = None


def _board_xml(board: BoardInstance) -> str:
    x, y = board.center_xy
    half_yaw = board.yaw_rad / 2.0
    quat = f"{np.cos(half_yaw):.9f} 0 0 {np.sin(half_yaw):.9f}"
    wall_half_z = (BOARD_WALL_HEIGHT_M - BOARD_FLOOR_M) / 2.0
    wall_z = BOARD_FLOOR_M + wall_half_z
    outer_center = BOARD_EXTENT_M / 2.0 - OUTER_WALL_M / 2.0
    outer_inner_span = BOARD_EXTENT_M - 2.0 * OUTER_WALL_M
    walls = [
        (
            "left",
            (OUTER_WALL_M / 2.0, BOARD_EXTENT_M / 2.0, wall_half_z),
            (-outer_center, 0.0, wall_z),
        ),
        (
            "right",
            (OUTER_WALL_M / 2.0, BOARD_EXTENT_M / 2.0, wall_half_z),
            (outer_center, 0.0, wall_z),
        ),
        (
            "near",
            (outer_inner_span / 2.0, OUTER_WALL_M / 2.0, wall_half_z),
            (0.0, -outer_center, wall_z),
        ),
        (
            "far",
            (outer_inner_span / 2.0, OUTER_WALL_M / 2.0, wall_half_z),
            (0.0, outer_center, wall_z),
        ),
    ]
    for index, center in enumerate((-DIVIDER_CENTER_M, DIVIDER_CENTER_M)):
        walls.append(
            (
                f"column_{index}",
                (DIVIDER_WALL_M / 2.0, outer_inner_span / 2.0, wall_half_z),
                (center, 0.0, wall_z),
            )
        )
        walls.append(
            (
                f"row_{index}",
                (outer_inner_span / 2.0, DIVIDER_WALL_M / 2.0, wall_half_z),
                (0.0, center, wall_z),
            )
        )
    wall_xml = "\n".join(
        (
            f'<geom name="board_{name}" type="box" '
            f'size="{size[0]:.8f} {size[1]:.8f} {size[2]:.8f}" '
            f'pos="{pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}" '
            f"{STATIC_COLLISION}/>"
        )
        for name, size, pos in walls
    )
    return f"""
    <body name="board" pos="{x:.8f} {y:.8f} {board.center_z_m:.8f}" quat="{quat}">
      <geom name="board_visual" type="mesh" mesh="tic_tac_toe_board_visual"
            pos="0 0 -0.015" rgba="{COLORS["board"]}"
            contype="0" conaffinity="0" group="2" mass="0"/>
      <geom name="board_floor" type="box"
            size="{BOARD_EXTENT_M / 2.0:.8f} {BOARD_EXTENT_M / 2.0:.8f}
                  {BOARD_FLOOR_M / 2.0:.8f}"
            pos="0 0 {BOARD_FLOOR_M / 2.0:.8f}" {STATIC_COLLISION}/>
{wall_xml}
    </body>"""


def _piece_xml(piece: PieceInstance) -> str:
    if piece.side not in {"black", "white"}:
        raise ValueError(f"unsupported piece side {piece.side!r}")
    center = piece.center_m
    if piece.quaternion_wxyz is None:
        half_yaw = piece.yaw_rad / 2.0
        quaternion = (np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw))
    else:
        quaternion = piece.quaternion_wxyz
    quat = " ".join(f"{value:.9f}" for value in quaternion)
    return f"""
    <body name="{piece.name}"
          pos="{center[0]:.8f} {center[1]:.8f} {center[2]:.8f}"
          quat="{quat}">
      <freejoint name="{piece.name}_free"/>
      <geom name="{piece.name}_visual" type="mesh" mesh="tic_tac_toe_cube_visual"
            pos="{-CUBE_HALF_M:.8f} {-CUBE_HALF_M:.8f} {CUBE_HALF_M:.8f}"
            quat="{CUBE_VISUAL_HOLE_DOWN_QUAT}"
            rgba="{COLORS[piece.side]}" contype="0" conaffinity="0"
            group="2" mass="0"/>
      <geom name="{piece.name}_collision" type="box"
            size="{CUBE_HALF_M:.8f} {CUBE_HALF_M:.8f} {CUBE_HALF_M:.8f}"
            mass="{CUBE_MASS_KG:.8f}" {DYNAMIC_COLLISION}/>
    </body>"""


def scene_xml(
    model_name: str,
    board: BoardInstance,
    pieces: Sequence[PieceInstance],
) -> str:
    world = "\n".join([_board_xml(board), *(_piece_xml(piece) for piece in pieces)])
    return f"""
<mujoco model="{model_name}">
  <option timestep="{PHYSICS_TIMESTEP_S}" gravity="0 0 -9.81"
          integrator="implicitfast" cone="elliptic" impratio="10"
          noslip_iterations="{NOSLIP_ITERATIONS}"/>
  <compiler angle="radian"/>
  <include file="{ROBOT_XML.resolve()}"/>
  <asset>
    {SKYBOX_TEXTURE_XML}
    <mesh name="tic_tac_toe_board_visual" file="{BOARD_MESH}" scale="1 1 1"/>
    <mesh name="tic_tac_toe_cube_visual" file="{CUBE_MESH}" scale="0.001 0.001 0.001"/>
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
</mujoco>
"""


def compile_model(
    model_name: str,
    board: BoardInstance,
    pieces: Sequence[PieceInstance],
) -> mujoco.MjModel:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=ROBOT_XML.parent, delete=False
    ) as file:
        file.write(scene_xml(model_name, board, pieces))
        path = Path(file.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)
    apply_common_model_config(model)
    model.opt.timestep = PHYSICS_TIMESTEP_S
    return model


__all__ = [
    "BOARD_EXTENT_M",
    "BOARD_FLOOR_M",
    "BOARD_WALL_HEIGHT_M",
    "CELL_INNER_HALF_M",
    "CUBE_EXTENT_M",
    "CUBE_HALF_M",
    "BoardInstance",
    "PieceInstance",
    "compile_model",
    "scene_xml",
]
