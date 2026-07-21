"""Shared physical assembly for the stove tasks."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mujoco
import numpy as np
from so101_nexus_core import get_so101_simulation_dir

from tasks.common.scene_base import SKYBOX_TEXTURE_XML

HERE = Path(__file__).resolve().parent
ROBOT_XML = get_so101_simulation_dir() / "so101_new_calib.xml"

STOVE_OFFSET_MM = np.array([-169.6, -2.0, -5.0])
STOVE_WORLD = np.array([0.125, -0.115, 0.06])
VALVE_AXIS_MM = np.array([204.56, 36.95, 0.0]) + STOVE_OFFSET_MM
BLUE_RGBA = "0.22 0.46 0.76 1"
GRAY_RGBA = "0.6 0.6 0.6 1"

PARTS = {
    "tray": {
        "translation_mm": np.zeros(3),
        "mass_kg": 1.0,
        "rgba": BLUE_RGBA,
    },
    "plate": {
        "translation_mm": np.array([168.18, -103.14, -61.2]),
        "mass_kg": 1.0,
        "rgba": GRAY_RGBA,
    },
    "valve": {
        "translation_mm": np.array([-220.63, 5.76, -9.5]),
        "mass_kg": 0.01,
        "rgba": "0.60 0.45 0.30 1",
    },
    "knob": {
        "translation_mm": np.array([-207.74, -60.16, 11.5]),
        "mass_kg": 0.015,
        "rgba": BLUE_RGBA,
    },
    "pot": {
        "translation_mm": np.array([19.5, -148.0, 10.1]),
        "mass_kg": 0.12,
        "rgba": BLUE_RGBA,
    },
    "lid": {
        "translation_mm": np.array([-61.6, -112.5, -44.1]),
        "mass_kg": 0.04,
        "rgba": GRAY_RGBA,
    },
}

COLLISION_ATTRS = (
    'contype="1" conaffinity="1" condim="3" '
    'friction="1 0.005 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" rgba="0.7 0.7 0.7 0.25"'
)


def _part_xml(name: str, origin_mm: np.ndarray) -> tuple[str, str]:
    spec = PARTS[name]
    position = (spec["translation_mm"] + STOVE_OFFSET_MM - origin_mm) / 1000.0
    raw = (HERE / "raw" / f"{name}.stl").resolve()
    pieces = sorted((HERE / "decomp" / name).glob("c*.stl"))
    if not pieces:
        raise FileNotFoundError(f"no convex pieces for stove part {name!r}")

    assets = [f'<mesh name="{name}_v" file="{raw}" scale="0.001 0.001 0.001"/>']
    geoms = [
        f'<geom name="{name}_visual" type="mesh" mesh="{name}_v" '
        f'rgba="{spec["rgba"]}" contype="0" conaffinity="0" group="2" '
        f'mass="0" pos="{position[0]:.8f} {position[1]:.8f} {position[2]:.8f}"/>'
    ]
    piece_mass = spec["mass_kg"] / len(pieces)
    for index, path in enumerate(pieces):
        assets.append(
            f'<mesh name="{name}_c{index}" file="{path.resolve()}" '
            'scale="0.001 0.001 0.001"/>'
        )
        geoms.append(
            f'<geom name="{name}_collision_{index}" type="mesh" '
            f'mesh="{name}_c{index}" {COLLISION_ATTRS} mass="{piece_mass:.8f}" '
            f'pos="{position[0]:.8f} {position[1]:.8f} {position[2]:.8f}"/>'
        )
    return "\n".join(assets), "\n".join(geoms)


def scene_xml(model_name: str) -> str:
    """Build the SO101 scene shared by both stove tasks."""
    zero = np.zeros(3)
    asset_blocks, geom_blocks = {}, {}
    for name in PARTS:
        origin = VALVE_AXIS_MM if name == "knob" else zero
        asset_blocks[name], geom_blocks[name] = _part_xml(name, origin)
    assets = "\n".join(asset_blocks.values())
    pedestal = STOVE_WORLD + np.array([0.1, 0.075, -0.03])
    valve_axis = VALVE_AXIS_MM / 1000.0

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
  <contact>
    <exclude body1="valve" body2="knobassy"/>
  </contact>
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.45 0.45 0.45" specular="0 0 0"/>
    <global offwidth="960" offheight="640"/>
  </visual>
  <worldbody>
    <light pos="0.3 -0.8 1.4" dir="-0.1 0.55 -0.83" directional="true"
           diffuse="0.6 0.6 0.6"/>
    <light pos="-0.5 0.5 1.2" dir="0.4 -0.35 -0.8" directional="true"
           diffuse="0.35 0.35 0.35"/>
    <geom name="table" type="plane" size="0 0 0.01" rgba="0.42 0.46 0.5 1"
          contype="1" conaffinity="1" condim="3" friction="2 0.005 0.0001"
          solref="0.005 1" solimp="0.99 0.999 0.001"/>
    <geom name="stove_pedestal" type="box" size="0.10 0.075 0.03"
          pos="{pedestal[0]} {pedestal[1]} {pedestal[2]}" rgba="{BLUE_RGBA}"
          contype="1" conaffinity="1" condim="3" friction="2 0.005 0.0001"
          solref="0.005 1" solimp="0.99 0.999 0.001"/>
    <body name="stove" pos="{STOVE_WORLD[0]} {STOVE_WORLD[1]} {STOVE_WORLD[2]}">
      {geom_blocks["tray"]}
      {geom_blocks["plate"]}
      <body name="valve">
        {geom_blocks["valve"]}
      </body>
      <body name="knobassy" pos="{valve_axis[0]:.8f} {valve_axis[1]:.8f} {valve_axis[2]:.8f}">
        <joint name="knob_hinge" type="hinge" axis="0 0 1" range="-1.65 1.65"
               damping="0.002" frictionloss="0.005"/>
        {geom_blocks["knob"]}
      </body>
    </body>
    <body name="pot" pos="{STOVE_WORLD[0]} {STOVE_WORLD[1]} {STOVE_WORLD[2]}">
      <freejoint name="pot_free"/>
      {geom_blocks["pot"]}
    </body>
    <body name="lid" pos="{STOVE_WORLD[0]} {STOVE_WORLD[1]} {STOVE_WORLD[2]}">
      <freejoint name="lid_free"/>
      {geom_blocks["lid"]}
    </body>
  </worldbody>
</mujoco>
"""


def compile_model(model_name: str) -> mujoco.MjModel:
    """Compile the shared stove assembly and cap gripper torque."""
    with tempfile.NamedTemporaryFile(
            mode="w", suffix=".xml", dir=ROBOT_XML.parent, delete=False) as file:
        file.write(scene_xml(model_name))
        path = Path(file.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)

    gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    model.actuator_forcerange[gripper] = [-2.94, 2.94]
    return model


def body_aabb(model: mujoco.MjModel, data: mujoco.MjData, body_name: str):
    """Return the world AABB over every collision geom attached to a body."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    lows, highs = [], []
    for geom_id in range(model.ngeom):
        if model.geom_bodyid[geom_id] != body_id or model.geom_contype[geom_id] == 0:
            continue
        center, half = model.geom_aabb[geom_id, :3], model.geom_aabb[geom_id, 3:]
        corners = center + half * np.array([
            [sx, sy, sz]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        ])
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        world = (rotation @ corners.T).T + data.geom_xpos[geom_id]
        lows.append(world.min(axis=0))
        highs.append(world.max(axis=0))
    if not lows:
        raise ValueError(f"body {body_name!r} has no collision geoms")
    return np.min(lows, axis=0), np.max(highs, axis=0)
