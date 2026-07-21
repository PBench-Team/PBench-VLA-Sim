"""Shared physical assembly for fridge tasks."""

from __future__ import annotations

import tempfile
from pathlib import Path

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

HERE = Path(__file__).resolve().parent
ROBOT_XML = get_so101_simulation_dir() / "so101_new_calib.xml"

FRIDGE_OFF = np.array([-315.7, -144.0, -31.4])
FRIDGE_WORLD = np.array([-0.105, 0.245, 0.04])
FRIDGE_QUAT = "1 0 0 0"
PEDESTAL_WORLD = np.array([-0.030, 0.300, 0.020])
HINGE_UP = np.array([318.7, 145.3, 0.0]) + FRIDGE_OFF
HINGE_LO = np.array([462.7, 145.3, 0.0]) + FRIDGE_OFF
DRAWER_LIMIT_SOLREF = (0.003, 1.0)
BLUE_RGBA = "0.22 0.46 0.76 1"
GRAY_RGBA = "0.6 0.6 0.6 1"

PARTS = {
    "cab": {
        "file": "cabinet.stl", "R": np.eye(3), "t": np.zeros(3),
        "mass": 1.0, "rgba": BLUE_RGBA,
    },
    "dr_up": {
        "file": "drawer.stl", "decomp": "drawer", "R": np.eye(3),
        "t": np.array([-2.5, 76.5, 0.0]),
        "mass": 0.06, "rgba": GRAY_RGBA,
    },
    "dr_lo": {
        "file": "drawer.stl", "decomp": "drawer", "R": np.eye(3),
        "t": np.array([-2.5, 76.5, -57.0]),
        "mass": 0.06, "rgba": BLUE_RGBA,
    },
    "door_up": {
        "file": "door_upper.stl",
        "R": np.array([
            [-0.49242356, -0.87035570, 0.0],
            [0.87035570, -0.49242356, 0.0],
            [0.0, 0.0, 1.0],
        ]),
        "t": np.array([603.61816341, -57.91950029, 0.01425781]),
        "mass": 0.04, "rgba": GRAY_RGBA,
    },
    "door_lo": {
        "file": "door_lower.stl",
        "R": np.array([
            [-0.25038000, 0.96814764, 0.0],
            [-0.96814764, -0.25038000, 0.0],
            [0.0, 0.0, 1.0],
        ]),
        "t": np.array([436.24105820, 631.80287388, 0.01425781]),
        "mass": 0.04, "rgba": BLUE_RGBA,
    },
}

COLLISION_ATTRS = (
    'contype="1" conaffinity="1" condim="3" '
    'friction="1 0.005 0.0001" solref="0.005 1" '
    'solimp="0.99 0.999 0.001" group="3" rgba="0.7 0.7 0.7 0.25"'
)


def _quat(rotation: np.ndarray) -> str:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    return " ".join(f"{value:.8f}" for value in quat)


def _part_xml(name: str, origin_mm: np.ndarray) -> tuple[str, str]:
    spec = PARTS[name]
    position = (spec["t"] + FRIDGE_OFF - origin_mm) / 1000.0
    quat = _quat(spec["R"])
    raw = (HERE / "raw" / spec["file"]).resolve()
    pieces = sorted(
        (HERE / "decomp" / spec.get("decomp", name)).glob("c*.stl")
    )
    if not pieces:
        raise FileNotFoundError(f"no convex pieces for fridge part {name!r}")

    assets = [
        f'<mesh name="{name}_v" file="{raw}" scale="0.001 0.001 0.001"/>'
    ]
    geoms = [
        f'<geom name="{name}_visual" type="mesh" mesh="{name}_v" '
        f'rgba="{spec["rgba"]}" contype="0" conaffinity="0" group="2" '
        f'mass="0" pos="{position[0]:.8f} {position[1]:.8f} '
        f'{position[2]:.8f}" quat="{quat}"/>'
    ]
    piece_mass = spec["mass"] / len(pieces)
    for index, path in enumerate(pieces):
        assets.append(
            f'<mesh name="{name}_c{index}" file="{path.resolve()}" '
            'scale="0.001 0.001 0.001"/>'
        )
        geoms.append(
            f'<geom name="{name}_collision_{index}" type="mesh" '
            f'mesh="{name}_c{index}" {COLLISION_ATTRS} '
            f'mass="{piece_mass:.8f}" '
            f'pos="{position[0]:.8f} {position[1]:.8f} {position[2]:.8f}" '
            f'quat="{quat}"/>'
        )
    return "\n".join(assets), "\n".join(geoms)


def scene_xml(model_name: str, task_worldbody_xml: str = "") -> str:
    """Build the shared SO101 and articulated-fridge MJCF scene."""
    zero = np.zeros(3)
    asset_blocks, geom_blocks = {}, {}
    for name in PARTS:
        if name == "door_up":
            origin = HINGE_UP
        elif name == "door_lo":
            origin = HINGE_LO
        else:
            origin = zero
        asset_blocks[name], geom_blocks[name] = _part_xml(name, origin)
    assets = "\n".join(asset_blocks.values())
    hinge_up = HINGE_UP / 1000.0
    hinge_lo = HINGE_LO / 1000.0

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
    <exclude body1="fridge" body2="dr_up"/>
    <exclude body1="fridge" body2="dr_lo"/>
  </contact>
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.45 0.45 0.45" specular="0 0 0"/>
    <global offwidth="{CAMERA_WIDTH}" offheight="{CAMERA_HEIGHT}"/>
  </visual>
  <worldbody>
{common_worldbody_xml()}
    <geom name="pedestal" type="box" size="0.078 0.058 0.02"
          pos="{PEDESTAL_WORLD[0]} {PEDESTAL_WORLD[1]} {PEDESTAL_WORLD[2]}"
          rgba="{BLUE_RGBA}" contype="1" conaffinity="1" condim="3"
          friction="2 0.005 0.0001" solref="0.005 1" solimp="0.99 0.999 0.001"/>
    <body name="fridge" pos="{FRIDGE_WORLD[0]} {FRIDGE_WORLD[1]} {FRIDGE_WORLD[2]}"
          quat="{FRIDGE_QUAT}">
      {geom_blocks["cab"]}
      <body name="dr_up">
        <joint name="dr_up_slide" type="slide" axis="0 -1 0"
               range="-0.0005 0.075" damping="4" frictionloss="0.15"/>
        {geom_blocks["dr_up"]}
      </body>
      <body name="dr_lo">
        <joint name="dr_lo_slide" type="slide" axis="0 -1 0"
               range="-0.0005 0.075" damping="4" frictionloss="0.15"/>
        {geom_blocks["dr_lo"]}
      </body>
      <body name="door_up" pos="{hinge_up[0]:.8f} {hinge_up[1]:.8f} {hinge_up[2]:.8f}">
        <joint name="door_up_hinge" type="hinge" axis="0 0 1"
               range="-2.4 0.003" damping="0.08" frictionloss="0.05"/>
        {geom_blocks["door_up"]}
      </body>
      <body name="door_lo" pos="{hinge_lo[0]:.8f} {hinge_lo[1]:.8f} {hinge_lo[2]:.8f}">
        <joint name="door_lo_hinge" type="hinge" axis="0 0 1"
               range="-0.003 2.4" damping="0.08" frictionloss="0.05"/>
        {geom_blocks["door_lo"]}
      </body>
    </body>
{task_worldbody_xml}
  </worldbody>
</mujoco>
"""


def compile_model(
    model_name: str,
    task_worldbody_xml: str = "",
) -> mujoco.MjModel:
    """Compile the shared fridge assembly and apply physical overrides."""
    with tempfile.NamedTemporaryFile(
            mode="w", suffix=".xml", dir=ROBOT_XML.parent, delete=False) as file:
        file.write(scene_xml(model_name, task_worldbody_xml))
        path = Path(file.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)

    gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    model.actuator_forcerange[gripper] = [-2.94, 2.94]
    for name in ("dr_up_slide", "dr_lo_slide"):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        model.jnt_solref[joint] = DRAWER_LIMIT_SOLREF
    apply_common_model_config(model)
    return model
