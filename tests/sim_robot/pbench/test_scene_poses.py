from __future__ import annotations

import math

import pytest

pytest.importorskip("mujoco")

from tasks.assets.microwave.model import MicrowavePose, assembly_xml
from tasks.assets.toaster.model import ToasterScene, scene_xml


def test_toaster_supports_independent_front_and_rear_boxes() -> None:
    scene = ToasterScene(
        front_box_position_m=(-0.15, 0.22, 0.01),
        front_box_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        rear_box_position_m=(0.15, 0.37, 0.01),
        rear_box_quaternion_wxyz=(math.cos(0.2), 0.0, 0.0, math.sin(0.2)),
    )
    xml = scene_xml("test", scene)
    assert "toaster_bread_box_assembly" not in xml
    assert 'pos="-0.15 0.22 0.01"' in xml
    assert 'pos="0.15 0.37 0.01"' in xml


def test_microwave_root_position_and_yaw_are_parameterized() -> None:
    pose = MicrowavePose(root_position_m=(0.10, 0.35, 0.08), root_yaw_rad=0.4)
    xml = assembly_xml(pose)
    assert 'pos="0.100000000 0.350000000 0.080000000"' in xml
    assert f"{math.cos(0.2):.9f} 0 0 {math.sin(0.2):.9f}" in xml
