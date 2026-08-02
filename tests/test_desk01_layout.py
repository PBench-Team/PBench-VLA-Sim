from __future__ import annotations

import math

from tasks.desk01.catalog import get_scene
from tasks.desk01.layout import (
    BOX_YAW_LIMIT_RAD,
    SceneInstance,
    instantiate_scene,
    placement_overlaps_initial_robot,
    validate_instance_geometry,
)


def test_guided_layout_is_reproducible_and_serializable() -> None:
    scene = get_scene("D1")
    first = instantiate_scene(scene, 200000, task_index=0)
    second = instantiate_scene(scene, 200000, task_index=0)
    assert first == second
    assert first.sampling_mode == "initial_clearance_guided"
    assert SceneInstance.from_dict(first.to_dict()) == first
    assert validate_instance_geometry(scene, first) == []


def test_layout_yaw_and_robot_occupancy_contracts() -> None:
    scene = get_scene("D2")
    instance = instantiate_scene(scene, 300000, task_index=0)
    attrs = {
        **{box["id"]: box for box in scene["boxes"]},
        **{block["id"]: block for block in scene["blocks"]},
    }
    assert all(abs(box.yaw_rad) <= BOX_YAW_LIMIT_RAD for box in instance.boxes)
    assert all(-math.pi <= block.yaw_rad < math.pi for block in instance.blocks)
    assert all(
        not placement_overlaps_initial_robot(item, attrs[item.asset_id])
        for item in instance.blocks
    )


def test_full_table_is_explicit_and_deterministic() -> None:
    scene = get_scene("D1")
    first = instantiate_scene(scene, 200001, task_index=0, sampling_mode="full_table")
    second = instantiate_scene(scene, 200001, task_index=0, sampling_mode="full_table")
    assert first == second
    assert first.sampling_mode == "full_table"
