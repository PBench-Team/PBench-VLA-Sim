from __future__ import annotations

import math

import numpy as np
import pytest

from tasks.desk01.catalog import get_scene
from tasks.desk01.layout import (
    BOX_YAW_LIMIT_RAD,
    SceneInstance,
    instantiate_scene,
    placement_overlaps_initial_robot,
    validate_instance_geometry,
)
from tasks.desk01.simple_layout import (
    BOX_GAP_M,
    FAR_EDGE_CLEARANCE_M,
    block_region_y_max,
    fixed_box_placements,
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


def test_fixed_boxes_layout_has_exact_d1_and_d2_poses() -> None:
    expected = {
        "D1": [(-0.09, 0.32, 0.0), (0.09, 0.32, 0.0)],
        "D2": [(0.0, 0.27, 0.0)],
    }
    for scene_id, centers in expected.items():
        scene = get_scene(scene_id)
        instance = instantiate_scene(
            scene,
            400000,
            task_index=0,
            sampling_mode="fixed_boxes",
        )
        np.testing.assert_allclose(
            [box.center_m for box in instance.boxes],
            centers,
            atol=1e-12,
        )
        assert all(box.yaw_rad == 0.0 for box in instance.boxes)
        assert validate_instance_geometry(scene, instance) == []

    assert FAR_EDGE_CLEARANCE_M == 0.080
    assert BOX_GAP_M == 0.080
    d1 = instantiate_scene(
        get_scene("D1"),
        400000,
        task_index=0,
        sampling_mode="fixed_boxes",
    )
    first_right = d1.boxes[0].center_m[0] + 0.100 / 2.0
    second_left = d1.boxes[1].center_m[0] - 0.100 / 2.0
    assert math.isclose(second_left - first_right, BOX_GAP_M, abs_tol=1e-12)


def test_fixed_boxes_seed_changes_only_foreground_blocks() -> None:
    scene = get_scene("D1")
    first = instantiate_scene(scene, 400000, task_index=0, sampling_mode="fixed_boxes")
    repeated = instantiate_scene(
        scene,
        400000,
        task_index=0,
        sampling_mode="fixed_boxes",
    )
    different = instantiate_scene(
        scene,
        400001,
        task_index=0,
        sampling_mode="fixed_boxes",
    )

    assert first == repeated
    assert first.boxes == different.boxes
    assert first.blocks != different.blocks
    y_max = block_region_y_max(scene)
    attrs = {block["id"]: block for block in scene["blocks"]}
    for block in first.blocks:
        from tasks.desk01.layout import placement_corners

        assert all(
            np.all(corners[:, 1] <= y_max + 1e-12)
            for corners in placement_corners(block, attrs[block.asset_id])
        )

    assert math.isclose(y_max, 0.26, abs_tol=1e-12)
    assert math.isclose(block_region_y_max(get_scene("D2")), 0.16, abs_tol=1e-12)


def test_fixed_boxes_rejects_a_row_that_cannot_keep_the_requested_gap() -> None:
    scene = {
        "scene_id": "too_wide",
        "boxes": [
            {"id": "medium_red", "size": "medium", "color": "red"},
            {"id": "small_blue", "size": "small", "color": "blue"},
            {"id": "small_red", "size": "small", "color": "red"},
        ],
        "blocks": [],
        "tasks": [{"targets": {}}],
    }
    with pytest.raises(ValueError, match="fixed box row needs"):
        fixed_box_placements(scene)
