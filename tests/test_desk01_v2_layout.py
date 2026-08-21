from __future__ import annotations

import numpy as np
import pytest

from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.layout import (
    SceneInstance,
    instantiate_scene,
    validate_instance_geometry,
)
from tasks.desk01_v2.layouts import (
    restricted_task_block_center_y_max,
    task_layout_ids,
)


def test_task_layout_is_reproducible_and_serializable() -> None:
    scene = get_scene("D1")
    first = instantiate_scene(scene, 200000, task_index=0)
    second = instantiate_scene(scene, 200000, task_index=0)
    assert first == second
    assert first.sampling_mode == "task_layout"
    assert first.layout_id == "blue_left_red_right"
    assert SceneInstance.from_dict(first.to_dict()) == first
    assert validate_instance_geometry(scene, first) == []


def test_layout_block_yaw_contract() -> None:
    scene = get_scene("D2")
    instance = instantiate_scene(scene, 300000, task_index=0)
    assert all(box.yaw_rad == 0.0 for box in instance.boxes)
    assert all(-np.pi <= block.yaw_rad < np.pi for block in instance.blocks)


@pytest.mark.parametrize(
    ("scene_id", "task_index", "layout_id", "centers"),
    [
        ("D1", 0, "blue_left_red_right", [(-0.09, 0.32, 0.0), (0.09, 0.32, 0.0)]),
        ("D1", 1, "blue_right_red_left", [(0.09, 0.32, 0.0), (-0.09, 0.32, 0.0)]),
        ("D2", 0, "medium_left_5cm", [(-0.05, 0.27, 0.0)]),
        ("D3", 0, "medium_right_5cm", [(0.05, 0.27, 0.0)]),
        ("D4", 0, "red_left_yellow_right", [(-0.09, 0.27, 0.0), (0.14, 0.27, 0.0)]),
        ("D4", 2, "red_right_yellow_left", [(0.09, 0.27, 0.0), (-0.14, 0.27, 0.0)]),
        ("D5", 0, "box_middle_right", [(0.075, 0.25, 0.0)]),
        ("D5", 1, "box_middle_left", [(-0.075, 0.25, 0.0)]),
    ],
)
def test_task_layouts_have_exact_box_poses(
    scene_id: str,
    task_index: int,
    layout_id: str,
    centers: list[tuple[float, float, float]],
) -> None:
    scene = get_scene(scene_id)
    instance = instantiate_scene(
        scene,
        500000 + task_index,
        task_index=task_index,
        sampling_mode="task_layout",
        layout_id=layout_id,
    )
    np.testing.assert_allclose([box.center_m for box in instance.boxes], centers)
    assert instance.layout_id == layout_id
    assert validate_instance_geometry(scene, instance) == []


def test_task_layout_requires_a_variant_when_scene_has_two() -> None:
    scene = get_scene("D4")
    assert task_layout_ids(scene, 1) == (
        "red_left_yellow_right",
        "red_right_yellow_left",
    )
    with pytest.raises(ValueError, match="requires layout_id"):
        instantiate_scene(
            scene,
            500000,
            task_index=1,
            sampling_mode="task_layout",
        )


def test_d4_instantiates_only_the_selected_tasks_blocks() -> None:
    scene = get_scene("D4")
    first = instantiate_scene(
        scene,
        500000,
        task_index=1,
        sampling_mode="task_layout",
        layout_id="red_left_yellow_right",
    )
    assert [block.asset_id for block in first.blocks] == [
        "cuboid_yellow",
        "l_block_yellow",
        "cube_black",
        "cube_white",
    ]


@pytest.mark.parametrize("task_index", [0, 1, 2])
@pytest.mark.parametrize(
    "layout_id",
    ["red_left_yellow_right", "red_right_yellow_left"],
)
def test_d4_restricted_task_layout_limits_block_center_y(
    task_index: int,
    layout_id: str,
) -> None:
    scene = get_scene("D4")
    y_max = restricted_task_block_center_y_max(scene)
    for seed in range(830000, 830020):
        instance = instantiate_scene(
            scene,
            seed,
            task_index=task_index,
            sampling_mode="task_layout_restricted",
            layout_id=layout_id,
        )
        assert all(block.center_m[1] <= y_max for block in instance.blocks)
        assert validate_instance_geometry(scene, instance) == []


def test_restricted_task_layout_requires_a_scene_threshold() -> None:
    scene = get_scene("D1")
    with pytest.raises(ValueError, match="no task_layout_restricted block threshold"):
        instantiate_scene(
            scene,
            830000,
            task_index=0,
            sampling_mode="task_layout_restricted",
            layout_id="blue_left_red_right",
        )
