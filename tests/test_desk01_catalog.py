"""desk01 场景目录层的纯 Python 断言：不 import MuJoCo，无需仿真环境即可运行。

依赖 scene.py 的惰性 import 设计——目录、分类器、指令与校验都不碰 MuJoCo。
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tasks.common.placement import inside_container_xy
from tasks.desk01.layout import (
    BOX_YAW_LIMIT_RAD,
    SceneInstance,
    instantiate_scene,
    validate_instance_geometry,
)
from tasks.desk01.scene import (
    BOX_CAPACITY,
    MAX_BLOCKS_PER_SCENE,
    MAX_SCENES,
    SUBTASKS,
    block_attrs,
    box_attrs,
    build_instruction,
    classify_targets,
    collapse_scene,
    enumerate_tasks,
    expand_scene,
    get_scene,
    load_scenes,
    save_scenes,
    validate_catalog,
    validate_scene,
)


def test_block_id_codec_handles_underscore_in_shape() -> None:
    # l_block 自带下划线，因此 id 解析必须用 rsplit 只切最后一段颜色。
    assert block_attrs("l_block_yellow") == {
        "id": "l_block_yellow",
        "shape": "l_block",
        "color": "yellow",
    }
    assert block_attrs("cube_red")["shape"] == "cube"
    assert box_attrs("large_red") == {"id": "large_red", "size": "large", "color": "red"}


@pytest.mark.parametrize("bad_id", ["cube_purple", "sphere_red", "large_green"])
def test_id_codec_rejects_unknown_assets(bad_id: str) -> None:
    with pytest.raises(ValueError):
        block_attrs(bad_id)


def test_shipped_scenes_pass_validation() -> None:
    for scene in load_scenes():
        assert validate_scene(scene) == [], scene["scene_id"]


def test_shipped_scenes_cover_every_subtask() -> None:
    hits = {sid: 0 for sid in SUBTASKS}
    for scene in load_scenes():
        for task in scene["tasks"]:
            for sid in task["subtasks"]:
                hits[sid] += 1
    assert all(count > 0 for count in hits.values()), hits


def test_expand_collapse_round_trip() -> None:
    for scene in load_scenes():
        assert expand_scene(collapse_scene(scene))["scene_id"] == scene["scene_id"]
        assert collapse_scene(scene)["boxes"] == [b["id"] for b in scene["boxes"]]


def test_save_scenes_round_trip(tmp_path) -> None:
    scenes = load_scenes()
    path = tmp_path / "scenes.json"
    save_scenes(scenes, path)
    assert [s["scene_id"] for s in load_scenes(path)] == [
        s["scene_id"] for s in scenes
    ]
    # 只落权威字段：派生的 subtasks / instruction 不入库。
    raw = json.loads(path.read_text())
    for scene in raw["scenes"]:
        for task in scene["tasks"]:
            assert set(task) == {"targets"}


def test_color_match_and_mismatch_are_distinguished() -> None:
    scene = expand_scene(
        {
            "id": "T",
            "boxes": ["large_red", "small_blue"],
            "blocks": ["cube_red", "cube_blue"],
            "tasks": [],
        }
    )
    matched = classify_targets(scene, {"cube_red": "large_red", "cube_blue": "small_blue"})
    mismatched = classify_targets(
        scene, {"cube_red": "small_blue", "cube_blue": "large_red"}
    )
    assert "T2" in matched and "T3" not in matched
    assert "T3" in mismatched and "T2" not in mismatched


def test_instruction_names_target_box_and_leftovers() -> None:
    scene = get_scene("C")
    task = scene["tasks"][0]
    instruction = build_instruction(scene, task["targets"])
    assert "large blue box" in instruction
    assert "leave" in instruction
    # 空盒不出现在指令里，作为纯视觉干扰项。
    assert instruction == task["instruction"]


def test_enumerate_respects_box_capacity() -> None:
    scene = get_scene("A")
    for task in enumerate_tasks(scene, only_classified=False):
        counts: dict[str, int] = {}
        for box_id in task["targets"].values():
            if box_id is not None:
                counts[box_id] = counts.get(box_id, 0) + 1
        for box_id, count in counts.items():
            assert count <= BOX_CAPACITY[box_attrs(box_id)["size"]]


def test_validate_rejects_more_blocks_than_planner_limit() -> None:
    scene = expand_scene(
        {
            "id": "TooMany",
            "boxes": ["large_red"],
            "blocks": ["cube_red"] * (MAX_BLOCKS_PER_SCENE + 1),
            "tasks": [],
        }
    )
    assert validate_scene(scene) != []


def test_random_layout_is_reproducible_and_round_trips() -> None:
    scene = get_scene("A")
    first = instantiate_scene(scene, 1234, task_index=1)
    second = instantiate_scene(scene, 1234, task_index=1)
    assert first == second
    assert SceneInstance.from_dict(first.to_dict()) == first
    assert validate_instance_geometry(scene, first) == []


def test_boxes_use_limited_yaw_while_blocks_cover_full_yaw() -> None:
    scene = get_scene("A")
    instances = [instantiate_scene(scene, seed) for seed in range(100)]
    assert all(
        abs(box.yaw_rad) <= BOX_YAW_LIMIT_RAD
        for instance in instances
        for box in instance.boxes
    )
    assert any(
        abs(block.yaw_rad) > math.radians(90)
        for instance in instances
        for block in instance.blocks
    )


def test_boxes_and_blocks_share_the_full_table_domain() -> None:
    scene = get_scene("A")
    instances = [instantiate_scene(scene, seed) for seed in range(100)]
    box_y = [box.center_m[1] for instance in instances for box in instance.boxes]
    block_y = [block.center_m[1] for instance in instances for block in instance.blocks]
    assert min(box_y) < 0.20
    assert max(block_y) > 0.30
    assert min(block_y) < max(box_y)


def test_oriented_container_check_does_not_fall_back_to_world_aabb() -> None:
    yaw = math.radians(45)
    region = {
        "center_xy_m": [0.0, 0.0],
        "half_opening_xy_m": [0.10, 0.04],
        "yaw_rad": yaw,
        "x_min": -0.10,
        "x_max": 0.10,
        "y_min": -0.10,
        "y_max": 0.10,
    }
    rotation = np.array(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    )
    inside = rotation @ np.array([0.09, 0.0])
    points = np.vstack([inside, np.array([0.09, 0.09])])
    assert inside_container_xy(points, region).tolist() == [True, False]


def test_catalog_limit_is_explicit() -> None:
    assert MAX_SCENES == 10
    template = get_scene("C")
    scenes = [{**template, "scene_id": f"S{index}"} for index in range(MAX_SCENES + 1)]
    assert any("超过上限" in error for error in validate_catalog(scenes))
