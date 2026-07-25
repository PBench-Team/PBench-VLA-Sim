"""desk01 场景目录层的纯 Python 断言：不 import MuJoCo，无需仿真环境即可运行。

依赖 scene.py 的惰性 import 设计——目录、分类器、指令与校验都不碰 MuJoCo。
"""

from __future__ import annotations

import json

import pytest

from tasks.desk01.scene import (
    BLOCK_SLOTS_M,
    BOX_CAPACITY,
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


def test_validate_rejects_more_blocks_than_slots() -> None:
    scene = expand_scene(
        {
            "id": "TooMany",
            "boxes": ["large_red"],
            "blocks": ["cube_red"] * (len(BLOCK_SLOTS_M) + 1),
            "tasks": [],
        }
    )
    assert validate_scene(scene) != []
