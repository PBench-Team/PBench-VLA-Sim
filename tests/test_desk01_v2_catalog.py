from __future__ import annotations

import json

import pytest

from tasks.desk01_v2.catalog import (
    build_instruction,
    classify_targets,
    collapse_scene,
    enumerate_tasks,
    get_scene,
    load_scenes,
    save_scenes,
    validate_catalog,
)


def test_active_catalog_contains_d1_through_d5() -> None:
    scenes = load_scenes()
    assert [scene["scene_id"] for scene in scenes] == ["D1", "D2", "D3", "D4", "D5"]
    assert validate_catalog(scenes) == []
    with pytest.raises(KeyError):
        get_scene("A")


def test_active_tasks_have_expected_semantics_and_instructions() -> None:
    d1 = get_scene("D1")
    d2 = get_scene("D2")
    d1_targets = d1["tasks"][0]["targets"]
    d2_targets = d2["tasks"][0]["targets"]
    assert set(classify_targets(d1, d1_targets)) >= {"T1", "T2"}
    assert set(classify_targets(d2, d2_targets)) >= {"T1", "T3"}
    assert build_instruction(d1, d1_targets) == (
        "Place blue L-shaped block into the small blue box and "
        "red cube into the small red box"
    )
    assert build_instruction(d2, d2_targets) == (
        "Place yellow rectangular block and blue L-shaped block into the medium red box"
    )


def test_jsonl_tasks_and_task_specific_assets_are_preserved() -> None:
    expected = {
        "D1": [
            "Place blue L-shaped block into the small blue box and red cube into the small red box",
            "Place red cube into the small blue box and blue L-shaped block into the small red box",
        ],
        "D2": [
            "Place yellow rectangular block and blue L-shaped block into the medium red box",
        ],
        "D3": [
            "Place yellow cube and blue cube into the medium blue box, and leave red L-shaped block on the desk",
        ],
        "D4": [
            "Place blue rectangular block and blue L-shaped block into the medium red box, and red cube and yellow cube into the small yellow box",
            "Place yellow rectangular block and yellow L-shaped block into the medium red box, and black cube and white cube into the small yellow box",
            "Place red rectangular block and red L-shaped block into the medium red box, and blue rectangular block and green rectangular block into the small yellow box",
        ],
        "D5": [
            "Place red rectangular block and blue rectangular block into the medium yellow box, and leave yellow L-shaped block and yellow cube on the desk",
            "Place yellow L-shaped block and yellow cube into the medium yellow box, and leave red rectangular block and blue rectangular block on the desk",
        ],
    }
    for scene_id, instructions in expected.items():
        scene = get_scene(scene_id)
        assert [task["instruction"] for task in scene["tasks"]] == instructions

    d4 = get_scene("D4")
    assert d4["blocks"] == []
    assert [[block["id"] for block in task["blocks"]] for task in d4["tasks"]] == [
        ["cuboid_blue", "l_block_blue", "cube_red", "cube_yellow"],
        ["cuboid_yellow", "l_block_yellow", "cube_black", "cube_white"],
        ["cuboid_red", "l_block_red", "cuboid_blue", "cuboid_green"],
    ]


def test_catalog_round_trip_and_task_enumeration(tmp_path) -> None:
    scenes = load_scenes()
    path = tmp_path / "scenes.json"
    save_scenes(scenes, path)
    assert load_scenes(path) == scenes
    raw = json.loads(path.read_text())
    assert raw == {"scenes": [collapse_scene(scene) for scene in scenes]}
    enumerated = enumerate_tasks(get_scene("D1"), only_classified=True)
    assert enumerated
    assert len(
        {json.dumps(item["targets"], sort_keys=True) for item in enumerated}
    ) == len(enumerated)


def test_catalog_rejects_duplicate_asset_sets(tmp_path) -> None:
    scenes = load_scenes()
    duplicate = {**scenes[0], "scene_id": "duplicate"}
    errors = validate_catalog([*scenes, duplicate])
    assert any("资产集合" in error for error in errors)
