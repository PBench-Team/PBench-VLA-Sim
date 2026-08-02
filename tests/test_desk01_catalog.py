from __future__ import annotations

import json

import pytest

from tasks.desk01.catalog import (
    build_instruction,
    classify_targets,
    collapse_scene,
    enumerate_tasks,
    get_scene,
    load_scenes,
    save_scenes,
    validate_catalog,
)


def test_active_catalog_contains_only_d1_and_d2() -> None:
    scenes = load_scenes()
    assert [scene["scene_id"] for scene in scenes] == ["D1", "D2"]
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
        "red rectangular block into the small red box"
    )
    assert build_instruction(d2, d2_targets) == (
        "Place yellow rectangular block and yellow L-shaped block "
        "into the large red box"
    )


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
