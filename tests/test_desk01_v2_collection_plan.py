from __future__ import annotations

import numpy as np
import pytest

from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.collection_plan import load_collection_plan
from tasks.desk01_v2.expert import plan_collection
from tasks.desk01_v2.layouts import task_box_placements, task_layout_ids


def test_confirmed_collection_plan_matches_catalog_layouts_and_quotas() -> None:
    plan = load_collection_plan()
    assert plan["schema"] == "desk01_v2_collection_plan_v1"
    assert plan["task"] == "desk01_v2"
    assert plan["status"] == "collection_active"
    assert plan["episodes_per_task"] == 50
    assert plan["total_episodes"] == 450

    expected_scene_totals = {"D1": 100, "D2": 50, "D3": 50, "D4": 150, "D5": 100}
    assert {
        row["scene_id"]: row["total_episodes"] for row in plan["scenes"]
    } == expected_scene_totals

    calculated_total = 0
    for scene_row in plan["scenes"]:
        scene = get_scene(scene_row["scene_id"])
        assert [task["task_index"] for task in scene_row["tasks"]] == list(
            range(len(scene["tasks"]))
        )
        scene_total = 0
        for task_row in scene_row["tasks"]:
            task_index = task_row["task_index"]
            assert task_row["total_episodes"] == 50
            assert [segment["sequence"] for segment in task_row["segments"]] == list(
                range(len(task_row["segments"]))
            )
            assert sum(segment["episodes"] for segment in task_row["segments"]) == 50
            for segment in task_row["segments"]:
                assert segment["layout_id"] in task_layout_ids(scene, task_index)
                assert segment["sampling_mode"] in {
                    "task_layout",
                    "task_layout_restricted",
                }
                assert segment["object_order"] == "left_to_right"
                assert segment["max_attempts"] >= segment["episodes"]
                assert segment["seed"] >= 0
                placements = task_box_placements(
                    scene,
                    task_index,
                    segment["layout_id"],
                )
                actual = {
                    placement.asset_id: placement.center_m[:2]
                    for placement in placements
                }
                assert set(actual) == set(segment["box_centers_m"])
                for box_id, expected_center in segment["box_centers_m"].items():
                    np.testing.assert_allclose(
                        actual[box_id], expected_center, atol=1e-12
                    )
            scene_total += task_row["total_episodes"]
        assert scene_total == scene_row["total_episodes"]
        calculated_total += scene_total
    assert calculated_total == plan["total_episodes"]


def test_d4_and_d5_preserve_the_approved_20_then_30_order() -> None:
    plan = load_collection_plan()
    scenes = {scene["scene_id"]: scene for scene in plan["scenes"]}

    for task in scenes["D4"]["tasks"]:
        assert [segment["layout_id"] for segment in task["segments"]] == [
            "red_left_yellow_right",
            "red_right_yellow_left",
        ]
        assert [segment["episodes"] for segment in task["segments"]] == [20, 30]
        assert {segment["sampling_mode"] for segment in task["segments"]} == {
            "task_layout_restricted"
        }
        assert {segment["object_order"] for segment in task["segments"]} == {
            "left_to_right"
        }

    for task in scenes["D5"]["tasks"]:
        assert [segment["layout_id"] for segment in task["segments"]] == [
            "box_middle_right",
            "box_middle_left",
        ]
        assert [segment["episodes"] for segment in task["segments"]] == [20, 30]


def test_collection_plan_runner_handles_single_and_multi_segment_tasks(
    tmp_path, monkeypatch
) -> None:
    collected = []
    merged = []

    def fake_collect(config):
        collected.append(config)
        config.output_dir.mkdir(parents=True)
        return {"output": str(config.output_dir)}

    def fake_merge(shards, output_dir, *, expected_episodes):
        merged.append((shards, output_dir, expected_episodes))
        output_dir.mkdir(parents=True)
        return {"successful_episodes": expected_episodes}

    monkeypatch.setattr(plan_collection, "collect", fake_collect)
    monkeypatch.setattr(plan_collection, "merge_shards", fake_merge)

    single_output = tmp_path / "D2_task0"
    single = plan_collection.collect_task_from_plan("D2", 0, single_output)
    assert single == {"output": str(single_output.resolve())}
    assert collected[-1].layout_id == "medium_left_5cm"
    assert collected[-1].object_order == "left_to_right"
    assert merged == []

    multi_output = tmp_path / "D4_task0"
    multi = plan_collection.collect_task_from_plan("D4", 0, multi_output)
    assert multi == {"successful_episodes": 50}
    assert [config.layout_id for config in collected[-2:]] == [
        "red_left_yellow_right",
        "red_right_yellow_left",
    ]
    assert [config.sampling_mode for config in collected[-2:]] == [
        "task_layout_restricted",
        "task_layout_restricted",
    ]
    assert {config.object_order for config in collected[-2:]} == {"left_to_right"}
    assert merged[-1][1:] == (multi_output.resolve(), 50)
    assert not (tmp_path / ".D4_task0_segments").exists()


def test_full_collection_runner_uses_all_nine_planned_task_paths(
    tmp_path, monkeypatch
) -> None:
    calls = []

    def fake_collect_task(
        scene_id,
        task_index,
        output_dir,
        *,
        plan_path,
        no_preview_videos,
    ):
        calls.append(
            (
                scene_id,
                task_index,
                output_dir,
                plan_path,
                no_preview_videos,
            )
        )
        output_dir.mkdir(parents=True)
        return {"successful_episodes": 50}

    monkeypatch.setattr(
        plan_collection,
        "collect_task_from_plan",
        fake_collect_task,
    )
    output_root = tmp_path / "desk01_v2_kv4"
    summary = plan_collection.collect_all_from_plan(
        output_root,
        workers=1,
        no_preview_videos=True,
    )

    assert summary["complete"]
    assert summary["requested_tasks"] == 9
    assert summary["requested_episodes"] == 450
    assert summary["completed_tasks"] == 9
    assert summary["successful_episodes"] == 450
    assert [(scene, task) for scene, task, *_ in calls] == [
        ("D1", 0),
        ("D1", 1),
        ("D2", 0),
        ("D3", 0),
        ("D4", 0),
        ("D4", 1),
        ("D4", 2),
        ("D5", 0),
        ("D5", 1),
    ]
    for scene, task, output, *_ in calls:
        assert output == output_root / scene / f"task{task}_lerobot_v21"
    assert (output_root / "collection_summary.json").exists()
    with pytest.raises(FileExistsError, match="output root already exists"):
        plan_collection.collect_all_from_plan(output_root)
