from __future__ import annotations

import json

import pytest

from tasks.toaster_v2.catalog import (
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    TASKS,
    TaskSpec,
    catalog_payload,
    get_task,
    validate_catalog,
)


def test_task_ids_match_the_real_dataset_index() -> None:
    assert [task.task_id for task in TASKS] == [f"task{index}" for index in range(10)]
    assert get_task("task0").steps == (PressSwitch("white"),)
    assert get_task("task1").steps == (PressSwitch("black"),)
    assert get_task("task2").steps == (MoveSlider("down"),)
    assert get_task("task3").steps == (
        BreadTransfer("left", "front_container", "toaster_left_slot"),
        BreadTransfer("right", "rear_container", "toaster_right_slot"),
    )
    assert get_task("task4").steps == (
        BreadTransfer("left", "toaster_left_slot", "rear_container"),
        BreadTransfer("right", "toaster_right_slot", "front_container"),
    )
    assert get_task("task7").steps == (MoveSlider("up"),)
    assert get_task("task8").steps == (
        BreadTransfer("right", "toaster_right_slot", "rear_container"),
    )
    assert get_task("task9").steps == (
        BreadTransfer("left", "front_container", "toaster_left_slot"),
    )
    assert validate_catalog() == []


def test_compound_tasks_keep_dataset_order() -> None:
    assert get_task("task5").steps == (
        BreadTransfer("left", "front_container", "toaster_right_slot"),
        MoveSlider("down"),
        PressSwitch("black"),
    )
    assert get_task("task6").steps == (
        PressSwitch("white"),
        MoveSlider("up"),
        BreadTransfer("left", "toaster_left_slot", "rear_container"),
    )


def test_catalog_payload_lists_baseline_cells() -> None:
    payload = catalog_payload()
    assert payload["task_name"] == "toaster_v2"
    assert len(payload["tasks"]) == 10
    assert len(payload["covered_cases"]) == 31
    assert payload["baseline_cases"] == [
        {"layout_id": 0, "task_id": "task3"},
        {"layout_id": 0, "task_id": "task6"},
        {"layout_id": 1, "task_id": "task3"},
        {"layout_id": 1, "task_id": "task7"},
        {"layout_id": 2, "task_id": "task5"},
        {"layout_id": 2, "task_id": "task6"},
        {"layout_id": 3, "task_id": "task3"},
        {"layout_id": 3, "task_id": "task4"},
        {"layout_id": 4, "task_id": "task3"},
        {"layout_id": 4, "task_id": "task7"},
    ]


def test_task_contract_round_trips_through_json() -> None:
    for task in TASKS:
        encoded = json.dumps(task.to_dict(), sort_keys=True)
        assert TaskSpec.from_dict(json.loads(encoded)) == task


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown toaster task"):
        get_task("task10")
