from __future__ import annotations

import json
from collections import Counter

import pytest

from tasks.toaster_v2.catalog import (
    BreadTransfer,
    EPISODE_INITIAL_PROFILE,
    INITIAL_PROFILE_BY_CELL,
    MoveSlider,
    PressSwitch,
    TASKS,
    TaskSpec,
    catalog_payload,
    get_task,
    initial_profile_for,
    validate_catalog,
)
from tasks.toaster_v2.ids import layout_id_for_episode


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


def test_the_same_task_keeps_different_placements_on_different_tables() -> None:
    # toaster_v21 left both slices in the containers for layout0's button and
    # lever runs and in the slots everywhere else.
    assert initial_profile_for(0, "task0") == "containers_tilted_black_up"
    assert initial_profile_for(1, "task0") == "toaster_tilted_black_up"
    assert initial_profile_for(3, "task0") == "toaster_tilted_black_up"
    assert initial_profile_for(4, "task0") == "toaster_tilted_black_up"
    # task6 is a container/slot mix on layout0 only.
    assert initial_profile_for(0, "task6") == "left_front_tilted_black_down"
    assert initial_profile_for(1, "task6") == "toaster_tilted_black_down"
    assert initial_profile_for(2, "task6") == "toaster_tilted_black_down"


def test_task5_seats_the_spare_slice_in_the_left_slot_on_every_table() -> None:
    for layout_id in (0, 1, 2, 4):
        assert initial_profile_for(layout_id, "task5") == "front_left_tilted_white_up"


def test_split_cells_follow_the_real_episode() -> None:
    # layout1 task8 ran 6 episodes with the spare slice in a container and 4
    # with it in the left slot; the cell entry is the majority.
    assert initial_profile_for(1, "task8") == "front_right_tilted_white_up"
    assert (
        initial_profile_for(1, "task8", episode=295) == "toaster_tilted_white_up"
    )
    assert initial_profile_for(3, "task9") == "containers_tilted_white_up"
    assert (
        initial_profile_for(3, "task9", episode=268) == "front_right_tilted_white_up"
    )


def test_every_override_episode_belongs_to_the_cell_it_overrides() -> None:
    for (layout_id, task_id, episode), profile in EPISODE_INITIAL_PROFILE.items():
        assert layout_id_for_episode(episode) == layout_id
        assert profile != INITIAL_PROFILE_BY_CELL[(layout_id, task_id)]


def test_split_cells_cover_the_real_ratio() -> None:
    overrides = Counter(
        (layout_id, task_id) for layout_id, task_id, _ in EPISODE_INITIAL_PROFILE
    )
    # Cell quota minus the overrides is how many episodes keep the cell entry.
    assert overrides == Counter(
        {(1, "task8"): 4, (1, "task9"): 4, (3, "task8"): 3, (3, "task9"): 4}
    )


def test_unknown_cell_has_no_initial_profile() -> None:
    with pytest.raises(KeyError, match="no initial profile"):
        initial_profile_for(2, "task0")


def test_profile_tables_stay_in_step() -> None:
    from tasks.toaster_v2.catalog import INITIAL_PROFILES, PROFILE_SEATS
    from tasks.toaster_v2.instance import _PROFILE_MECHANISM

    assert set(PROFILE_SEATS) == set(INITIAL_PROFILES)
    assert set(_PROFILE_MECHANISM) == set(INITIAL_PROFILES)
