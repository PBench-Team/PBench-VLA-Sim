from __future__ import annotations

import json

import pytest

from tasks.toaster.catalog import (
    BreadTransfer,
    MoveSlider,
    PressSwitch,
    TASKS,
    TaskSpec,
    get_task,
    validate_catalog,
)


def test_catalog_contains_only_task0_through_task9() -> None:
    assert [task.task_id for task in TASKS] == [f"task{index}" for index in range(10)]
    assert len({task.instruction for task in TASKS}) == 10
    assert validate_catalog() == []


def test_atomic_task_contracts_are_frozen() -> None:
    assert get_task("task0").steps == (
        BreadTransfer("left", "front_container", "toaster_left_slot"),
        BreadTransfer("right", "rear_container", "toaster_right_slot"),
    )
    assert get_task("task1").steps == (
        BreadTransfer("left", "toaster_left_slot", "rear_container"),
        BreadTransfer("right", "toaster_right_slot", "front_container"),
    )
    assert get_task("task2").steps == (PressSwitch("black"),)
    assert get_task("task3").steps == (PressSwitch("white"),)
    assert get_task("task4").steps == (MoveSlider("down"),)
    assert get_task("task5").steps == (MoveSlider("up"),)
    assert get_task("task8").steps == (
        BreadTransfer("left", "front_container", "toaster_left_slot"),
    )
    assert get_task("task9").steps == (
        BreadTransfer("right", "toaster_right_slot", "rear_container"),
    )


def test_long_horizon_tasks_compose_the_same_atomic_steps() -> None:
    assert get_task("task6").steps == (
        BreadTransfer("left", "front_container", "toaster_right_slot"),
        MoveSlider("down"),
        PressSwitch("black"),
    )
    assert get_task("task7").steps == (
        PressSwitch("white"),
        MoveSlider("up"),
        BreadTransfer("left", "toaster_left_slot", "rear_container"),
    )


def test_task_contract_round_trips_through_json() -> None:
    for task in TASKS:
        encoded = json.dumps(task.to_dict(), sort_keys=True)
        assert TaskSpec.from_dict(json.loads(encoded)) == task


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: BreadTransfer(
                bread="middle",  # type: ignore[arg-type]
                source="front_container",
                target="toaster_left_slot",
            ),
            "bread",
        ),
        (
            lambda: BreadTransfer(
                bread="left",
                source="front_container",
                target="rear_container",
            ),
            "between a toaster slot and a container",
        ),
        (lambda: PressSwitch(color="red"), "switch color"),  # type: ignore[arg-type]
        (
            lambda: MoveSlider(direction="sideways"),  # type: ignore[arg-type]
            "slider direction",
        ),
    ],
)
def test_primitive_inputs_are_validated(factory, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        factory()


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown toaster task"):
        get_task("bread_to_containers")
