from __future__ import annotations

from tasks.toaster_v3.grasp_candidates import (
    BOX_SOURCE_TASK_IDS,
    SLOT_SOURCE_TASK_IDS,
    _offset_grid_mm,
    _with_xy,
    rank_transfer_cells,
)
from tasks.toaster_v3.groups import TRANSFER_TASK_IDS
from tasks.toaster_v3.pose import PoseShift


def test_offset_grid_centers_on_frozen_pose() -> None:
    assert _offset_grid_mm(-8.0, span_mm=4, step_mm=2) == (-12, -10, -8, -6, -4)
    assert 0 in _offset_grid_mm(0.0, span_mm=12, step_mm=2)


def test_with_xy_holds_the_other_object() -> None:
    seed = PoseShift(toaster_xy_m=(-0.009, 0.006), container_xy_m=(0.003, -0.002))
    toaster = _with_xy(seed, "toaster", 0.004, -0.001)
    assert toaster.toaster_xy_m == (0.004, -0.001)
    assert toaster.container_xy_m == seed.container_xy_m
    container = _with_xy(seed, "container", -0.008, 0.005)
    assert container.container_xy_m == (-0.008, 0.005)
    assert container.toaster_xy_m == seed.toaster_xy_m


def test_rank_marks_perfect_box_and_slot_groups() -> None:
    pose = PoseShift()
    cells = [(0, 0, pose), (2, 0, pose)]
    task_ids = ("task3", "task4", "task5")
    tallies = {
        0: {
            "task3": [True, True, True],
            "task4": [True, True, True],
            "task5": [True, True, True],
        },
        1: {
            "task3": [True, False, True],
            "task4": [True, True, True],
            "task5": [False, False, True],
        },
    }
    ranked, perfect = rank_transfer_cells(cells, task_ids, tallies)
    assert BOX_SOURCE_TASK_IDS[:1] == ("task3",)
    assert SLOT_SOURCE_TASK_IDS[0] == "task4"
    assert TRANSFER_TASK_IDS[:2] == ("task3", "task4")
    assert len(perfect) == 1
    assert perfect[0]["both_ok"] is True
    assert perfect[0]["passed"] == 9
    assert ranked[0]["xy_mm"] == [0.0, 0.0]
    assert ranked[1]["box_ok"] is False
    assert ranked[1]["slot_ok"] is True
    assert ranked[1]["passed"] == 6
