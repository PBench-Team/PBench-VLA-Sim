from __future__ import annotations

from tasks.toaster_v2.catalog import get_task
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v3.bread import BreadShift, instance_for_probe
from tasks.toaster_v3.groups import scene_task_ids_for_layout, transfer_task_ids_for_layout
from tasks.toaster_v3.layout import LAYOUT_BREAD_SHIFTS, layout_bread, table_z_is_shared
from tasks.toaster_v3.pose import PoseShift
from tasks.toaster_v3.search import (
    SEARCH_STEPS_M,
    XY_COMBO_M,
    Z_COMBO_M,
    _combo_candidates,
)


def test_bread_shift_round_trip_and_clamp() -> None:
    shift = BreadShift(slot_along_m=0.003, container_along_m=-0.008)
    clone = BreadShift.from_dict(shift.to_dict())
    assert clone == shift.rounded()
    clamped = BreadShift(slot_along_m=0.050, container_along_m=0.050).clamped()
    assert clamped.slot_along_m == 0.004
    assert clamped.container_along_m == 0.012
    moved = shift.shifted("container_along", 0.004)
    assert moved.container_along_m == -0.004


def test_container_along_moves_seated_slice() -> None:
    scene = scene_for_layout(0)
    spec = get_task("task3")
    base = instance_for_probe(spec, scene, BreadShift())
    moved = instance_for_probe(spec, scene, BreadShift(container_along_m=0.008))
    assert base.bread_poses["left"].position_m != moved.bread_poses["left"].position_m
    assert base.bread_poses["left"].quaternion_wxyz == moved.bread_poses["left"].quaternion_wxyz


def test_slot_along_does_not_move_container_profile() -> None:
    scene = scene_for_layout(0)
    spec = get_task("task3")
    base = instance_for_probe(spec, scene, BreadShift())
    ignored = instance_for_probe(spec, scene, BreadShift(slot_along_m=0.004))
    assert base.bread_poses["left"].position_m == ignored.bread_poses["left"].position_m


def test_layout2_falls_back_to_composite_scene_tasks() -> None:
    assert scene_task_ids_for_layout(0) == ("task0", "task1", "task2")
    assert scene_task_ids_for_layout(2) == ("task5", "task6")
    assert "task3" in transfer_task_ids_for_layout(0)
    assert transfer_task_ids_for_layout(2) == ("task5", "task6")


def test_search_steps_include_one_millimetre() -> None:
    assert SEARCH_STEPS_M == (
        -0.016,
        -0.008,
        -0.004,
        -0.002,
        -0.001,
        0.001,
        0.002,
        0.004,
        0.008,
        0.016,
    )


def test_xyz_combo_grid_never_raises_table() -> None:
    assert Z_COMBO_M[0] == 0.0
    assert Z_COMBO_M[-1] == -0.020
    assert all(value <= 0.0 for value in Z_COMBO_M)
    assert XY_COMBO_M[0] == -0.016
    assert XY_COMBO_M[-1] == 0.016
    pose = PoseShift()
    candidates = list(
        _combo_candidates(pose, ("toaster_x", "toaster_y", "table_z"), 0.008)
    )
    assert candidates
    assert all(item.table_z_m <= 0.0 for item in candidates)
    lowered = PoseShift(table_z_m=-0.008)
    lifted = [
        item
        for item in _combo_candidates(
            lowered, ("toaster_x", "table_z"), 0.008
        )
        if item.table_z_m > 0.0
    ]
    assert lifted == []


def test_frozen_bread_matches_shared_search() -> None:
    assert tuple(LAYOUT_BREAD_SHIFTS) == (0, 1, 2, 3, 4)
    assert layout_bread(0) == BreadShift()
    assert layout_bread(1) == BreadShift(container_along_m=-0.003)
    assert layout_bread(2) == BreadShift()
    assert layout_bread(3) == BreadShift(slot_along_m=-0.001, container_along_m=0.007)
    assert layout_bread(4) == BreadShift(slot_along_m=-0.001)
    assert table_z_is_shared() is True
