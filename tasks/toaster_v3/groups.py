"""Which catalog tasks pin the scene versus the seated slices.

Button, slider, and placement locate the toaster and the box.  A grasp miss is
a bread-seat problem, not a reason to move the furniture.
"""

from __future__ import annotations

from tasks.toaster_v2.ids import REAL_DATASET_LAYOUTS, TASK_IDS

BUTTON_TASK_IDS = ("task0", "task1")
SLIDER_TASK_IDS = ("task2", "task7")
SCENE_TASK_IDS = BUTTON_TASK_IDS + SLIDER_TASK_IDS
PLACE_TASK_IDS = ("task3", "task4", "task8", "task9")
COMPOSITE_TASK_IDS = ("task5", "task6")
TRANSFER_TASK_IDS = PLACE_TASK_IDS + COMPOSITE_TASK_IDS


def _covered(layout_id: int, task_ids: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        task_id for task_id in task_ids if layout_id in REAL_DATASET_LAYOUTS[task_id]
    )


def scene_task_ids_for_layout(layout_id: int) -> tuple[str, ...]:
    """Button and slider cells.  Layouts without any fall back to every cell."""

    covered = _covered(layout_id, SCENE_TASK_IDS)
    if covered:
        return covered
    return tuple(task_id for task_id in TASK_IDS if layout_id in REAL_DATASET_LAYOUTS[task_id])


def place_task_ids_for_layout(layout_id: int) -> tuple[str, ...]:
    """Placement cells, including composites that end in a transfer."""

    covered = _covered(layout_id, TRANSFER_TASK_IDS)
    if covered:
        return covered
    return scene_task_ids_for_layout(layout_id)


def transfer_task_ids_for_layout(layout_id: int) -> tuple[str, ...]:
    return place_task_ids_for_layout(layout_id)


__all__ = [
    "BUTTON_TASK_IDS",
    "COMPOSITE_TASK_IDS",
    "PLACE_TASK_IDS",
    "SCENE_TASK_IDS",
    "SLIDER_TASK_IDS",
    "TRANSFER_TASK_IDS",
    "place_task_ids_for_layout",
    "scene_task_ids_for_layout",
    "transfer_task_ids_for_layout",
]
