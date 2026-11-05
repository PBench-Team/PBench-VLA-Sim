"""toaster_v21 identity: episode ranges, task ids, and quotas.

Task ids in this package are the dataset ``task_index`` values.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

LAYOUT_IDS = (0, 1, 2, 3, 4)
TASK_IDS = tuple(f"task{index}" for index in range(10))

# Inclusive episode ranges that belong to each numbered layout.  layout1 is
# two blocks because the operator returned to that table after layout3.
LAYOUT_EPISODE_RANGES: Mapping[int, tuple[tuple[int, int], ...]] = MappingProxyType(
    {
        0: ((0, 121),),
        1: ((122, 148), (288, 429)),
        2: ((149, 171),),
        3: ((221, 287),),
        4: ((172, 220),),
    }
)

# Dataset task_index -> layouts that actually have episodes.
REAL_DATASET_LAYOUTS: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "task0": (0, 1, 3, 4),
        "task1": (0, 1, 3, 4),
        "task2": (0, 1),
        "task3": (0, 1, 3, 4),
        "task4": (0, 1, 3, 4),
        "task5": (0, 1, 2, 4),
        "task6": (0, 1, 2),
        "task7": (1, 4),
        "task8": (1, 3),
        "task9": (1, 3),
    }
)

# 430-episode quota copied from toaster_v21.  Counts are the target distribution
# for simulation, not the size of the current clean-clip pool.
REAL_DATASET_QUOTA: Mapping[int, Mapping[str, int]] = MappingProxyType(
    {
        0: MappingProxyType(
            {
                "task0": 20,
                "task1": 20,
                "task2": 20,
                "task3": 11,
                "task4": 10,
                "task5": 21,
                "task6": 20,
            }
        ),
        1: MappingProxyType(
            {
                "task0": 9,
                "task1": 10,
                "task2": 40,
                "task3": 12,
                "task4": 10,
                "task5": 11,
                "task6": 16,
                "task7": 41,
                "task8": 10,
                "task9": 10,
            }
        ),
        2: MappingProxyType({"task5": 9, "task6": 14}),
        3: MappingProxyType(
            {
                "task0": 4,
                "task1": 3,
                "task3": 20,
                "task4": 20,
                "task8": 10,
                "task9": 10,
            }
        ),
        4: MappingProxyType(
            {
                "task0": 7,
                "task1": 7,
                "task3": 7,
                "task4": 10,
                "task5": 9,
                "task7": 9,
            }
        ),
    }
)

DATASET_TASK_INDEX: Mapping[str, int] = MappingProxyType(
    {task_id: int(task_id.removeprefix("task")) for task_id in TASK_IDS}
)


def layout_id_for_episode(episode: int) -> int:
    """Return the numbered layout that owns this toaster_v21 episode."""

    if isinstance(episode, bool) or not isinstance(episode, int):
        raise KeyError(f"unknown toaster_v21 episode {episode!r}")
    for layout_id, ranges in LAYOUT_EPISODE_RANGES.items():
        for start, end in ranges:
            if start <= episode <= end:
                return layout_id
    raise KeyError(f"toaster_v21 episode {episode} is outside 0-429")


def quota_total() -> int:
    return sum(sum(tasks.values()) for tasks in REAL_DATASET_QUOTA.values())


def covered_quota_cases() -> tuple[tuple[int, str, int], ...]:
    """Every ``(layout_id, task_id, count)`` in catalog order."""

    rows: list[tuple[int, str, int]] = []
    for task_id in TASK_IDS:
        for layout_id in REAL_DATASET_LAYOUTS[task_id]:
            rows.append(
                (layout_id, task_id, int(REAL_DATASET_QUOTA[layout_id][task_id]))
            )
    return tuple(rows)


__all__ = [
    "DATASET_TASK_INDEX",
    "LAYOUT_EPISODE_RANGES",
    "LAYOUT_IDS",
    "REAL_DATASET_LAYOUTS",
    "REAL_DATASET_QUOTA",
    "TASK_IDS",
    "covered_quota_cases",
    "layout_id_for_episode",
    "quota_total",
]
