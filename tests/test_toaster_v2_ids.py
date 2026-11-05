from __future__ import annotations

import pytest

from tasks.toaster_v2.catalog import is_covered
from tasks.toaster_v2.ids import (
    LAYOUT_EPISODE_RANGES,
    REAL_DATASET_QUOTA,
    TASK_IDS,
    covered_quota_cases,
    layout_id_for_episode,
    quota_total,
)


def test_quota_covers_all_430_real_episodes() -> None:
    assert quota_total() == 430
    assert sum(count for _, _, count in covered_quota_cases()) == 430
    task_totals = {task_id: 0 for task_id in TASK_IDS}
    for layout_id, tasks in REAL_DATASET_QUOTA.items():
        for task_id, count in tasks.items():
            assert is_covered(layout_id, task_id)
            task_totals[task_id] += count
    assert task_totals == {
        "task0": 40,
        "task1": 40,
        "task2": 60,
        "task3": 50,
        "task4": 50,
        "task5": 50,
        "task6": 50,
        "task7": 50,
        "task8": 20,
        "task9": 20,
    }


def test_layout_episode_ranges_partition_the_dataset() -> None:
    owned = []
    for layout_id, ranges in LAYOUT_EPISODE_RANGES.items():
        for start, end in ranges:
            owned.extend(range(start, end + 1))
            for episode in (start, end):
                assert layout_id_for_episode(episode) == layout_id
    assert sorted(owned) == list(range(430))
    assert len(owned) == 430
    assert len(set(owned)) == 430
    assert layout_id_for_episode(172) == 4
    assert layout_id_for_episode(171) == 2
    assert layout_id_for_episode(288) == 1
    with pytest.raises(KeyError, match="outside 0-429"):
        layout_id_for_episode(430)
