from __future__ import annotations

import pytest

from tasks.toaster_v2.catalog import is_covered, validate_catalog
from tasks.toaster_v2.ids import (
    BASELINE_CASES,
    CLIP_TASK_NAME,
    LAYOUT_EPISODE_RANGES,
    REAL_DATASET_LAYOUTS,
    REAL_DATASET_QUOTA,
    TASK_IDS,
    clip_stem,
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


def test_clip_stems_use_legacy_catalog_names() -> None:
    assert clip_stem(0, "task3") == "layout0_task0"
    assert clip_stem(1, "task7") == "layout1_task5"
    assert clip_stem(2, "task6") == "layout2_task7"
    assert CLIP_TASK_NAME["task0"] == "task3"
    assert set(CLIP_TASK_NAME) == set(TASK_IDS)
    assert len(set(CLIP_TASK_NAME.values())) == 10


def test_baseline_cells_are_native_and_two_per_layout() -> None:
    assert validate_catalog() == []
    by_layout = {layout_id: [] for layout_id in range(5)}
    for layout_id, task_id in BASELINE_CASES:
        assert layout_id in REAL_DATASET_LAYOUTS[task_id]
        assert REAL_DATASET_QUOTA[layout_id][task_id] > 0
        by_layout[layout_id].append(task_id)
    assert {layout_id: len(tasks) for layout_id, tasks in by_layout.items()} == {
        0: 2,
        1: 2,
        2: 2,
        3: 2,
        4: 2,
    }
    assert by_layout[0] == ["task3", "task6"]
    assert by_layout[1] == ["task3", "task7"]
    assert by_layout[2] == ["task5", "task6"]
    assert by_layout[3] == ["task3", "task4"]
    assert by_layout[4] == ["task3", "task7"]
