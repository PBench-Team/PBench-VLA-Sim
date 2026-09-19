from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tasks.toaster_v2.collection.plan import (
    SOURCE_PERTURBED,
    SOURCE_STITCHED,
    SOURCE_WHOLE,
    build_plan,
    load_plan,
)
from tasks.toaster_v2.ids import REAL_DATASET_QUOTA
from tasks.toaster_v2.replay.clips import Anchor, RealClip


def _whole(layout_id: int, task_id: str, episodes: list[int]) -> list[dict]:
    return [
        {
            "layout_id": layout_id,
            "task_id": task_id,
            "episode": episode,
            "rank": [0.0, float(episode), 0.0, 0.0, 0.0],
            "reasons": [],
        }
        for episode in episodes
    ]


def _stitched_case(
    layout_id: int,
    task_id: str,
    episode: int,
    *,
    success: bool = True,
    accepted: bool | None = None,
    bridge: str = "direct",
) -> dict:
    return {
        "layout_id": layout_id,
        "task_id": task_id,
        "episode": episode,
        "success": success,
        "accepted": success if accepted is None else accepted,
        "sources": [
            {
                "source_task": task_id,
                "episode": 10,
                "step_index": 0,
                "bridge": bridge,
            },
            {
                "source_task": task_id,
                "episode": 20,
                "step_index": 1,
                "bridge": bridge,
            },
        ],
    }


def test_plan_caps_a_cell_at_quota_and_keeps_backups() -> None:
    quota = int(REAL_DATASET_QUOTA[0]["task1"])
    episodes = list(range(quota + 5))
    plan = build_plan({"accepted_cases": _whole(0, "task1", episodes)})
    cell = next(row for row in plan.cells if row.layout_id == 0 and row.task_id == "task1")
    assert len(cell.primaries) == quota
    assert len(cell.backups) == 5
    assert all(row.source == SOURCE_WHOLE for row in cell.primaries)
    assert [row.episode for row in cell.primaries] == episodes[:quota]


def test_plan_fills_with_stitched_after_whole_clips() -> None:
    whole = _whole(1, "task3", [122, 123, 124, 125, 126])
    stitch = {
        "cases": [
            _stitched_case(1, "task3", 1_100_000 + index)
            for index in range(10)
        ]
        + [_stitched_case(1, "task3", 1_199_999, success=False, accepted=False)]
        + [_stitched_case(1, "task3", 1_188_888, success=True, accepted=False)]
    }
    plan = build_plan({"accepted_cases": whole}, stitch, layout_ids=(1,), task_ids=("task3",))
    cell = plan.cells[0]
    quota = int(REAL_DATASET_QUOTA[1]["task3"])
    assert cell.quota == quota
    assert [row.source for row in cell.primaries[:5]] == [SOURCE_WHOLE] * 5
    assert [row.source for row in cell.primaries[5:]] == [SOURCE_STITCHED] * (quota - 5)
    assert cell.primaries[5].sources
    episodes = {row.episode for row in cell.primaries + cell.backups}
    assert 1_199_999 not in episodes
    assert 1_188_888 in episodes


def test_plan_includes_dirty_completeness_passers_after_clean_rank() -> None:
    screen = {
        "accepted_cases": _whole(0, "task1", [1, 2]),
        "rejected_cases": [
            {
                "layout_id": 0,
                "task_id": "task1",
                "episode": 9,
                "rank": [1.0, 20.0, 0.0, 0.0, 0.0],
                "reasons": ["arm_collision"],
            }
        ],
    }
    plan = build_plan(screen, layout_ids=(0,), task_ids=("task1",))
    cell = plan.cells[0]
    assert [row.episode for row in cell.primaries[:3]] == [1, 2, 9]


def test_plan_uses_perturbations_only_after_whole_and_stitched() -> None:
    whole = _whole(0, "task3", [60])
    synthetic = {
        "cases": [
            _stitched_case(0, "task3", 1_000_001),
            {
                "layout_id": 0,
                "task_id": "task3",
                "episode": 500_000_001,
                "source": "perturbed",
                "success": True,
                "accepted": True,
                "sources": [
                    {
                        "source_task": "task3",
                        "episode": 60,
                        "method": "uniform_contact_tool_shift_v1",
                        "tool_shift_mm": [2.0, 0.0],
                    }
                ],
            },
        ]
    }
    plan = build_plan(
        {"accepted_cases": whole},
        synthetic,
        layout_ids=(0,),
        task_ids=("task3",),
    )
    assert [row.source for row in plan.cells[0].primaries[:3]] == [
        SOURCE_WHOLE,
        SOURCE_STITCHED,
        SOURCE_PERTURBED,
    ]


def test_collection_reconstructs_a_perturbed_candidate(monkeypatch) -> None:
    from tasks.toaster_v2.collection import runner

    mother = RealClip(
        episode=60,
        layout=0,
        task="task3",
        fps=30,
        anchors=(Anchor(20, "toaster", (0.12, 0.33), "mechanism"),),
        joints_rad=np.zeros((40, 6)),
        bias_m={},
    )
    monkeypatch.setattr(runner, "clip_for_episode", lambda *_args: mother)
    clip = runner.reconstruct_clip(
        {
            "layout_id": 0,
            "task_id": "task3",
            "episode": 500_000_001,
            "source": SOURCE_PERTURBED,
            "sources": [
                {
                    "source_task": "task3",
                    "episode": 60,
                    "method": "uniform_contact_tool_shift_v1",
                    "tool_shift_mm": [2.0, 0.0],
                }
            ],
        }
    )
    assert clip.anchors[0].object_xy_m == (0.118, 0.33)


def test_plan_merges_two_stitch_summaries_and_drops_duplicate_episodes(
    tmp_path: Path,
) -> None:
    screen = tmp_path / "screen.json"
    screen.write_text(
        json.dumps({"accepted_cases": _whole(1, "task3", [122, 123])}) + "\n",
        encoding="utf-8",
    )
    first = tmp_path / "same.json"
    first.write_text(
        json.dumps(
            {
                "cases": [
                    _stitched_case(1, "task3", 1_100_001, success=True),
                    _stitched_case(1, "task3", 1_100_002, success=True),
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    second = tmp_path / "cross.json"
    second.write_text(
        json.dumps(
            {
                "cases": [
                    _stitched_case(1, "task3", 1_100_002, success=True),
                    _stitched_case(1, "task3", 1_100_003, success=True),
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    plan = load_plan(screen, [first, second], layout_ids=(1,), task_ids=("task3",))
    episodes = [row.episode for row in plan.primaries if row.source == SOURCE_STITCHED]
    assert episodes == [1_100_001, 1_100_002, 1_100_003]
    assert plan.planned == 5


def test_plan_limit_takes_the_first_cells_in_layout_order() -> None:
    screen = {"accepted_cases": _whole(0, "task1", list(range(20))) + _whole(0, "task2", list(range(20)))}
    plan = build_plan(screen, layout_ids=(0,), task_ids=("task1", "task2"), limit=3)
    assert plan.planned == 3
    assert [row.task_id for row in plan.primaries] == ["task1", "task1", "task1"]
    task2 = next(row for row in plan.cells if row.task_id == "task2")
    assert task2.primaries == ()
    assert task2.backups == ()


def _diversity_case(episode: int, first: int, second: int, *, clean=True, bridge="direct"):
    row = _stitched_case(3, "task4", episode, bridge=bridge)
    row["clean"] = clean
    row["sources"][0]["episode"] = first
    row["sources"][1]["episode"] = second
    return row


def _diversity_plan(rows, *, limit=None, whole=None):
    return build_plan(
        {"accepted_cases": whole or []}, {"cases": rows},
        layout_ids=(3,), task_ids=("task4",), limit=limit,
    )


def test_equal_quality_balances_both_step_sources() -> None:
    rows = [_diversity_case(100, 10, 20), _diversity_case(101, 10, 21),
            _diversity_case(102, 11, 22), _diversity_case(103, 12, 20)]
    plan = _diversity_plan(rows, limit=3)
    assert [r.episode for r in plan.primaries] == [100, 102, 101]


def test_quality_precedes_source_diversity() -> None:
    rows = [_diversity_case(100, 10, 20), _diversity_case(101, 10, 21),
            _diversity_case(1, 11, 22, clean=False)]
    assert [r.episode for r in _diversity_plan(rows).primaries] == [100, 101, 1]


def test_bridge_variants_share_combination_but_remain_available() -> None:
    rows = [_diversity_case(100, 10, 20),
            _diversity_case(101, 10, 20, bridge="native"),
            _diversity_case(102, 10, 21)]
    plan = _diversity_plan(rows, limit=2)
    assert [r.episode for r in plan.primaries] == [100, 102]
    assert [r.episode for r in plan.cells[0].backups] == [101]
    assert _diversity_plan(rows).planned == 3


def test_clean_duplicate_still_precedes_dirty_novel_combination() -> None:
    rows = [_diversity_case(100, 10, 20),
            _diversity_case(101, 10, 20, bridge="native"),
            _diversity_case(1, 11, 21, clean=False)]
    assert [r.episode for r in _diversity_plan(rows).primaries] == [100, 101, 1]


def test_clean_stitch_precedes_dirty_whole_clip() -> None:
    whole = _whole(3, "task4", [10])
    whole[0]["clean"] = False
    rows = [_diversity_case(100, 11, 20)]
    assert [r.episode for r in _diversity_plan(rows, whole=whole).primaries] == [
        100,
        10,
    ]


def test_clean_only_excludes_dirty_candidates_and_reports_shortfall() -> None:
    whole = _whole(3, "task4", [10, 11])
    whole[1]["clean"] = False
    plan = build_plan(
        {"accepted_cases": whole},
        layout_ids=(3,),
        task_ids=("task4",),
        clean_only=True,
    )
    assert [row.episode for row in plan.primaries] == [10]
    assert plan.clean_only is True
    assert plan.to_dict()["cells"][0]["shortfall"] == plan.cells[0].quota - 1


def test_diversity_order_is_input_independent_and_limit_is_prefix() -> None:
    rows = [_diversity_case(100 + i, 10 + i // 3, 20 + i % 3) for i in range(9)]
    full = _diversity_plan(rows)
    reversed_plan = _diversity_plan(list(reversed(rows)))
    limited = _diversity_plan(rows, limit=4)
    assert full.primaries == reversed_plan.primaries
    assert limited.primaries == full.primaries[:4]
    assert limited.cells[0].backups == full.primaries[4:]


def test_clean_candidates_precede_dirty_whole_even_when_it_is_a_mother() -> None:
    rows = [_diversity_case(100, 10, 20), _diversity_case(101, 11, 21)]
    whole = _whole(3, "task4", [10])
    whole[0]["clean"] = False
    plan = _diversity_plan(rows, whole=whole)
    assert [r.episode for r in plan.primaries] == [100, 101, 10]


def test_whole_quality_rank_is_not_replaced_by_diversity() -> None:
    whole = _whole(3, "task4", [20, 10])
    whole[0]["rank"] = [-1.0]
    whole[1]["rank"] = [0.0]
    assert [r.episode for r in _diversity_plan([], whole=whole).primaries] == [20, 10]


def test_perturbations_balance_mothers_before_variants() -> None:
    rows = []
    for episode, mother in [(100, 10), (101, 10), (102, 11)]:
        row = _diversity_case(episode, mother, 20)
        row["source"] = SOURCE_PERTURBED
        row["sources"] = [{"source_task": "task4", "episode": mother,
                           "tool_shift_mm": [float(episode - 100), 0.0]}]
        rows.append(row)
    assert [r.episode for r in _diversity_plan(rows).primaries] == [100, 102, 101]


def test_collect_dry_run_writes_the_plan(tmp_path: Path, capsys) -> None:
    screen = tmp_path / "screen.json"
    screen.write_text(
        json.dumps({"accepted_cases": _whole(3, "task0", [221, 222, 223, 224])}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "dataset"
    from tasks.toaster_v2 import cli

    cli.main(
        [
            "collect",
            "--screen",
            str(screen),
            "--layout",
            "3",
            "--task",
            "task0",
            "--dry-run",
            "--output-dir",
            str(out),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["planned"] == 4
    written = json.loads((out / "collection_plan.json").read_text(encoding="utf-8"))
    assert written["planned"] == 4
    loaded = load_plan(screen, layout_ids=(3,), task_ids=("task0",))
    assert loaded.planned == 4


def test_tier_ranks_clean_and_replayable_above_the_rest() -> None:
    from tasks.toaster_v2.collection.runner import episode_tier

    assert episode_tier(True, clean=True, actions_ok=True) == 1
    assert episode_tier(True, clean=False, actions_ok=True) == 2
    assert episode_tier(True, clean=True, actions_ok=False) == 3
    assert episode_tier(True, clean=False, actions_ok=False) == 4
    assert episode_tier(False, clean=True, actions_ok=True) is None


def test_tiered_selection_prefers_tier_then_distinct_mothers() -> None:
    from tasks.toaster_v2.collection.runner import tiered_selection

    rows = [
        {"tier": 1, "task_id": "task3", "episode": 7},
        {"tier": 1, "task_id": "task3", "episode": 7},
        {"tier": 1, "task_id": "task3", "episode": 9},
        {"tier": 2, "task_id": "task3", "episode": 11},
        {"tier": 4, "task_id": "task3", "episode": 13},
    ]
    picked = tiered_selection(rows, 3)
    assert [row["episode"] for row in picked] == [7, 9, 7]
    # A tier never yields to diversity in a worse tier.
    assert all(row["tier"] == 1 for row in picked)


def test_tiered_selection_falls_through_to_completed_only() -> None:
    from tasks.toaster_v2.collection.runner import tiered_selection

    rows = [
        {"tier": 3, "task_id": "task9", "episode": 1},
        {"tier": 4, "task_id": "task9", "episode": 2},
        {"tier": 2, "task_id": "task9", "episode": 3},
    ]
    assert [row["tier"] for row in tiered_selection(rows, 3)] == [2, 3, 4]


def test_stitched_episodes_are_distinct_when_their_step_sources_differ() -> None:
    from tasks.toaster_v2.collection.runner import tiered_selection

    def stitched(*episodes: int) -> dict[str, object]:
        return {
            "tier": 1,
            "task_id": "task5",
            "episode": 1_000_000 + episodes[0],
            "sources": [
                {"source_task": "task5", "episode": episode} for episode in episodes
            ],
        }

    rows = [stitched(1, 2), stitched(1, 2), stitched(1, 3)]
    picked = tiered_selection(rows, 2)
    assert [row["sources"][1]["episode"] for row in picked] == [2, 3]


def test_tiered_rejects_clean_only() -> None:
    import pytest

    from tasks.toaster_v2.collection.runner import run_collect

    with pytest.raises(ValueError, match="tiered"):
        run_collect(Path("missing.json"), clean_only=True, tiered=True)
