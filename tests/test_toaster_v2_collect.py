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
