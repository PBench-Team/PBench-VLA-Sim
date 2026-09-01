from __future__ import annotations

import json

import pytest

from tasks.toaster_v3 import cli


def test_catalog_command_keeps_dataset_ids(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["catalog"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["task_name"] == "toaster_v3"
    assert payload["alignment_method"] == "furniture_and_table_pose"
    assert [task["task_id"] for task in payload["tasks"]] == [
        f"task{index}" for index in range(10)
    ]
    assert len(payload["baseline_cases"]) == 10
    assert len(payload["covered_cases"]) == 31


def test_propose_command_lists_five_shared_shifts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["propose"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["task_name"] == "toaster_v3"
    assert payload["limits_mm"] == {
        "xy": 40.0,
        "table_z_min": -20.0,
        "table_z_max": 0.0,
    }
    assert payload["shared_table_z_mm"] == 0.0
    assert payload["table_z_is_shared"] is True
    assert [row["layout_id"] for row in payload["layouts"]] == [0, 1, 2, 3, 4]
    expected_bread = {
        0: (0.0, 0.0),
        1: (0.0, -3.0),
        2: (0.0, 0.0),
        3: (-1.0, 7.0),
        4: (-1.0, 0.0),
    }
    for row in payload["layouts"]:
        frozen = row["frozen"]
        assert len(frozen["toaster_xy_mm"]) == 2
        assert frozen["table_z_mm"] == 0.0
        bread = row["bread"]
        slot, container = expected_bread[row["layout_id"]]
        assert bread["slot_along_mm"] == slot
        assert bread["container_along_mm"] == container
        residual = row["furniture_from_residual"]
        assert len(residual["toaster_xy_mm"]) == 2
        assert len(residual["container_xy_mm"]) == 2
        assert residual["table_z_mm"] <= 0.0
        assert residual["table_z_mm"] >= -20.0
        fit = row["furniture_from_fit"]
        assert fit["table_z_mm"] <= 0.0
        assert fit["table_z_mm"] >= -20.0


def test_search_parser_allows_32_workers() -> None:
    args = cli._build_parser().parse_args(
        ["search", "--scope", "covered", "--max-workers", "32"]
    )
    assert args.max_workers == 32


def test_search_parser_accepts_xy_refine_flags() -> None:
    args = cli._build_parser().parse_args(
        [
            "search",
            "--scope",
            "covered",
            "--trajectories",
            "3",
            "--skip-table-z",
            "--no-bread",
        ]
    )
    assert args.skip_table_z is True
    assert args.no_bread is True
