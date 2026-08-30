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
    assert payload["limits_mm"] == {"xy": 20.0, "table_z": 15.0}
    assert "shared_table_z_mm" in payload
    assert [row["layout_id"] for row in payload["layouts"]] == [0, 1, 2, 3, 4]
    for row in payload["layouts"]:
        frozen = row["frozen"]
        assert len(frozen["toaster_xy_mm"]) == 2
        assert abs(frozen["table_z_mm"]) <= 15.0
        bread = row["bread"]
        assert bread["slot_along_mm"] == 0.0
        assert bread["container_along_mm"] == 0.0
        residual = row["furniture_from_residual"]
        assert len(residual["toaster_xy_mm"]) == 2
        assert len(residual["container_xy_mm"]) == 2
        assert abs(residual["table_z_mm"]) <= 15.0
        fit = row["furniture_from_fit"]
        assert abs(fit["table_z_mm"]) <= 15.0
