from __future__ import annotations

import json

import pytest

from tasks.toaster_v2 import cli


def test_catalog_command_uses_dataset_task_ids(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["catalog"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["task_name"] == "toaster_v2"
    assert [task["task_id"] for task in payload["tasks"]] == [
        f"task{index}" for index in range(10)
    ]
    assert payload["tasks"][0]["steps"] == [{"kind": "press_switch", "color": "white"}]
    assert payload["tasks"][3]["task_id"] == "task3"
    assert payload["tasks"][3]["steps"][0]["kind"] == "bread_transfer"


def test_baseline_command_lists_ten_cells(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["baseline"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["quota_total"] == 430
    assert len(payload["baseline_cases"]) == 10
    assert payload["baseline_cases"][0] == {
        "layout_id": 0,
        "task_id": "task3",
        "quota": 11,
    }
