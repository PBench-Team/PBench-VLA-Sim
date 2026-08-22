from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import pytest

from tasks.toaster import cli, s2
from tasks.toaster.catalog import TASKS


def test_catalog_command_prints_task0_through_task9(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["catalog"])
    payload = json.loads(capsys.readouterr().out)
    assert [task["task_id"] for task in payload["tasks"]] == [
        f"task{index}" for index in range(10)
    ]


def test_default_s2_output_uses_four_layout_ten_task_contract() -> None:
    path = s2.default_s2_output_dir(datetime(2026, 8, 21, 19, 7))
    assert path.name == "202608211907_four_layout_ten_tasks_s2"
    assert path.parts[-4:-1] == ("artifacts", "tasks", "toaster")


def test_expected_video_paths_include_diagnostic_top_view(tmp_path: Path) -> None:
    preview = tmp_path / "attempt_01_preview.mp4"
    assert s2.expected_video_paths(preview) == {
        "preview": preview,
        "wrist": tmp_path / "attempt_01_preview_wrist.mp4",
        "left_rear": tmp_path / "attempt_01_preview_left_rear.mp4",
        "right_rear": tmp_path / "attempt_01_preview_right_rear.mp4",
        "desk_top": tmp_path / "attempt_01_preview_desk_top.mp4",
    }


def test_selected_s2_case_forwards_layout_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int]] = []

    class StaticReport:
        def to_dict(self) -> dict[str, bool]:
            return {"passed": True}

    def fake_validate(spec, *, settle_steps, scene):
        assert settle_steps == 12
        assert spec.task_id == "task2"
        return StaticReport()

    def fake_probe(
        task_id,
        *,
        layout_id,
        output_path,
        save_individual_views,
        save_desk_top_view,
    ):
        calls.append((task_id, layout_id))
        assert output_path.name == "attempt_01_preview.mp4"
        assert save_individual_views is True
        assert save_desk_top_view is True
        return {"success": True}

    def fake_video_validation(task_id, layout_id, paths, *, output_dir):
        assert task_id == "task2"
        assert layout_id == 3
        assert set(paths) == set(s2.VIDEO_VIEWS)
        return (
            {"passed": True, "frame_count": 10},
            [
                {
                    "decode_ok": True,
                    "view": view,
                    "task_id": task_id,
                    "layout_id": layout_id,
                }
                for view in s2.VIDEO_VIEWS
            ],
        )

    monkeypatch.setattr(s2, "validate_task", fake_validate)
    monkeypatch.setattr(s2, "run_task_probe", fake_probe)
    monkeypatch.setattr(s2, "_validate_task_videos", fake_video_validation)

    report = s2.run_s2_validation(
        tmp_path / "s2",
        task_ids=["task2"],
        layout_ids=[3],
        settle_steps=12,
    )

    assert calls == [("task2", 3)]
    assert report["selected_checks_passed"] is True
    assert report["automatic_checks_passed"] is False
    assert report["counts"]["cases_passed"] == 1
    assert report["counts"]["videos_decoded"] == 5


def test_full_matrix_is_four_layouts_by_ten_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StaticReport:
        def to_dict(self) -> dict[str, bool]:
            return {"passed": True}

    monkeypatch.setattr(s2, "validate_task", lambda *args, **kwargs: StaticReport())
    monkeypatch.setattr(
        s2,
        "run_task_probe",
        lambda *args, **kwargs: {"success": True},
    )
    monkeypatch.setattr(
        s2,
        "_validate_task_videos",
        lambda task_id, layout_id, paths, *, output_dir: (
            {"passed": True, "frame_count": 10},
            [{"decode_ok": True} for _ in s2.VIDEO_VIEWS],
        ),
    )

    report = s2.run_s2_validation(tmp_path / "full")
    assert report["counts"]["cases_total"] == 4 * len(TASKS) == 40
    assert report["automatic_checks_passed"] is True
    assert report["next_stage_allowed"] is False
    assert report["next_stage_blocker"] == "manual multi-view review"


def test_duplicate_case_selection_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="task selection contains duplicates"):
        s2.run_s2_validation(tmp_path / "tasks", task_ids=["task2", "task2"])
    with pytest.raises(ValueError, match="layout selection contains duplicates"):
        s2.run_s2_validation(tmp_path / "layouts", layout_ids=[1, 1])


def test_cli_probe_requires_and_forwards_layout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_probe(task_id, **kwargs):
        captured.update(task_id=task_id, **kwargs)
        return {"success": True}

    monkeypatch.setattr("tasks.toaster.expert.probe.run_task_probe", fake_probe)
    cli.main(["probe", "--task", "task3", "--layout", "2"])
    assert json.loads(capsys.readouterr().out)["success"] is True
    assert captured == {
        "task_id": "task3",
        "layout_id": 2,
        "output_path": None,
        "save_individual_views": False,
    }


def test_cli_s2_forwards_task_and_layout_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_s2(output_dir, *, task_ids, layout_ids):
        captured.update(
            output_dir=output_dir,
            task_ids=task_ids,
            layout_ids=layout_ids,
        )
        return {
            "selected_checks_passed": True,
            "automatic_checks_passed": False,
        }

    monkeypatch.setattr(s2, "run_s2_validation", fake_s2)
    output = tmp_path / "s2"
    cli.main(
        [
            "s2",
            "--task",
            "task2",
            "--task",
            "task4",
            "--layout",
            "1",
            "--layout",
            "3",
            "--output-dir",
            str(output),
        ]
    )
    assert json.loads(capsys.readouterr().out)["selected_checks_passed"] is True
    assert captured == {
        "output_dir": output,
        "task_ids": ["task2", "task4"],
        "layout_ids": [1, 3],
    }
