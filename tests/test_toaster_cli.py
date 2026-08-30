from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from tasks.toaster import cli, s2
from tasks.toaster.catalog import TASKS, covered_cases
from tasks.toaster.layout import LAYOUT_IDS


def test_catalog_command_prints_task0_through_task9(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["catalog"])
    payload = json.loads(capsys.readouterr().out)
    assert [task["task_id"] for task in payload["tasks"]] == [
        f"task{index}" for index in range(10)
    ]


def test_default_s2_output_uses_five_layout_ten_task_contract() -> None:
    path = s2.default_s2_output_dir(datetime(2026, 8, 21, 19, 7))
    assert path.name == "202608211907_five_layout_ten_tasks_s2"
    assert path.parts[-4:-1] == ("artifacts", "tasks", "toaster")


def test_s2_videos_are_grouped_by_task(tmp_path: Path) -> None:
    preview = s2.case_video_path(tmp_path, "task9", 2)
    assert preview == tmp_path / "videos/task9/layout2_three_view.mp4"
    assert s2.expected_video_paths(preview) == {"three_view": preview}
    assert s2.task_montage_path(tmp_path, "task9", [0, 2]) == (
        tmp_path / "videos/task9/layouts_0_2_three_view_vertical.mp4"
    )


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
        assert output_path == tmp_path / "s2/videos/task2/layout3_three_view.mp4"
        assert save_individual_views is False
        assert save_desk_top_view is False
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

    def fake_montage(payload):
        _, task_id, layout_ids = payload
        return (
            {"task_id": task_id, "layout_ids": list(layout_ids), "passed": True},
            {
                "decode_ok": True,
                "view": "task_layouts_vertical",
                "task_id": task_id,
                "layout_id": None,
                "layout_ids": list(layout_ids),
            },
        )

    monkeypatch.setattr(s2, "validate_task", fake_validate)
    monkeypatch.setattr(s2, "run_task_probe", fake_probe)
    monkeypatch.setattr(s2, "_validate_task_videos", fake_video_validation)
    monkeypatch.setattr(s2, "_build_task_montage", fake_montage)

    report = s2.run_s2_validation(
        tmp_path / "s2",
        task_ids=["task2"],
        layout_ids=[3],
        settle_steps=12,
        max_workers=1,
    )

    assert calls == [("task2", 3)]
    assert report["selected_checks_passed"] is True
    assert report["automatic_checks_passed"] is False
    assert report["counts"]["cases_passed"] == 1
    assert report["counts"]["videos_decoded"] == 2
    assert report["counts"]["case_videos_total"] == 1
    assert report["counts"]["task_montages_total"] == 1
    assert report["parallelism"]["actual_case_workers"] == 1
    snapshot = json.loads((tmp_path / "s2/config_snapshot.json").read_text())
    assert snapshot["arm_dynamics"]["source"] == "SO101_menagerie_asset"
    assert set(snapshot["arm_dynamics"]["joints"]) == {
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    }
    for dynamics in snapshot["arm_dynamics"]["joints"].values():
        assert dynamics == {
            "actuator_kp": pytest.approx(998.22),
            "actuator_kv": pytest.approx(2.731),
            "joint_damping": pytest.approx(0.60),
        }


def test_full_matrix_covers_only_the_recorded_layout_task_pairs(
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
            [
                {
                    "decode_ok": True,
                    "task_id": task_id,
                    "layout_id": layout_id,
                }
                for _ in s2.VIDEO_VIEWS
            ],
        ),
    )
    monkeypatch.setattr(
        s2,
        "_build_task_montage",
        lambda payload: (
            {
                "task_id": payload[1],
                "layout_ids": list(payload[2]),
                "passed": True,
            },
            {
                "decode_ok": True,
                "task_id": payload[1],
                "layout_id": None,
                "layout_ids": list(payload[2]),
            },
        ),
    )

    report = s2.run_s2_validation(tmp_path / "full", max_workers=1)
    covered = len(covered_cases())
    assert covered == 31 < len(LAYOUT_IDS) * len(TASKS)
    assert report["counts"]["cases_total"] == covered
    assert len(report["skipped_cases"]) == len(LAYOUT_IDS) * len(TASKS) - covered
    assert report["automatic_checks_passed"] is True
    assert report["next_stage_allowed"] is False
    assert report["next_stage_blocker"] == "manual multi-view review"
    assert report["counts"]["case_videos_total"] == covered
    assert report["counts"]["task_montages_total"] == len(TASKS)
    assert report["counts"]["videos_total"] == covered + len(TASKS)


def test_selecting_an_unrecorded_pair_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no real-dataset coverage"):
        s2.run_s2_validation(
            tmp_path / "uncovered", task_ids=["task5"], layout_ids=[0]
        )


def test_duplicate_case_selection_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="task selection contains duplicates"):
        s2.run_s2_validation(tmp_path / "tasks", task_ids=["task2", "task2"])
    with pytest.raises(ValueError, match="layout selection contains duplicates"):
        s2.run_s2_validation(tmp_path / "layouts", layout_ids=[1, 1])


@pytest.mark.parametrize("max_workers", [0, 41])
def test_s2_rejects_workers_outside_hard_limit(
    tmp_path: Path,
    max_workers: int,
) -> None:
    with pytest.raises(ValueError, match="max_workers must be in"):
        s2.run_s2_validation(tmp_path / f"workers_{max_workers}", max_workers=max_workers)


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

    def fake_s2(output_dir, *, task_ids, layout_ids, max_workers):
        captured.update(
            output_dir=output_dir,
            task_ids=task_ids,
            layout_ids=layout_ids,
            max_workers=max_workers,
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
        "max_workers": 40,
    }
