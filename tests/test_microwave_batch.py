from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from tasks.microwave import batch, cli
from tasks.microwave.catalog import TASKS


def test_default_output_dir_uses_microwave_iteration_contract() -> None:
    output = batch.default_output_dir(datetime(2026, 8, 24, 14, 5))

    assert output.name == "202608241405_parallel_review"
    assert output.parts[-4:-1] == ("artifacts", "tasks", "microwave")


def test_parallel_subset_writes_one_three_view_video_per_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Path, bool]] = []

    def fake_probe(task_id, *, output_path, save_individual_views):
        calls.append((task_id, output_path, save_individual_views))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"video")
        return {
            "success": True,
            "execution_checks_passed": True,
            "task_id": task_id,
        }

    def fake_inspect(path, *, output_dir):
        return {
            "path": str(path.relative_to(output_dir)),
            "exists": True,
            "bytes": 5,
            "frame_count": 10,
            "duration_s": 0.4,
            "decode_ok": True,
            "decode_error": None,
        }

    monkeypatch.setattr(batch, "run_task_probe", fake_probe)
    monkeypatch.setattr(batch, "_inspect_video", fake_inspect)
    output = tmp_path / "review"
    report = batch.run_parallel_probes(
        output,
        task_ids=["open_door", "pull_drawer"],
        max_workers=1,
    )

    assert calls == [
        ("open_door", output / "videos/open_door_three_view.mp4", False),
        ("pull_drawer", output / "videos/pull_drawer_three_view.mp4", False),
    ]
    assert report["execution_checks_passed"] is True
    assert report["manual_review_status"] == "required"
    assert report["parallelism"]["actual_workers"] == 1
    assert report["counts"] == {
        "tasks_passed": 2,
        "tasks_total": 2,
        "videos_decoded": 2,
        "videos_total": 2,
    }
    assert report["videos"] == {
        "open_door": "videos/open_door_three_view.mp4",
        "pull_drawer": "videos/pull_drawer_three_view.mp4",
    }
    config = json.loads((output / "config_snapshot.json").read_text())
    assert config["video_contract"]["camera_roles_left_to_right"] == [
        "wrist",
        "left_rear",
        "right_rear",
    ]
    assert len((output / "results.jsonl").read_text().splitlines()) == 2
    assert json.loads((output / "validation_report.json").read_text()) == report


def test_parallel_selection_defaults_to_all_catalog_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected: list[str] = []

    def fake_case(payload):
        case_index, output_dir, task_id = payload
        selected.append(task_id)
        return case_index, {
            "case_index": case_index,
            "task_id": task_id,
            "video": {
                "path": str(
                    batch.task_video_path(Path(output_dir), task_id).relative_to(
                        output_dir
                    )
                ),
                "decode_ok": True,
            },
            "passed": True,
        }

    monkeypatch.setattr(batch, "_run_case", fake_case)
    report = batch.run_parallel_probes(tmp_path / "all", max_workers=1)

    expected = [task.task_id for task in TASKS]
    assert selected == expected
    assert report["selected_task_ids"] == expected


def test_parallel_selection_resolves_benchmark_task_aliases() -> None:
    assert batch._selected_task_ids(["task5", "task6", "task9", "task10"]) == (
        "open_door_then_pull_drawer",
        "push_drawer_then_close_door",
        "turn_knob_right_to_left_then_open_door_then_pull_drawer",
        (
            "place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_"
            "turn_knob_left_to_right"
        ),
    )


def test_parallel_selection_rejects_duplicates_and_invalid_workers(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="duplicates"):
        batch.run_parallel_probes(
            tmp_path / "duplicates",
            task_ids=["open_door", "open_door"],
        )
    with pytest.raises(ValueError, match="max_workers must be in"):
        batch.run_parallel_probes(tmp_path / "workers", max_workers=8)


def test_cli_forwards_partial_task_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_parallel(output_dir, *, task_ids, max_workers):
        captured.update(
            output_dir=output_dir,
            task_ids=task_ids,
            max_workers=max_workers,
        )
        return {"execution_checks_passed": True}

    monkeypatch.setattr(batch, "run_parallel_probes", fake_parallel)
    output = tmp_path / "subset"
    cli.main(
        [
            "--task",
            "open_door",
            "--task",
            "pull_drawer",
            "--output-dir",
            str(output),
            "--max-workers",
            "2",
        ]
    )

    assert json.loads(capsys.readouterr().out)["execution_checks_passed"] is True
    assert captured == {
        "output_dir": output,
        "task_ids": ["open_door", "pull_drawer"],
        "max_workers": 2,
    }


def test_cli_all_uses_the_full_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_parallel(output_dir, *, task_ids, max_workers):
        captured.update(
            output_dir=output_dir,
            task_ids=task_ids,
            max_workers=max_workers,
        )
        return {"execution_checks_passed": True}

    monkeypatch.setattr(batch, "run_parallel_probes", fake_parallel)
    output = tmp_path / "all"
    cli.main(["--all", "--output-dir", str(output)])

    assert captured == {
        "output_dir": output,
        "task_ids": None,
        "max_workers": 7,
    }
