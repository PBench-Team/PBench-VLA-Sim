from __future__ import annotations

from pathlib import Path

import pytest

from tasks.collection import runner


def test_dry_run_resolves_final_dataset_directories(tmp_path: Path) -> None:
    output_root = tmp_path / "sim"
    report = runner.collect_datasets(output_root, dry_run=True)

    assert [row["task"] for row in report["tasks"]] == list(runner.TASK_NAMES)
    assert [Path(row["output_dir"]).name for row in report["tasks"]] == [
        "desk01",
        "tic_tac_toe",
    ]
    assert report["expert_hz"] == 30
    assert report["dataset_fps"] == 30
    assert not output_root.exists()


def test_collection_runs_selected_tasks_through_common_adapter(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls = []

    def fake_collect(task: str, **kwargs):
        calls.append((task, kwargs))
        kwargs["output_dir"].mkdir(parents=True)
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(runner, "_collect_one", fake_collect)
    output_root = tmp_path / "sim"
    report = runner.collect_datasets(
        output_root,
        tasks=["tic_tac_toe", "desk01"],
        max_workers=6,
    )

    assert [task for task, _ in calls] == ["desk01", "tic_tac_toe"]
    assert {path.name for path in output_root.iterdir() if path.is_dir()} == {
        "desk01",
        "tic_tac_toe",
    }
    assert report["automatic_checks_passed"] is True


def test_failed_task_checks_produce_nonzero_collection_result(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_collect(task: str, **kwargs):
        kwargs["output_dir"].mkdir(parents=True)
        return {
            "automatic_checks_passed": False,
            "successful_episodes": 418,
            "planned": 430,
        }

    monkeypatch.setattr(runner, "_collect_one", fake_collect)
    output_root = tmp_path / "sim"

    with pytest.raises(runner.CollectionRunError) as caught:
        runner.collect_datasets(output_root, tasks=["tic_tac_toe"])

    report = caught.value.report
    assert report["automatic_checks_passed"] is False
    assert report["completed_tasks"] == []
    assert report["failures"] == [
        {
            "task": "tic_tac_toe",
            "error": "collection automatic checks failed",
        }
    ]


def test_work_root_cannot_add_staging_directories_to_output_root(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "sim"
    with pytest.raises(ValueError, match="must not overlap"):
        runner.collection_plan(
            output_root,
            tasks=["desk01"],
            work_root=output_root / "work",
        )


@pytest.mark.parametrize("task", ["microwave", "toaster"])
def test_replay_tasks_are_not_collected_here(tmp_path: Path, task: str) -> None:
    with pytest.raises(ValueError, match="unknown collection tasks"):
        runner.collection_plan(tmp_path / "sim", tasks=[task])
