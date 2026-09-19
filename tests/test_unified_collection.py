from __future__ import annotations

from pathlib import Path

import pytest

from tasks.collection import runner


def test_dry_run_resolves_four_final_dataset_directories(tmp_path: Path) -> None:
    output_root = tmp_path / "sim"
    report = runner.collect_datasets(
        output_root,
        microwave_evidence_root=tmp_path / "microwave_evidence",
        expert_hz=25,
        dataset_fps=50,
        dry_run=True,
    )

    assert [row["task"] for row in report["tasks"]] == list(runner.TASK_NAMES)
    assert [Path(row["output_dir"]).name for row in report["tasks"]] == [
        "desk01",
        "microwave",
        "tic_tac_toe",
        "toaster",
    ]
    assert report["expert_hz"] == 25
    assert report["dataset_fps"] == 50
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
        tasks=["toaster", "desk01"],
        max_workers=6,
        expert_hz=25,
        dataset_fps=25,
    )

    assert [task for task, _ in calls] == ["desk01", "toaster"]
    assert {path.name for path in output_root.iterdir() if path.is_dir()} == {
        "desk01",
        "toaster",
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
        runner.collect_datasets(output_root, tasks=["toaster"])

    report = caught.value.report
    assert report["automatic_checks_passed"] is False
    assert report["completed_tasks"] == []
    assert report["failures"] == [
        {
            "task": "toaster",
            "error": "collection automatic checks failed",
        }
    ]


def test_microwave_requires_explicit_validation_evidence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="microwave-evidence-root"):
        runner.collection_plan(tmp_path / "sim", tasks=["microwave"])


def test_microwave_worker_requirement_is_validated_before_collection(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="max_workers >= 7"):
        runner.collection_plan(
            tmp_path / "sim",
            tasks=["microwave"],
            max_workers=6,
            microwave_evidence_root=tmp_path / "evidence",
        )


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


def test_formal_entry_collects_toaster_with_the_frozen_tiered_policy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """The unified entry must not silently fall back to the ungated defaults."""

    captured: dict[str, object] = {}

    def fake_run_collect(screen_path, **kwargs):
        captured.update(kwargs)
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(
        "tasks.toaster_v2.collection.runner.run_collect", fake_run_collect
    )
    runner._collect_one(
        "toaster",
        output_dir=tmp_path / "toaster",
        work_dir=tmp_path / "work",
        max_workers=4,
        save_preview=False,
        expert_hz=50,
        dataset_fps=50,
        microwave_evidence_root=None,
        allow_failed_microwave_validation=False,
    )

    assert captured["tiered"] is True
    assert captured["verify_actions"] is True
    assert captured["dataset_fps"] == 50
    assert captured["expert_hz"] == 50
