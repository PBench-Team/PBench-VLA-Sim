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


def test_microwave_runs_without_historical_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    from tasks.microwave.collection import runner as microwave

    plan = runner.collect_datasets(tmp_path / "dry", dry_run=True)
    assert plan["microwave_evidence_root"] is None
    assert not (tmp_path / "dry").exists()

    def fake_collect(output_dir, **kwargs):
        assert kwargs["evidence_root"] is None
        assert kwargs["work_root"] == tmp_path / "work" / "microwave"
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(microwave, "collect_all_tasks", fake_collect)
    report = runner.collect_datasets(
        tmp_path / "sim", tasks=["microwave"], work_root=tmp_path / "work"
    )
    assert report["automatic_checks_passed"] is True


@pytest.mark.parametrize("workers", [1, 2, 6, 7, 10])
def test_microwave_respects_worker_cap(tmp_path: Path, monkeypatch, workers) -> None:
    from tasks.microwave.collection import runner as microwave

    def fake_collect(output_dir, **kwargs):
        assert kwargs["max_workers"] == min(workers, 7)
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(microwave, "collect_all_tasks", fake_collect)
    runner.collect_datasets(tmp_path / "sim", tasks=["microwave"], max_workers=workers)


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


def test_direct_microwave_collection_still_requires_preflight(
    tmp_path: Path, monkeypatch
) -> None:
    from tasks.microwave.collection import runner as microwave

    def unexpected_validation(*args, **kwargs):
        pytest.fail("direct collection must not read historical strategy reports")

    def failing_preflight(output_dir, **kwargs):
        assert output_dir == tmp_path / "work" / "preflight"
        raise RuntimeError("preflight rejected")

    monkeypatch.setattr(microwave, "_validated_evidence_root", unexpected_validation)
    monkeypatch.setattr(microwave, "run_collection_preflight", failing_preflight)
    with pytest.raises(RuntimeError, match="preflight rejected"):
        microwave.collect_all_tasks(tmp_path / "dataset", work_root=tmp_path / "work")
    assert not (tmp_path / "dataset").exists()
