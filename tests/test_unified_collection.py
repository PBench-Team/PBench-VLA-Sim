from __future__ import annotations

from pathlib import Path

import pytest

from tasks.collection import runner


def test_dry_run_resolves_final_dataset_directories(tmp_path: Path) -> None:
    output_dir = tmp_path / "sim"
    report = runner.collect_datasets(output_dir, dry_run=True)

    assert [row["task"] for row in report["tasks"]] == list(runner.TASK_NAMES)
    assert [Path(row["output_dir"]).name for row in report["tasks"]] == [
        "desk01",
        "tic_tac_toe",
        "microwave",
        "toaster_v2",
    ]
    assert report["work_dir"] == str((output_dir / ".work").resolve())
    assert report["expert_hz"] == 30
    assert report["dataset_fps"] == 30
    assert not output_dir.exists()


def test_collection_runs_selected_tasks_and_cleans_empty_work_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls = []

    def fake_collect(task: str, **kwargs):
        calls.append((task, kwargs))
        kwargs["output_dir"].mkdir(parents=True)
        kwargs["work_dir"].mkdir(parents=True)
        if not kwargs["keep_work"]:
            kwargs["work_dir"].rmdir()
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(runner, "_collect_one", fake_collect)
    output_dir = tmp_path / "sim"
    report = runner.collect_datasets(
        output_dir,
        tasks=["microwave", "tic_tac_toe", "desk01"],
        workers=6,
    )

    assert [task for task, _ in calls] == ["desk01", "tic_tac_toe", "microwave"]
    assert {path.name for path in output_dir.iterdir() if path.is_dir()} == {
        "desk01",
        "tic_tac_toe",
        "microwave",
    }
    assert not (output_dir / ".work").exists()
    assert report["automatic_checks_passed"] is True


def test_collection_keeps_work_dir_when_requested_or_on_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_collect(task: str, **kwargs):
        kwargs["work_dir"].mkdir(parents=True)
        if task == "tic_tac_toe":
            return {
                "automatic_checks_passed": False,
                "successful_episodes": 120,
                "planned": 150,
            }
        kwargs["output_dir"].mkdir(parents=True)
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(runner, "_collect_one", fake_collect)

    kept_output = tmp_path / "kept"
    report = runner.collect_datasets(
        kept_output,
        tasks=["desk01"],
        keep_work=True,
    )
    assert report["automatic_checks_passed"] is True
    assert (kept_output / ".work" / "desk01").is_dir()

    failed_output = tmp_path / "failed"
    with pytest.raises(runner.CollectionRunError) as caught:
        runner.collect_datasets(failed_output, tasks=["tic_tac_toe"])

    fail_report = caught.value.report
    assert fail_report["automatic_checks_passed"] is False
    assert fail_report["completed_tasks"] == []
    assert fail_report["failures"] == [
        {
            "task": "tic_tac_toe",
            "error": "collection automatic checks failed",
        }
    ]
    assert (failed_output / ".work" / "tic_tac_toe").is_dir()


def test_work_dir_overlap_allows_dot_work_and_rejects_task_targets(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "sim"
    plan = runner.collection_plan(output_dir, tasks=["desk01"])
    assert plan["work_dir"] == str((output_dir / ".work").resolve())

    for bad in (output_dir, output_dir.parent, output_dir / "desk01"):
        with pytest.raises(ValueError, match="must not overlap"):
            runner.collection_plan(output_dir, tasks=["desk01"], work_dir=bad)


def test_unknown_task_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown collection tasks"):
        runner.collection_plan(tmp_path / "sim", tasks=["unknown_task"])


def test_bundled_real2sim_drives_exist_for_microwave_and_toaster() -> None:
    from tasks.common.real2sim_export import _resolve_drive_dir
    from tasks.microwave.real2sim import DEFAULT_DRIVES_DIR as microwave_drives
    from tasks.toaster_v2.real2sim import DEFAULT_DRIVES_DIR as toaster_drives

    assert len(list(_resolve_drive_dir(microwave_drives).glob("*.npz"))) == 324
    assert len(list(_resolve_drive_dir(toaster_drives).glob("*.npz"))) == 430


def _make_fake_drive(path: Path) -> None:
    import json

    import numpy as np

    np.savez(
        path,
        q30=np.zeros((2, 6), dtype=np.float32),
        real_frame=np.array([0, 1], dtype=np.int64),
        lib_qpos=np.zeros((2, 6), dtype=np.float32),
        meta=json.dumps({"clip": path.stem, "real_episode": 0}),
    )


class _SyncExecutor:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def map(self, fn, items):
        return [fn(item) for item in items]


def test_real2sim_export_retains_work_on_rejection_without_publishing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import json

    from tasks.common import real2sim_export

    drives = tmp_path / "drives"
    drives.mkdir()
    _make_fake_drive(drives / "ep000.npz")
    monkeypatch.setattr(real2sim_export, "ProcessPoolExecutor", _SyncExecutor)
    monkeypatch.setattr(
        real2sim_export,
        "_shard",
        lambda args: [{"clip": "ep000", "written": False, "reason": "task_failed"}],
    )
    output_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="rejected 1/1"):
        real2sim_export.export_dataset(
            "tasks.microwave.real2sim",
            drives,
            output_dir,
            workers=1,
        )
    assert not output_dir.exists()
    failure = json.loads((tmp_path / ".work" / "out" / "export_failure.json").read_text())
    assert failure["rejected"][0]["reason"] == "task_failed"


def test_real2sim_export_publishes_atomically_and_preserves_kept_shards(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from tasks.common import real2sim_export

    drives = tmp_path / "drives"
    drives.mkdir()
    _make_fake_drive(drives / "ep000.npz")
    monkeypatch.setattr(real2sim_export, "ProcessPoolExecutor", _SyncExecutor)

    def fake_shard(args):
        _, shard_dir, _, _ = args
        Path(shard_dir).mkdir(parents=True, exist_ok=True)
        (Path(shard_dir) / "marker.txt").write_text("intact", encoding="utf-8")
        return [{"clip": "ep000", "written": True, "frames": 2}]

    def fake_merge(
        module,
        shards,
        out,
        drive_root,
        save_preview,
        *,
        expected_episodes=None,
        wall_s=None,
        copy_shards=False,
        manifest_output_dir=None,
    ):
        assert copy_shards is True
        assert (shards[0] / "marker.txt").is_file()
        (out / "meta").mkdir(parents=True, exist_ok=True)
        (out / "meta" / "collection_manifest.json").write_text("{}", encoding="utf-8")
        return {
            "episodes": 1,
            "frames": 2,
            "levels": {"A": 1},
            "rejected": [],
            "automatic_checks_passed": True,
            "output_dir": str(manifest_output_dir),
        }

    monkeypatch.setattr(real2sim_export, "_shard", fake_shard)
    monkeypatch.setattr(real2sim_export, "merge", fake_merge)
    output_dir = tmp_path / "out"
    manifest = real2sim_export.export_dataset(
        "tasks.microwave.real2sim",
        drives,
        output_dir,
        workers=1,
        keep_work=True,
    )
    assert manifest["output_dir"] == str(output_dir.resolve())
    assert (output_dir / "meta" / "collection_manifest.json").is_file()
    assert (tmp_path / ".work" / "out" / "shard_00" / "marker.txt").is_file()


def test_desk01_single_task_cli_rejects_work_dir_and_keep_work(
    monkeypatch,
) -> None:
    import sys

    from tasks.desk01_v2 import cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "desk01",
            "collect",
            "--output-dir",
            "out",
            "--scene",
            "D1",
            "--task",
            "0",
            "--work-dir",
            "work",
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()
