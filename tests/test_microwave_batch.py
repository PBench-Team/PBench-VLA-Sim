from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest

from tasks.microwave import batch, cli
from tasks.microwave import s2 as microwave_s2
from tasks.microwave.catalog import TASKS
from tasks.microwave.config import sample_episode_config


def test_default_output_dir_uses_microwave_iteration_contract() -> None:
    output = batch.default_output_dir(datetime(2026, 8, 24, 14, 5))

    assert output.name == "202608241405_diversity_s2"
    assert output.parts[-4:-1] == ("artifacts", "tasks", "microwave")


def test_parallel_subset_writes_configured_three_view_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Path | None, str, int]] = []

    def fake_probe(
        task_id,
        *,
        output_path,
        save_individual_views,
        profile,
        seed,
        episode_config,
    ):
        calls.append((task_id, output_path, profile, seed))
        assert save_individual_views is False
        assert episode_config.task_id == task_id
        assert output_path is not None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"video")
        return {
            "success": True,
            "execution_checks_passed": True,
            "task_id": task_id,
            "episode_config": episode_config.to_dict(),
            "diagnostics": {},
            "action_norms": {"passed": True, "checks": {}},
            "safety": {"passed": True, "checks": {}},
        }

    def fake_inspect(path, *, output_dir):
        return {
            "required": True,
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
        ("open_door", output / "videos/open_door_three_view.mp4", "baseline", 0),
        (
            "pull_drawer",
            output / "videos/pull_drawer_three_view.mp4",
            "baseline",
            0,
        ),
    ]
    assert report["automatic_checks_passed"] is True
    assert report["manual_review_status"] == "required"
    assert report["parallelism"]["actual_workers"] == 1
    assert report["counts"] == {
        "attempts_passed": 2,
        "attempts_total": 2,
        "videos_decoded": 2,
        "videos_total": 2,
    }
    assert report["videos"] == {
        "1": "videos/open_door_three_view.mp4",
        "2": "videos/pull_drawer_three_view.mp4",
    }
    config = json.loads((output / "config_snapshot.json").read_text())
    assert config["video_contract"]["camera_roles_left_to_right"] == [
        "wrist",
        "left_rear",
        "right_rear",
    ]
    assert len((output / "episode_configs.jsonl").read_text().splitlines()) == 2
    assert len((output / "results.jsonl").read_text().splitlines()) == 2
    assert json.loads((output / "validation_report.json").read_text()) == report


def test_parallel_selection_defaults_to_all_catalog_tasks() -> None:
    assert batch._selected_task_ids(None) == tuple(task.task_id for task in TASKS)


def test_explicit_multi_case_suite_uses_unique_video_paths(tmp_path: Path) -> None:
    configs = [
        sample_episode_config("open_door", 0, "baseline"),
        sample_episode_config("open_door", 0, "collection"),
        sample_episode_config("open_door", 1, "collection"),
    ]

    payloads, _ = batch._make_payloads(
        tmp_path,
        ("open_door",),
        profile="collection",
        seed_start=0,
        cases_per_task=1,
        episode_configs=configs,
        case_labels=["baseline", "wide", "high"],
    )

    paths = [payload.video_path for payload in payloads if payload.video_path]
    assert len(paths) == len(set(paths)) == 3


def test_path_tempo_video_tasks_select_and_gate_all_nine_cells(tmp_path: Path) -> None:
    configs = [
        sample_episode_config("open_door", seed, "collection") for seed in range(100)
    ]
    cells = {(config.path_template, config.tempo_profile): config for config in configs}
    assert len(cells) == 9

    payloads, _ = batch._make_payloads(
        tmp_path,
        ("open_door",),
        profile="collection",
        seed_start=0,
        cases_per_task=1,
        episode_configs=list(cells.values()),
        case_labels=["cell"] * len(cells),
        video_path_tempo_task_ids=("open_door",),
    )

    assert len([payload for payload in payloads if payload.video_path is not None]) == 9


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


def test_parallel_selection_rejects_invalid_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicates"):
        batch.run_parallel_probes(
            tmp_path / "duplicates",
            task_ids=["open_door", "open_door"],
        )
    with pytest.raises(ValueError, match="max_workers must be in"):
        batch.run_parallel_probes(tmp_path / "workers", max_workers=8)
    with pytest.raises(ValueError, match="cases_per_task must be positive"):
        batch.run_parallel_probes(tmp_path / "cases", cases_per_task=0)


def test_cli_forwards_diversity_batch_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_parallel(
        output_dir,
        *,
        task_ids,
        max_workers,
        profile,
        seed_start,
        cases_per_task,
    ):
        captured.update(
            output_dir=output_dir,
            task_ids=task_ids,
            max_workers=max_workers,
            profile=profile,
            seed_start=seed_start,
            cases_per_task=cases_per_task,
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
            "--profile",
            "collection",
            "--seed-start",
            "40",
            "--cases-per-task",
            "3",
        ]
    )

    assert json.loads(capsys.readouterr().out)["execution_checks_passed"] is True
    assert captured == {
        "output_dir": output,
        "task_ids": ["open_door", "pull_drawer"],
        "max_workers": 2,
        "profile": "collection",
        "seed_start": 40,
        "cases_per_task": 3,
    }


def test_cli_all_uses_full_catalog_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_parallel(output_dir, **kwargs):
        captured.update(output_dir=output_dir, **kwargs)
        return {"execution_checks_passed": True}

    monkeypatch.setattr(batch, "run_parallel_probes", fake_parallel)
    output = tmp_path / "all"
    cli.main(["--all", "--output-dir", str(output)])

    assert captured == {
        "output_dir": output,
        "task_ids": None,
        "max_workers": 7,
        "profile": "baseline",
        "seed_start": 0,
        "cases_per_task": 1,
    }


@pytest.mark.parametrize("workers", [1, 2, 7])
def test_collect_cli_requires_and_forwards_the_worker_limit(
    workers,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_collection(
        dataset_root,
        *,
        max_workers,
        allow_failed_strategy_validation,
    ):
        captured.update(
            dataset_root=dataset_root,
            max_workers=max_workers,
            allow_failed_strategy_validation=allow_failed_strategy_validation,
        )
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(cli, "_run_formal_collection", fake_collection)
    dataset_root = tmp_path / "dataset"
    cli.main(
        [
            "collect",
            "--dataset-root",
            str(dataset_root),
            "--max-workers",
            str(workers),
            "--allow-failed-strategy-validation",
        ]
    )

    assert captured == {
        "dataset_root": dataset_root,
        "max_workers": workers,
        "allow_failed_strategy_validation": True,
    }
    assert json.loads(capsys.readouterr().out)["automatic_checks_passed"] is True

    with pytest.raises(SystemExit) as missing_workers:
        cli.main(["collect", "--dataset-root", str(dataset_root)])
    assert missing_workers.value.code == 2
    with pytest.raises(SystemExit) as wrong_workers:
        cli.main(
            [
                "collect",
                "--dataset-root",
                str(dataset_root),
                "--max-workers",
                "0",
            ]
        )
    assert wrong_workers.value.code == 2


def test_formal_collection_cli_delegates_to_the_single_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tasks.microwave.collection import runner

    captured: dict[str, object] = {}

    def fake_collect(
        dataset_root,
        *,
        max_workers,
        allow_failed_strategy_validation,
    ):
        captured.update(
            dataset_root=dataset_root,
            max_workers=max_workers,
            allow_failed_strategy_validation=allow_failed_strategy_validation,
        )
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(runner, "collect_all_tasks", fake_collect)
    dataset_root = tmp_path / "202608252300_real_quota_v2"

    result = cli._run_formal_collection(dataset_root, max_workers=7)

    assert result["automatic_checks_passed"] is True
    assert captured == {
        "dataset_root": dataset_root,
        "max_workers": 7,
        "allow_failed_strategy_validation": False,
    }


@pytest.mark.parametrize("workers", [1, 2, 7])
def test_preflight_cli_accepts_worker_limit_and_forwards_output(
    workers,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_preflight(output_dir, *, max_workers):
        captured.update(output_dir=output_dir, max_workers=max_workers)
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(cli, "_run_collection_preflight", fake_preflight)
    output_dir = tmp_path / "preflight"
    cli.main(
        [
            "preflight",
            "--output-dir",
            str(output_dir),
            "--max-workers",
            str(workers),
        ]
    )

    assert captured == {"output_dir": output_dir, "max_workers": workers}
    assert json.loads(capsys.readouterr().out)["automatic_checks_passed"] is True

    with pytest.raises(SystemExit) as wrong_workers:
        cli.main(
            [
                "preflight",
                "--output-dir",
                str(output_dir),
                "--max-workers",
                "0",
            ]
        )
    assert wrong_workers.value.code == 2


@pytest.mark.parametrize("workers", [1, 2, 7])
def test_validate_v2_cli_accepts_worker_limit_and_delegates(
    workers,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_validate(output_dir, *, max_workers):
        captured.update(output_dir=output_dir, max_workers=max_workers)
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(cli, "_run_s3_v2_validation", fake_validate)
    output_dir = tmp_path / "202608260100_diversity_s3_v2"
    cli.main(
        [
            "validate-v2",
            "--output-dir",
            str(output_dir),
            "--max-workers",
            str(workers),
        ]
    )

    assert captured == {"output_dir": output_dir, "max_workers": workers}
    assert json.loads(capsys.readouterr().out)["automatic_checks_passed"] is True
    with pytest.raises(SystemExit) as wrong_workers:
        cli.main(
            [
                "validate-v2",
                "--output-dir",
                str(output_dir),
                "--max-workers",
                "0",
            ]
        )
    assert wrong_workers.value.code == 2


def test_s2_case_builder_has_frozen_counts_and_balanced_tiramisu() -> None:
    configs, labels = microwave_s2.build_s2_cases()
    categories = Counter(label.split(":", 1)[0] for label in labels)

    assert len(configs) == len(labels) == 975
    assert categories == {
        "baseline": 11,
        "screen": 180,
        "boundary": 24,
        "joint_random": 360,
        "tiramisu_random": 160,
        "long_random": 240,
    }
    assert Counter(
        label for label in labels if label.startswith("tiramisu_random:")
    ) == {
        "tiramisu_random:left": 80,
        "tiramisu_random:right": 80,
    }
    assert all(config.to_dict()["schema_version"] == 1 for config in configs)


def test_s2_screen_builder_keeps_every_candidate_before_freeze() -> None:
    configs, labels = microwave_s2.build_s2_screen_cases()
    categories = Counter(label.split(":", 1)[0] for label in labels)

    assert len(configs) == len(labels) == 335
    assert categories == {"baseline": 11, "screen": 300, "boundary": 24}
    assert {
        int(label.rsplit(":", 1)[1])
        for label in labels
        if label.startswith("screen:open_hook_x_mm:")
    } == {-10, -5, 0, 5, 10, 15, 20}
    assert {
        int(label.rsplit(":", 1)[1])
        for label in labels
        if label.startswith("screen:drawer_hook_x_mm:")
    } == {-10, -5, 0, 5, 10}
