from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.common.recorder import StepRecord
from tasks.microwave.collection import runner
from tasks.microwave.collection import merge as microwave_merge
from tasks.microwave.catalog import TASKS
from tasks.microwave.collection_plan import PLAN_SCHEMA, PlannedEpisodeConfig
from tasks.microwave.config import sample_episode_config


class _FakePlan:
    def to_dict(self) -> dict[str, str]:
        return {"schema": runner.COLLECTION_SCHEMA}


class _FakeWriter:
    instances: list[_FakeWriter] = []

    def __init__(self, root, *, fps, overwrite=False):
        self.root = Path(root)
        self.meta_dir = self.root / "meta"
        self.meta_dir.mkdir(parents=True)
        self.episodes = []
        self.trials = []
        self.metadata_episodes = None
        self.instances.append(self)

    def write_episode(self, **kwargs):
        self.episodes.append(kwargs)

    def write_trial_result(self, **kwargs):
        self.trials.append(kwargs)

    def write_metadata(self, *, total_episodes):
        self.metadata_episodes = total_episodes


def _record() -> StepRecord:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    return StepRecord(
        observation_state=np.zeros(6, dtype=np.float32),
        action=np.zeros(6, dtype=np.float32),
        eef_state=np.zeros(7, dtype=np.float32),
        eef_action=np.zeros(7, dtype=np.float32),
        wrist_image=image,
        left_rear_image=image,
        right_rear_image=image,
        stage="final",
        tcp_pos=[0.0, 0.0, 0.0],
        target_pos=[0.0, 0.0, 0.0],
        env_success=True,
        effective_success=True,
    )


def _planned(slot: int, retry: int) -> PlannedEpisodeConfig:
    config = sample_episode_config(
        "open_door",
        1_000_000 + slot + retry * 4,
        "collection",
    )
    return PlannedEpisodeConfig(
        task_index=0,
        task_id="open_door",
        plan_slot=slot,
        global_slot=slot,
        retry_index=retry,
        seed=config.seed,
        path_template="reference",
        tempo_profile="p10",
        strata={"door_final_angle_rad": slot % 4},
        episode_config=config,
    )


def _trial(planned: PlannedEpisodeConfig) -> runner.MicrowaveCollectionTrial:
    return runner.MicrowaveCollectionTrial(
        planned=planned,
        expert={"evaluation": {"success": True}},
        diagnostics={},
        safety={"passed": True},
        action_norms={"passed": True},
    )


def _patch_four_slot_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeWriter.instances.clear()
    monkeypatch.setattr(runner, "LeRobotV21Writer", _FakeWriter)
    monkeypatch.setattr(runner, "load_collection_plan", lambda: _FakePlan())
    monkeypatch.setattr(
        runner,
        "get_task_plan",
        lambda task_id, plan: SimpleNamespace(
            episodes=4,
            max_attempts=8,
            instruction="Open the door of the microwave",
            path_tempo_quotas=(4,),
        ),
    )
    monkeypatch.setattr(
        runner,
        "iter_task_slots",
        lambda task_id, plan: tuple(
            SimpleNamespace(plan_slot=index) for index in range(4)
        ),
    )
    monkeypatch.setattr(
        runner,
        "config_for_attempt",
        lambda task_id, slot, retry, plan: _planned(slot, retry),
    )
    monkeypatch.setattr(
        runner,
        "_write_source_snapshot",
        lambda writer: {"snapshot_sha256": "source-hash"},
    )
    monkeypatch.setattr(runner, "_materialize", lambda planned, snapshots: [_record()])


def _write_validated_evidence(dataset_root: Path) -> Path:
    evidence_root = runner._collection_evidence_root(dataset_root)
    evidence_root.mkdir(parents=True)
    report = {
        "plan_schema": PLAN_SCHEMA,
        "automatic_checks_passed": True,
        "stage": "diversity_s3_v2",
        "suite_case_count": runner.S3_V2_SUITE_CASE_COUNT,
        "label_checks_passed": True,
        "safety_checks_passed": True,
        "execution_checks_passed": True,
        "parallelism": {
            "requested_max_workers": 7,
            "actual_workers": 7,
        },
    }
    manifest = {
        "plan_schema": PLAN_SCHEMA,
        "case_count": runner.S3_V2_SUITE_CASE_COUNT,
        "parallel_workers": 7,
    }
    (evidence_root / "validation_report.json").write_text(json.dumps(report))
    (evidence_root / "suite_manifest.json").write_text(json.dumps(manifest))
    (evidence_root / "results.jsonl").write_text("{}\n" * runner.S3_V2_SUITE_CASE_COUNT)
    return evidence_root


def test_ordinary_failure_retries_the_same_slot_and_renders_only_successes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_four_slot_plan(tmp_path, monkeypatch)
    calls = []

    def fake_execute(spec, planned, cadence):
        assert cadence.expert_hz == 50
        assert cadence.dataset_fps == 50
        calls.append((planned.plan_slot, planned.retry_index, planned.seed))
        accepted = not (planned.plan_slot == 0 and planned.retry_index == 0)
        return runner._AttemptExecution(
            trial=_trial(planned),
            snapshots=[SimpleNamespace()],
            accepted=accepted,
            hard_failure=False,
            reject_reason=None if accepted else "semantic_failure",
        )

    materialized = []
    monkeypatch.setattr(runner, "_execute_attempt", fake_execute)
    monkeypatch.setattr(
        runner,
        "_materialize",
        lambda planned, snapshots: (
            materialized.append(planned.to_dict()) or [_record()]
        ),
    )

    manifest = runner.collect_task_shard(tmp_path / "shard", "open_door")

    assert [(slot, retry) for slot, retry, _ in calls] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (2, 0),
        (3, 0),
    ]
    assert calls[1][2] == calls[0][2] + 4
    assert len(materialized) == 4
    writer = _FakeWriter.instances[-1]
    assert len(writer.trials) == 5
    assert len(writer.episodes) == 4
    assert writer.metadata_episodes == 4
    assert [row["plan_slot"] for row in manifest["selected_episodes"]] == [0, 1, 2, 3]
    first_trace_metadata = writer.episodes[0]["trace_metadata"]
    assert first_trace_metadata["plan_slot"] == 0
    assert first_trace_metadata["retry_index"] == 1
    assert first_trace_metadata["episode_config"]["seed"] == calls[1][2]
    assert writer.trials[0]["trial_metadata"]["retry_index"] == 0
    assert manifest["automatic_checks_passed"] is True


def test_safety_failure_retries_without_rendering_rejected_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_four_slot_plan(tmp_path, monkeypatch)
    rendered = []

    def safety_then_success(spec, planned, cadence):
        assert cadence.expert_hz == 50
        assert cadence.dataset_fps == 50
        rejected = planned.plan_slot == 0 and planned.retry_index == 0
        return runner._AttemptExecution(
            trial=_trial(planned),
            snapshots=[SimpleNamespace()],
            accepted=not rejected,
            hard_failure=False,
            reject_reason="safety_gate" if rejected else None,
        )

    monkeypatch.setattr(runner, "_execute_attempt", safety_then_success)
    monkeypatch.setattr(
        runner,
        "_materialize",
        lambda planned, snapshots: rendered.append(planned) or [_record()],
    )

    manifest = runner.collect_task_shard(tmp_path / "shard", "open_door")

    assert len(rendered) == 4
    writer = _FakeWriter.instances[-1]
    assert len(writer.trials) == 5
    assert len(writer.episodes) == 4
    assert writer.trials[0]["success"] is False
    assert writer.trials[0]["reject_reason"] == "safety_gate"
    assert manifest["attempts"] == 5
    assert manifest["outcome_counts"] == {"safety_gate": 1, "success": 4}
    assert manifest["hard_failures"] == []
    assert manifest["automatic_checks_passed"] is True


def test_episode_write_failure_stops_after_recording_failed_trial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_four_slot_plan(tmp_path, monkeypatch)

    class FailingWriter(_FakeWriter):
        def write_episode(self, **kwargs):
            raise OSError("encoder failed")

    monkeypatch.setattr(runner, "LeRobotV21Writer", FailingWriter)
    monkeypatch.setattr(
        runner,
        "_execute_attempt",
        lambda spec, planned, cadence: runner._AttemptExecution(
            trial=_trial(planned),
            snapshots=[SimpleNamespace()],
            accepted=True,
            hard_failure=False,
            reject_reason=None,
        ),
    )

    with pytest.raises(RuntimeError, match="task shard gate failed"):
        runner.collect_task_shard(tmp_path / "shard", "open_door")

    writer = FailingWriter.instances[-1]
    assert len(writer.trials) == 1
    assert writer.trials[0]["success"] is False
    assert writer.trials[0]["reject_reason"] == "data_integrity:episode_write:OSError"
    manifest = json.loads((writer.meta_dir / "collection_manifest.json").read_text())
    assert manifest["attempts"] == 1
    assert manifest["successful_episodes"] == 0
    assert manifest["stop_reason"] == "data_integrity:episode_write:OSError"


def test_bounded_scheduler_stops_new_submissions_after_data_integrity_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "ProcessPoolExecutor", ThreadPoolExecutor)
    requests = [
        runner.TaskShardRequest(tmp_path / f"task_{spec.task_index}", spec.task_id)
        for spec in TASKS
    ]

    def worker(request):
        if request.task_id == "open_door":
            meta = request.output_dir / "meta"
            meta.mkdir(parents=True)
            (meta / "collection_manifest.json").write_text(
                json.dumps(
                    {
                        "hard_failures": [
                            {"reject_reason": "data_integrity:episode_write:OSError"}
                        ],
                        "stop_reason": "data_integrity:episode_write:OSError",
                    }
                )
            )
            raise RuntimeError("hard failure")
        time.sleep(0.05)
        return {"automatic_checks_passed": True}

    report = runner._run_bounded_tasks(
        requests,
        worker,
        max_workers=runner.MAX_PARALLEL_TASKS,
    )

    assert report["hard_stop"] is True
    assert report["submitted_task_ids"] == [spec.task_id for spec in TASKS[:7]]
    assert report["skipped_task_ids"] == [spec.task_id for spec in TASKS[7:]]
    assert report["failures"]["open_door"]["hard_failure"] is True


def test_bounded_scheduler_continues_after_rejected_safety_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "ProcessPoolExecutor", ThreadPoolExecutor)
    requests = [
        runner.TaskShardRequest(tmp_path / f"task_{spec.task_index}", spec.task_id)
        for spec in TASKS
    ]

    def worker(request):
        if request.task_id == "open_door":
            meta = request.output_dir / "meta"
            meta.mkdir(parents=True)
            (meta / "collection_manifest.json").write_text(
                json.dumps(
                    {
                        "hard_failures": [{"reject_reason": "safety_gate"}],
                        "stop_reason": "safety_gate",
                    }
                )
            )
            raise RuntimeError("rejected shard")
        return {"automatic_checks_passed": True}

    report = runner._run_bounded_tasks(
        requests,
        worker,
        max_workers=runner.MAX_PARALLEL_TASKS,
    )

    assert report["hard_stop"] is False
    assert report["submitted_task_ids"] == [spec.task_id for spec in TASKS]
    assert report["skipped_task_ids"] == []
    assert report["failures"]["open_door"]["hard_failure"] is False


def test_preflight_builds_all_eleven_task_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def fake_bounded(requests, worker, *, max_workers):
        captured.update(requests=requests, worker=worker, max_workers=max_workers)
        return {
            "results": {request.task_id: {} for request in requests},
            "failures": {},
            "submitted_task_ids": [request.task_id for request in requests],
            "skipped_task_ids": [],
            "hard_stop": False,
            "parallelism": {},
        }

    monkeypatch.setattr(runner, "_run_bounded_tasks", fake_bounded)
    report = runner.run_collection_preflight(tmp_path / "preflight")

    assert len(captured["requests"]) == 11
    assert captured["worker"] is runner.run_preflight_task
    assert captured["max_workers"] == 7
    assert report["automatic_checks_passed"] is True

    invalid = tmp_path / "invalid_preflight"
    with pytest.raises(ValueError, match="max_workers must be in"):
        runner.run_collection_preflight(invalid, max_workers=0)
    assert not invalid.exists()


@pytest.mark.parametrize("workers", [1, 2, 7])
def test_parallel_collection_merges_only_after_every_shard_passes(
    workers,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def fake_bounded(requests, worker, *, max_workers):
        captured["requests"] = requests
        return {
            "results": {request.task_id: {} for request in requests},
            "failures": {},
            "submitted_task_ids": [request.task_id for request in requests],
            "skipped_task_ids": [],
            "hard_stop": False,
            "parallelism": {},
        }

    def fake_merge(shards, output_dir, *, max_workers):
        captured.update(
            shards=list(shards),
            output_dir=output_dir,
            merge_workers=max_workers,
        )
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(runner, "_run_bounded_tasks", fake_bounded)
    preflight_calls = []

    def fake_preflight(output_dir, **kwargs):
        preflight_calls.append((output_dir, kwargs))
        return {"automatic_checks_passed": True}

    monkeypatch.setattr(runner, "run_collection_preflight", fake_preflight)
    monkeypatch.setattr(microwave_merge, "merge_shards", fake_merge)
    output = tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    evidence_root = _write_validated_evidence(output)
    validation_report = json.loads(
        (evidence_root / "validation_report.json").read_text()
    )
    report = runner.collect_all_tasks(output, max_workers=workers)

    assert len(captured["shards"]) == 11
    assert captured["output_dir"] == output
    assert captured["merge_workers"] == workers
    assert preflight_calls == [
        (
            tmp_path
            / "artifacts/tasks/microwave/202608260100_diversity_s3_v2/preflight",
                {
                    "max_workers": workers,
                    "save_preview": True,
                    "expert_hz": 50,
                    "dataset_fps": 50,
                },
        )
    ]
    assert report["preflight"]["automatic_checks_passed"] is True
    assert report["strategy_validation"] == {
        "path": str(evidence_root / "validation_report.json"),
        "plan_schema": PLAN_SCHEMA,
        "automatic_checks_passed": True,
    }
    assert (
        json.loads((evidence_root / "validation_report.json").read_text())
        == validation_report
    )
    assert report["automatic_checks_passed"] is True


def test_collection_evidence_path_follows_artifact_contract() -> None:
    dataset = Path(
        "/work/example/artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )

    assert runner._collection_evidence_root(dataset) == Path(
        "/work/example/artifacts/tasks/microwave/202608260100_diversity_s3_v2"
    )
    with pytest.raises(ValueError, match="real_quota_v2"):
        runner._collection_evidence_root(
            dataset.with_name("202608260100_real_quota_v1")
        )


def test_collection_requires_same_timestamp_passing_v2_validation(
    tmp_path: Path,
) -> None:
    dataset_root = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260101_real_quota_v2"
    )
    other_dataset = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )
    other_evidence = _write_validated_evidence(other_dataset)

    with pytest.raises(FileNotFoundError, match="same-timestamp validate-v2"):
        runner.collect_all_tasks(dataset_root)

    assert not runner._collection_evidence_root(dataset_root).exists()
    assert sorted(path.name for path in other_evidence.iterdir()) == [
        "results.jsonl",
        "suite_manifest.json",
        "validation_report.json",
    ]


def test_complete_failed_validation_requires_explicit_collection_override(
    tmp_path: Path,
) -> None:
    dataset_root = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )
    evidence_root = _write_validated_evidence(dataset_root)
    report_path = evidence_root / "validation_report.json"
    report = json.loads(report_path.read_text())
    for field in (
        "automatic_checks_passed",
        "label_checks_passed",
        "safety_checks_passed",
        "execution_checks_passed",
    ):
        report[field] = False
    report_path.write_text(json.dumps(report))

    with pytest.raises(RuntimeError, match="automatic checks"):
        runner._validated_evidence_root(dataset_root)

    actual_root, actual_report = runner._validated_evidence_root(
        dataset_root,
        allow_failed_checks=True,
    )
    assert actual_root == evidence_root
    assert actual_report == report


@pytest.mark.parametrize(
    ("report", "error", "message"),
    (
        ({"automatic_checks_passed": True}, ValueError, "plan_schema"),
        (
            {
                "plan_schema": "microwave_collection_plan_v1",
                "automatic_checks_passed": True,
            },
            ValueError,
            "plan_schema",
        ),
        (
            {"plan_schema": PLAN_SCHEMA, "automatic_checks_passed": False},
            RuntimeError,
            "automatic checks",
        ),
    ),
)
def test_collection_rejects_invalid_validate_v2_gate_without_writing(
    tmp_path: Path,
    report: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    dataset_root = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )
    evidence_root = runner._collection_evidence_root(dataset_root)
    evidence_root.mkdir(parents=True)
    (evidence_root / "validation_report.json").write_text(json.dumps(report))

    with pytest.raises(error, match=message):
        runner.collect_all_tasks(dataset_root)

    assert sorted(path.name for path in evidence_root.iterdir()) == [
        "validation_report.json"
    ]
    assert not dataset_root.exists()


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    (
        ("stage", "diversity_s2", ValueError, "stage"),
        ("suite_case_count", 1130, ValueError, "suite_case_count"),
        ("label_checks_passed", False, RuntimeError, "label_checks_passed"),
        ("safety_checks_passed", False, RuntimeError, "safety_checks_passed"),
        ("execution_checks_passed", False, RuntimeError, "execution_checks_passed"),
        (
            "parallelism",
            {"requested_max_workers": 6, "actual_workers": 7},
            ValueError,
            "workers must match",
        ),
        (
            "parallelism",
            {"requested_max_workers": 7, "actual_workers": 6},
            ValueError,
            "workers must match",
        ),
    ),
)
def test_collection_rejects_tampered_validation_report(
    tmp_path: Path,
    field: str,
    value: object,
    error: type[Exception],
    message: str,
) -> None:
    dataset_root = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )
    evidence_root = _write_validated_evidence(dataset_root)
    report_path = evidence_root / "validation_report.json"
    report = json.loads(report_path.read_text())
    report[field] = value
    report_path.write_text(json.dumps(report))

    with pytest.raises(error, match=message):
        runner.collect_all_tasks(dataset_root)

    assert not (evidence_root / "preflight").exists()
    assert not (evidence_root / "shards").exists()
    assert not dataset_root.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("plan_schema", "microwave_collection_plan_v1"),
        ("case_count", 1130),
        ("parallel_workers", 6),
    ),
)
def test_collection_rejects_tampered_suite_manifest(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    dataset_root = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )
    evidence_root = _write_validated_evidence(dataset_root)
    manifest_path = evidence_root / "suite_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="suite manifest"):
        runner.collect_all_tasks(dataset_root)

    assert not (evidence_root / "preflight").exists()
    assert not dataset_root.exists()


@pytest.mark.parametrize("result_state", ("short", "invalid_json", "non_object"))
def test_collection_rejects_incomplete_or_corrupt_results(
    tmp_path: Path,
    result_state: str,
) -> None:
    dataset_root = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )
    evidence_root = _write_validated_evidence(dataset_root)
    results_path = evidence_root / "results.jsonl"
    if result_state == "short":
        results_path.write_text("{}\n" * (runner.S3_V2_SUITE_CASE_COUNT - 1))
        message = "exactly 1131"
    elif result_state == "invalid_json":
        results_path.write_text(
            "{}\n" * (runner.S3_V2_SUITE_CASE_COUNT - 1) + "not-json\n"
        )
        message = "invalid JSON"
    else:
        results_path.write_text("{}\n" * (runner.S3_V2_SUITE_CASE_COUNT - 1) + "[]\n")
        message = "must be an object"

    with pytest.raises(ValueError, match=message):
        runner.collect_all_tasks(dataset_root)

    assert not (evidence_root / "preflight").exists()
    assert not dataset_root.exists()


@pytest.mark.parametrize(
    ("relative_path", "is_directory"),
    (("preflight", True), ("shards", True), ("parallel_collection_report.json", False)),
)
def test_collection_never_overwrites_existing_collection_evidence(
    tmp_path: Path,
    relative_path: str,
    is_directory: bool,
) -> None:
    dataset_root = (
        tmp_path / "artifacts/datasets/sim/microwave/202608260100_real_quota_v2"
    )
    evidence_root = _write_validated_evidence(dataset_root)
    collision = evidence_root / relative_path
    if is_directory:
        collision.mkdir()
    else:
        collision.write_text("existing evidence")

    with pytest.raises(FileExistsError, match="collection evidence already exists"):
        runner.collect_all_tasks(dataset_root)

    assert collision.exists()
    if not is_directory:
        assert collision.read_text() == "existing evidence"
    assert not dataset_root.exists()


@pytest.mark.parametrize(
    ("task_index", "error_sign", "accepted_error_deg", "rejected_error_deg"),
    [(7, -1.0, 3.0, 10.1), (8, 1.0, 1.9, 2.1), (10, -1.0, 1.9, 2.1)],
)
def test_knob_endpoint_gate_uses_task_specific_stable_endpoint_limit(
    task_index: int,
    error_sign: float,
    accepted_error_deg: float,
    rejected_error_deg: float,
) -> None:
    spec = next(task for task in TASKS if task.task_index == task_index)
    target = 0.0 if task_index in {7, 10} else -np.pi / 2.0
    endpoint = {
        "requested_angle_rad": target,
        "final_angle_rad": target,
        "absolute_error_rad": 0.0,
        "maximum_stable_error_rad": 0.0,
        "stable_samples_rad": [target, target, target],
        "stability_span_rad": 0.0,
    }

    accepted_error = np.deg2rad(accepted_error_deg)
    endpoint["final_angle_rad"] = target + error_sign * accepted_error
    endpoint["absolute_error_rad"] = accepted_error
    endpoint["maximum_stable_error_rad"] = accepted_error
    endpoint["stable_samples_rad"] = [target + error_sign * accepted_error] * 3
    assert runner._knob_endpoint_gate(spec, [endpoint], expected_target_rad=target)

    rejected_error = np.deg2rad(rejected_error_deg)
    endpoint["final_angle_rad"] = target + error_sign * rejected_error
    endpoint["absolute_error_rad"] = rejected_error
    endpoint["maximum_stable_error_rad"] = rejected_error
    endpoint["stable_samples_rad"] = [target + error_sign * rejected_error] * 3
    assert not runner._knob_endpoint_gate(spec, [endpoint], expected_target_rad=target)
