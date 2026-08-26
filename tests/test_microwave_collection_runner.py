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
from tasks.microwave.collection_plan import PlannedEpisodeConfig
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


def test_ordinary_failure_retries_the_same_slot_and_renders_only_successes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_four_slot_plan(tmp_path, monkeypatch)
    calls = []

    def fake_execute(spec, planned):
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


def test_safety_failure_stops_before_render_and_retains_trial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_four_slot_plan(tmp_path, monkeypatch)
    rendered = []

    def hard_failure(spec, planned):
        return runner._AttemptExecution(
            trial=_trial(planned),
            snapshots=[SimpleNamespace()],
            accepted=False,
            hard_failure=True,
            reject_reason="safety_gate",
        )

    monkeypatch.setattr(runner, "_execute_attempt", hard_failure)
    monkeypatch.setattr(
        runner,
        "_materialize",
        lambda planned, snapshots: rendered.append(planned) or [_record()],
    )

    with pytest.raises(RuntimeError, match="task shard gate failed"):
        runner.collect_task_shard(tmp_path / "shard", "open_door")

    assert rendered == []
    writer = _FakeWriter.instances[-1]
    assert len(writer.trials) == 1
    assert writer.episodes == []
    manifest = json.loads((writer.meta_dir / "collection_manifest.json").read_text())
    assert manifest["attempts"] == 1
    assert manifest["stop_reason"] == "safety_gate"
    assert manifest["hard_failures"][0]["plan_slot"] == 0
    assert manifest["automatic_checks_passed"] is False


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
        lambda spec, planned: runner._AttemptExecution(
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


def test_bounded_scheduler_stops_new_submissions_after_hard_failure(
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
    with pytest.raises(ValueError, match="max_workers=7"):
        runner.run_collection_preflight(invalid, max_workers=6)
    assert not invalid.exists()


def test_parallel_collection_merges_only_after_every_shard_passes(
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
    output = tmp_path / "dataset"
    report = runner.collect_all_tasks(output)

    assert len(captured["shards"]) == 11
    assert captured["output_dir"] == output
    assert captured["merge_workers"] == 7
    assert preflight_calls == [
        (
            tmp_path / ".dataset_s3_collection" / "preflight",
            {"max_workers": 7, "save_preview": True},
        )
    ]
    assert report["preflight"]["automatic_checks_passed"] is True
    assert report["automatic_checks_passed"] is True


def test_collection_evidence_path_follows_artifact_contract() -> None:
    dataset = Path(
        "/work/example/artifacts/datasets/sim/microwave/202608260100_real_quota_v1"
    )

    assert runner._collection_evidence_root(dataset) == Path(
        "/work/example/artifacts/tasks/microwave/202608260100_s3_collection"
    )
