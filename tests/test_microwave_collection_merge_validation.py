from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tasks.common.recorder import VIDEO_KEYS
from tasks.microwave.catalog import TASKS
from tasks.microwave.collection import merge as merge_module
from tasks.microwave.collection import validation as validation_module
from tasks.microwave.collection.merge import merge_shards
from tasks.microwave.collection.validation import validate_collection_dataset
from tasks.microwave.collection_plan import (
    KNOB_INITIAL_MODE,
    PLAN_SCHEMA,
    TOTAL_EPISODES,
    TOTAL_MAX_ATTEMPTS,
    config_for_attempt,
    iter_task_slots,
    load_collection_plan,
)
from tasks.microwave.collection.validation import (
    MERGED_MANIFEST_SCHEMA,
    REQUIRED_SOURCE_SNAPSHOT_PATHS,
)

PLANNED_FIELDS = (
    "task_index",
    "task_id",
    "plan_slot",
    "global_slot",
    "retry_index",
    "seed",
    "path_template",
    "tempo_profile",
    "strata",
    "episode_config",
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _constant_stats(value: int) -> dict:
    return {
        "mean": [float(value)],
        "std": [0.0],
        "min": [float(value)],
        "max": [float(value)],
    }


def _stats(episode_index: int, task_index: int, frame_index: int) -> dict:
    return {
        "episode_index": episode_index,
        "stats": {
            "episode_index": _constant_stats(episode_index),
            "task_index": _constant_stats(task_index),
            "index": _constant_stats(frame_index),
        },
    }


def _candidate(plan_slot: int) -> dict:
    axis = "x" if plan_slot % 2 == 0 else "y"
    fixed_side = "negative" if plan_slot % 4 < 2 else "positive"
    return {
        "candidate_id": f"{axis}_candidate_{plan_slot % 8}",
        "fixed_jaw_side": fixed_side,
    }


def _knob_endpoint(selected: dict, error_rad: float = 0.01) -> list[dict]:
    target = float(selected["episode_config"]["knob_final_angle_rad"])
    samples = [target - error_rad, target, target + error_rad]
    return [
        {
            "requested_angle_rad": target,
            "final_angle_rad": samples[-1],
            "absolute_error_rad": error_rad,
            "maximum_stable_error_rad": error_rad,
            "stable_samples_rad": samples,
            "stability_span_rad": 2.0 * error_rad,
        }
    ]


def _source_snapshot() -> dict:
    payload = {
        "git_head": "test",
        "files_sha256": {path: "0" * 64 for path in REQUIRED_SOURCE_SNAPSHOT_PATHS},
    }
    source_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {**payload, "snapshot_sha256": source_hash}


def _parquet(path: Path, *, episode: int, index: int, task: int) -> None:
    pq.write_table(
        pa.table(
            {
                "frame_index": pa.array([0], type=pa.int64()),
                "episode_index": pa.array([episode], type=pa.int64()),
                "index": pa.array([index], type=pa.int64()),
                "task_index": pa.array([task], type=pa.int64()),
            }
        ),
        path,
    )


def _make_dataset_dirs(root: Path) -> None:
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/expert_traces").mkdir(parents=True)
    for key in (*VIDEO_KEYS, "preview"):
        (root / "videos/chunk-000" / key).mkdir(parents=True)


def _selected_row(task_index: int, plan_slot: int, episode_index: int) -> dict:
    planned = config_for_attempt(task_index, plan_slot, 0).to_dict()
    row = {
        **planned,
        "episode_index": episode_index,
        "attempt_index": plan_slot + 1,
        "instruction": TASKS[task_index].instruction,
        "frame_count": 1,
    }
    if task_index in (4, 10):
        row["tiramisu_candidate"] = _candidate(plan_slot)
    if task_index in (7, 8, 9, 10):
        row["knob_endpoints"] = _knob_endpoint(row)
    return row


def _write_episode_files(
    root: Path,
    *,
    local_episode: int,
    local_index: int,
    parquet_task_index: int,
    selected: dict,
) -> dict[str, str]:
    name = f"episode_{local_episode:06d}"
    _parquet(
        root / "data/chunk-000" / f"{name}.parquet",
        episode=local_episode,
        index=local_index,
        task=parquet_task_index,
    )
    hashes = {}
    for key in VIDEO_KEYS:
        video = root / "videos/chunk-000" / key / f"{name}.mp4"
        video.write_bytes(f"{key}/{selected['global_slot']}".encode())
        hashes[key] = hashlib.sha256(video.read_bytes()).hexdigest()
    _write_json(
        root / "meta/expert_traces" / f"{name}.json",
        [
            {
                "frame_index": 0,
                **{field: selected[field] for field in PLANNED_FIELDS},
                **(
                    {"knob_endpoints": selected["knob_endpoints"]}
                    if "knob_endpoints" in selected
                    else {}
                ),
            }
        ],
    )
    return hashes


def _write_formal_dataset(root: Path) -> None:
    _make_dataset_dirs(root)
    selected_rows = []
    episode_rows = []
    stats_rows = []
    checksum_rows = []
    trial_rows = []
    for task in TASKS:
        for slot in iter_task_slots(task.task_id):
            episode_index = slot.global_slot
            selected = _selected_row(task.task_index, slot.plan_slot, episode_index)
            selected["attempt_index"] = episode_index + 1
            hashes = _write_episode_files(
                root,
                local_episode=episode_index,
                local_index=episode_index,
                parquet_task_index=task.task_index,
                selected=selected,
            )
            selected_rows.append(selected)
            episode_rows.append(
                {
                    "episode_index": episode_index,
                    "tasks": [task.instruction],
                    "length": 1,
                }
            )
            stats_rows.append(_stats(episode_index, task.task_index, episode_index))
            checksum_rows.append({"episode_index": episode_index, "sha256": hashes})
            trial_rows.append(
                {
                    "attempt_index": episode_index + 1,
                    "episode_index": episode_index,
                    "success": True,
                    "reject_reason": None,
                    "trial": {
                        "safety": {"passed": True},
                        "action_norms": {"passed": True},
                        "expert": {"evaluation": {"success": True}},
                    },
                    "final_metrics": {
                        "env_success": True,
                        "effective_success": True,
                    },
                    **{field: selected[field] for field in PLANNED_FIELDS},
                    **(
                        {"knob_endpoints": selected["knob_endpoints"]}
                        if "knob_endpoints" in selected
                        else {}
                    ),
                }
            )
    _write_jsonl(root / "meta/episodes.jsonl", episode_rows)
    _write_jsonl(root / "meta/episodes_stats.jsonl", stats_rows)
    _write_jsonl(root / "meta/video_checksums.jsonl", checksum_rows)
    _write_jsonl(root / "meta/trials.jsonl", trial_rows)
    config_rows = [
        {
            "episode_index": row["episode_index"],
            **{field: row[field] for field in PLANNED_FIELDS},
        }
        for row in selected_rows
    ]
    _write_jsonl(root / "meta/episode_configs.jsonl", config_rows)
    _write_jsonl(
        root / "meta/tasks.jsonl",
        [{"task_index": task.task_index, "task": task.instruction} for task in TASKS],
    )
    _write_json(root / "meta/modality.json", {})
    plan_payload = load_collection_plan().to_dict()
    _write_json(root / "meta/collection_plan.json", plan_payload)
    source_payload = _source_snapshot()
    source_hash = source_payload["snapshot_sha256"]
    _write_json(root / "meta/source_snapshot.json", source_payload)
    _write_json(
        root / "meta/info.json",
        {
            "total_episodes": TOTAL_EPISODES,
            "total_frames": TOTAL_EPISODES,
            "total_tasks": len(TASKS),
            "total_videos": TOTAL_EPISODES * len(VIDEO_KEYS),
            "splits": {"train": f"0:{TOTAL_EPISODES}"},
        },
    )
    _write_json(
        root / "meta/collection_manifest.json",
        {
            "schema": MERGED_MANIFEST_SCHEMA,
            "requested_episodes": TOTAL_EPISODES,
            "successful_episodes": TOTAL_EPISODES,
            "attempts": TOTAL_EPISODES,
            "max_attempts": TOTAL_MAX_ATTEMPTS,
            "hard_failures": [],
            "collection_plan_sha256": hashlib.sha256(
                json.dumps(plan_payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "episode_configs_sha256": hashlib.sha256(
                (root / "meta/episode_configs.jsonl").read_bytes()
            ).hexdigest(),
            "source_snapshot_sha256": source_hash,
            "selected_episodes": selected_rows,
        },
    )


def _write_shard(root: Path, task_index: int) -> None:
    _make_dataset_dirs(root)
    task = TASKS[task_index]
    task_plan = load_collection_plan().tasks[task_index]
    selected_rows = []
    episode_rows = []
    stats_rows = []
    checksum_rows = []
    trial_rows = []
    # Deliberately reverse plan slots so merge order cannot follow local episode order.
    slots = list(iter_task_slots(task.task_id))[::-1]
    for local_episode, slot in enumerate(slots):
        selected = _selected_row(task_index, slot.plan_slot, local_episode)
        selected["attempt_index"] = local_episode + 1
        hashes = _write_episode_files(
            root,
            local_episode=local_episode,
            local_index=local_episode,
            parquet_task_index=0,
            selected=selected,
        )
        selected_rows.append(selected)
        episode_rows.append(
            {
                "episode_index": local_episode,
                "tasks": [task.instruction],
                "length": 1,
            }
        )
        stats_rows.append(_stats(local_episode, 0, local_episode))
        checksum_rows.append({"episode_index": local_episode, "sha256": hashes})
        trial_rows.append(
            {
                "attempt_index": local_episode + 1,
                "episode_index": local_episode,
                **{field: selected[field] for field in PLANNED_FIELDS},
                **(
                    {"knob_endpoints": selected["knob_endpoints"]}
                    if "knob_endpoints" in selected
                    else {}
                ),
            }
        )
    _write_jsonl(root / "meta/episodes.jsonl", episode_rows)
    _write_jsonl(root / "meta/episodes_stats.jsonl", stats_rows)
    _write_jsonl(root / "meta/video_checksums.jsonl", checksum_rows)
    _write_jsonl(root / "meta/trials.jsonl", trial_rows)
    _write_jsonl(
        root / "meta/tasks.jsonl", [{"task_index": 0, "task": task.instruction}]
    )
    _write_json(root / "meta/modality.json", {"contract": "test"})
    source_payload = _source_snapshot()
    source_hash = source_payload["snapshot_sha256"]
    _write_json(root / "meta/source_snapshot.json", source_payload)
    plan_payload = load_collection_plan().to_dict()
    _write_json(root / "meta/collection_plan.json", plan_payload)
    _write_json(
        root / "meta/info.json",
        {
            "codebase_version": "test",
            "robot_type": "sim_so101",
            "fps": 25,
            "features": {},
            "units": {},
            "total_episodes": task_plan.episodes,
            "total_frames": task_plan.episodes,
            "total_tasks": 1,
            "total_videos": task_plan.episodes * len(VIDEO_KEYS),
        },
    )
    _write_json(
        root / "meta/collection_manifest.json",
        {
            "schema": PLAN_SCHEMA,
            "task": "microwave",
            "task_index": task_index,
            "task_id": task.task_id,
            "requested_episodes": task_plan.episodes,
            "successful_episodes": task_plan.episodes,
            "attempts": task_plan.episodes,
            "max_attempts": task_plan.max_attempts,
            "automatic_checks_passed": True,
            "hard_failures": [],
            "outcome_counts": {"success": task_plan.episodes},
            "plan_sha256": hashlib.sha256(
                json.dumps(plan_payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "source_snapshot_sha256": source_hash,
            "selected_episodes": selected_rows,
            "collection_wall_time_s": 1.0,
        },
    )


@pytest.mark.parametrize("workers", [1, 2, 7])
def test_full_validator_respects_workers_and_checks_trace_config(
    workers,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "dataset"
    _write_formal_dataset(root)
    calls = []
    monkeypatch.setattr(
        validation_module,
        "validate_episode_files",
        lambda _root, episode, *_args: calls.append(episode) or {},
    )

    report = validate_collection_dataset(root, max_workers=workers)

    assert report["passed"] is True
    assert report["actual_workers"] == workers
    assert len(calls) == TOTAL_EPISODES
    assert report["counts"]["training_videos"] == 972
    for task_id in (
        "turn_knob_left_to_right",
        "turn_knob_right_to_left",
        "turn_knob_right_to_left_then_open_door_then_pull_drawer",
        "place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_turn_knob_left_to_right",
    ):
        distribution = report["knob_initial_mode_distribution"][task_id]
        assert distribution["mode_counts"] == {"exact": 24, "varied": 16}
        assert distribution["varied_initial_bins"] == {0: 4, 1: 4, 2: 4, 3: 4}

    trace = root / "meta/expert_traces/episode_000000.json"
    frames = json.loads(trace.read_text())
    del frames[0]["episode_config"]
    _write_json(trace, frames)
    report = validate_collection_dataset(root, max_workers=workers)
    assert report["passed"] is False
    assert report["failed_episode_count"] == 1
    assert "missing episode_config" in " ".join(report["episode_reports"][0]["errors"])


def test_knob_endpoint_validator_relaxes_only_atomic_task7() -> None:
    error = math.radians(3.0)
    row = {
        "episode_config": {"knob_final_angle_rad": 0.0},
        "knob_endpoints": [
            {
                "requested_angle_rad": 0.0,
                "final_angle_rad": -error,
                "absolute_error_rad": error,
                "maximum_stable_error_rad": error,
                "stable_samples_rad": [-error, -error, -error],
                "stability_span_rad": 0.0,
            }
        ],
    }

    assert (
        validation_module._knob_endpoint_errors(row, task_index=7, label="task7") == []
    )
    assert "exceeds 2 degrees" in " ".join(
        validation_module._knob_endpoint_errors(row, task_index=10, label="task10")
    )


def test_validator_rejects_unstable_knob_endpoint_and_exact_rate_below_80_percent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "dataset"
    _write_formal_dataset(root)
    monkeypatch.setattr(validation_module, "validate_episode_files", lambda *_: {})

    manifest_path = root / "meta/collection_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    selected = next(
        row for row in manifest["selected_episodes"] if row["task_index"] == 8
    )
    target = float(selected["episode_config"]["knob_final_angle_rad"])
    endpoint = {
        "requested_angle_rad": target,
        "final_angle_rad": target + 0.04,
        "absolute_error_rad": 0.04,
        "maximum_stable_error_rad": 0.04,
        "stable_samples_rad": [target + 0.03, target + 0.035, target + 0.04],
        "stability_span_rad": 0.01,
    }
    selected["knob_endpoints"] = [endpoint]
    _write_json(manifest_path, manifest)
    trials_path = root / "meta/trials.jsonl"
    trials = _read_jsonl(trials_path)
    matching_trial = next(
        row for row in trials if row["attempt_index"] == selected["attempt_index"]
    )
    matching_trial["knob_endpoints"] = [endpoint]
    trace_path = (
        root / "meta/expert_traces" / f"episode_{selected['episode_index']:06d}.json"
    )
    trace = json.loads(trace_path.read_text())
    trace[0]["knob_endpoints"] = [endpoint]
    _write_json(trace_path, trace)

    report = validate_collection_dataset(root)
    assert report["passed"] is False
    assert "exceeds 2 degrees" in " ".join(report["distribution_errors"])

    _write_formal_dataset(root := tmp_path / "rate_dataset")
    trials_path = root / "meta/trials.jsonl"
    trials = _read_jsonl(trials_path)
    exact = next(
        row
        for row in trials
        if row["task_index"] == 7 and row["strata"][KNOB_INITIAL_MODE] == "exact"
    )
    for retry_index in range(1, 8):
        planned = config_for_attempt(7, exact["plan_slot"], retry_index).to_dict()
        trials.append(
            {
                "attempt_index": TOTAL_EPISODES + retry_index,
                "episode_index": None,
                "success": False,
                **planned,
            }
        )
    _write_jsonl(trials_path, trials)
    manifest_path = root / "meta/collection_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["attempts"] = len(trials)
    _write_json(manifest_path, manifest)

    report = validate_collection_dataset(root)
    assert report["passed"] is False
    assert (
        report["attempt_success_rates"]["knob_initial_mode"][
            "turn_knob_left_to_right:exact"
        ]["rate"]
        < 0.8
    )
    assert "knob_initial_mode" in " ".join(report["distribution_errors"])


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("safety", "safety gate did not pass"),
        ("action_norms", "action-norm gate did not pass"),
        ("semantic", "semantic evaluation did not pass"),
        ("final_metrics", "final metrics did not pass"),
    ),
)
def test_validator_rechecks_accepted_trial_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    message: str,
) -> None:
    root = tmp_path / mutation
    _write_formal_dataset(root)
    monkeypatch.setattr(validation_module, "validate_episode_files", lambda *_: {})
    trials_path = root / "meta/trials.jsonl"
    trials = _read_jsonl(trials_path)
    if mutation == "safety":
        trials[0]["trial"]["safety"]["passed"] = False
    elif mutation == "action_norms":
        trials[0]["trial"]["action_norms"]["passed"] = False
    elif mutation == "semantic":
        trials[0]["trial"]["expert"]["evaluation"]["success"] = False
    else:
        trials[0]["final_metrics"]["effective_success"] = False
    _write_jsonl(trials_path, trials)

    report = validate_collection_dataset(root)

    assert report["passed"] is False
    assert message in " ".join(report["metadata_errors"])


def test_validator_allows_rejected_safety_trial_without_episode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "rejected_safety"
    _write_formal_dataset(root)
    monkeypatch.setattr(validation_module, "validate_episode_files", lambda *_: {})
    trials_path = root / "meta/trials.jsonl"
    trials = _read_jsonl(trials_path)
    rejected = deepcopy(trials[0])
    planned = config_for_attempt(0, 0, 1).to_dict()
    rejected.update(
        attempt_index=TOTAL_EPISODES + 1,
        episode_index=None,
        success=False,
        reject_reason="safety_gate",
        final_metrics={"env_success": False, "effective_success": False},
    )
    rejected.update({field: planned[field] for field in PLANNED_FIELDS})
    rejected["trial"]["safety"]["passed"] = False
    rejected["trial"]["action_norms"]["passed"] = False
    rejected["trial"]["expert"]["evaluation"]["success"] = False
    trials.append(rejected)
    _write_jsonl(trials_path, trials)
    manifest_path = root / "meta/collection_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["attempts"] = len(trials)
    _write_json(manifest_path, manifest)

    report = validate_collection_dataset(root)

    assert report["passed"] is True
    assert report["metadata_errors"] == []


def test_merge_reorders_shards_and_rewrites_all_canonical_indices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shards = [tmp_path / f"task{task.task_index}" for task in TASKS]
    for task, shard in zip(TASKS, shards, strict=True):
        _write_shard(shard, task.task_index)
    monkeypatch.setattr(
        merge_module,
        "validate_collection_dataset",
        lambda *_args, **_kwargs: {"passed": True, "actual_workers": 7},
    )
    output = tmp_path / "merged"

    manifest = merge_shards(shards[::-1], output)

    assert manifest["automatic_checks_passed"] is True
    assert [row["episode_index"] for row in manifest["selected_episodes"]] == list(
        range(TOTAL_EPISODES)
    )
    assert [row["global_slot"] for row in manifest["selected_episodes"]] == list(
        range(TOTAL_EPISODES)
    )
    first = pq.read_table(output / "data/chunk-000/episode_000000.parquet")
    boundary = pq.read_table(output / "data/chunk-000/episode_000020.parquet")
    last = pq.read_table(output / "data/chunk-000/episode_000323.parquet")
    assert first["episode_index"].to_pylist() == [0]
    assert first["index"].to_pylist() == [0]
    assert first["task_index"].to_pylist() == [0]
    assert boundary["task_index"].to_pylist() == [1]
    assert last["episode_index"].to_pylist() == [323]
    assert last["index"].to_pylist() == [323]
    assert last["task_index"].to_pylist() == [10]
    assert (
        sum(
            len(list((output / "videos/chunk-000" / key).glob("*.mp4")))
            for key in VIDEO_KEYS
        )
        == 972
    )
    assert manifest["collection_plan_sha256"]
    assert manifest["source_snapshot_sha256"]
    with pytest.raises(FileExistsError, match="output already exists"):
        merge_shards(shards, output)

    monkeypatch.setattr(
        merge_module,
        "validate_collection_dataset",
        lambda *_args, **_kwargs: {"passed": False, "actual_workers": 7},
    )
    rejected = tmp_path / "rejected"
    with pytest.raises(RuntimeError, match="failed full validation"):
        merge_shards(shards, rejected)
    evidence = tmp_path / ".rejected.incomplete/meta/merge_failure.json"
    assert json.loads(evidence.read_text())["incomplete_dataset_preserved"] is True
