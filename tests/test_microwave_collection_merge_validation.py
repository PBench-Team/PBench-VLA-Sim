from __future__ import annotations

import hashlib
import json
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
    TOTAL_EPISODES,
    config_for_attempt,
    iter_task_slots,
    load_collection_plan,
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
                    **{field: selected[field] for field in PLANNED_FIELDS},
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
    source_payload = {"git_head": "test", "files_sha256": {}}
    source_hash = hashlib.sha256(
        json.dumps(source_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    _write_json(
        root / "meta/source_snapshot.json",
        {**source_payload, "snapshot_sha256": source_hash},
    )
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
            "attempts": TOTAL_EPISODES,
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
    source_payload = {"git_head": "test", "files_sha256": {}}
    source_hash = hashlib.sha256(
        json.dumps(source_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    _write_json(
        root / "meta/source_snapshot.json",
        {**source_payload, "snapshot_sha256": source_hash},
    )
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
            "schema": "microwave_collection_shard_v1",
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


def test_full_validator_uses_seven_workers_and_checks_trace_config(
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

    report = validate_collection_dataset(root)

    assert report["passed"] is True
    assert report["actual_workers"] == 7
    assert len(calls) == TOTAL_EPISODES
    assert report["counts"]["training_videos"] == 972

    trace = root / "meta/expert_traces/episode_000000.json"
    frames = json.loads(trace.read_text())
    del frames[0]["episode_config"]
    _write_json(trace, frames)
    report = validate_collection_dataset(root)
    assert report["passed"] is False
    assert report["failed_episode_count"] == 1
    assert "missing episode_config" in " ".join(report["episode_reports"][0]["errors"])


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
