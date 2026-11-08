from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tasks.common.recorder import VIDEO_KEYS
from tasks.desk01_v2.collection import merge as merge_module
from tasks.desk01_v2.collection import runner as runner_module


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _constant_stats(value: int) -> dict[str, list[float]]:
    return {
        "mean": [float(value)],
        "std": [0.0],
        "min": [float(value)],
        "max": [float(value)],
    }


def _make_shard(
    root: Path,
    *,
    scene_id: str,
    catalog_task_index: int,
    instruction: str,
    sampling_mode: str,
) -> None:
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/expert_traces").mkdir(parents=True)
    for key in (*VIDEO_KEYS, "preview"):
        (root / "videos/chunk-000" / key).mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0], type=pa.int64()),
                "index": pa.array([0], type=pa.int64()),
                "task_index": pa.array([0], type=pa.int64()),
            }
        ),
        root / "data/chunk-000/episode_000000.parquet",
    )
    checksums = {}
    for key in VIDEO_KEYS:
        path = root / f"videos/chunk-000/{key}/episode_000000.mp4"
        path.write_bytes(f"{scene_id}-{key}".encode())
        checksums[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "meta/expert_traces/episode_000000.json").write_text("[]\n")
    _write_jsonl(
        root / "meta/episodes.jsonl",
        [{"episode_index": 0, "tasks": [instruction], "length": 1}],
    )
    _write_jsonl(
        root / "meta/episodes_stats.jsonl",
        [
            {
                "episode_index": 0,
                "stats": {
                    "episode_index": _constant_stats(0),
                    "index": _constant_stats(0),
                    "task_index": _constant_stats(0),
                },
            }
        ],
    )
    _write_jsonl(
        root / "meta/video_checksums.jsonl",
        [{"episode_index": 0, "sha256": checksums}],
    )
    _write_jsonl(
        root / "meta/trials.jsonl",
        [
            {
                "attempt_index": 1,
                "episode_index": 0,
                "trial": {"timings_s": {"attempt_total": 1.0}},
            }
        ],
    )
    _write_jsonl(
        root / "meta/tasks.jsonl",
        [{"task_index": 0, "task": instruction}],
    )
    (root / "meta/modality.json").write_text(json.dumps({"test": True}) + "\n")
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "robot_type": "sim_so101",
                "total_episodes": 1,
                "total_frames": 1,
                "total_tasks": 1,
                "total_videos": len(VIDEO_KEYS),
                "fps": 30,
                "features": {"task_index": {"dtype": "int64"}},
                "units": {"task_index": "none"},
            }
        )
        + "\n"
    )
    manifest = {
        "schema": "lerobot_v2.1_tricam",
        "task": "desk01_v2",
        "scene_catalog_sha256": "catalog-hash",
        "video_keys": list(VIDEO_KEYS),
        "requested_episodes": 1,
        "successful_episodes": 1,
        "attempts": 1,
        "physics_passes": 1,
        "planning_successes": 1,
        "executed_rollouts": 1,
        "successful_dynamic_rollouts": 1,
        "prepared_executions": 1,
        "top1_successes": 1,
        "success_at_2": 1,
        "rollout_successes": 1,
        "requested_scene_tasks": [
            {"scene_id": scene_id, "task_index": catalog_task_index}
        ],
        "recording_mode": "offline",
        "observation_action_alignment": "causal",
        "base_control_hz": 30,
        "expert_hz": 30,
        "dataset_fps": 30,
        "action_hold_control_ticks": 1,
        "control_ticks_per_sample": 1,
        "action_covers_full_sample_interval": True,
        "eef_rotation_continuity": "unwrapped",
        "max_grasp_attempts": 2,
        "target_expert_success_rate": 0.8,
        "minimum_reliability_samples": 20,
        "sampling_mode": sampling_mode,
        "cuboid_upright_probability": 0.5,
        "layout_version": "test_layout",
        "motion_style_version": "test_style",
        "object_order": "left_to_right",
        "inter_object_transition": "continuous",
        "collection_wall_time_s": 1.0,
        "selected_episodes": [
            {
                "episode_index": 0,
                "attempt_index": 1,
                "task_index": catalog_task_index,
                "layout_id": f"{scene_id}_layout",
            }
        ],
    }
    (root / "meta/collection_manifest.json").write_text(
        json.dumps(manifest) + "\n"
    )


def test_merge_builds_global_task_table_and_reindexes_parquet(
    tmp_path: Path,
    monkeypatch,
) -> None:
    shards = [tmp_path / "d1", tmp_path / "d4"]
    _make_shard(
        shards[0],
        scene_id="D1",
        catalog_task_index=0,
        instruction="place blue block",
        sampling_mode="task_layout",
    )
    _make_shard(
        shards[1],
        scene_id="D4",
        catalog_task_index=2,
        instruction="place red block",
        sampling_mode="task_layout_restricted",
    )
    monkeypatch.setattr(merge_module, "validate_episode_files", lambda *args: None)

    output = tmp_path / "desk01"
    manifest = merge_module.merge_shards(shards, output, expected_episodes=2)

    tasks = [
        json.loads(line)
        for line in (output / "meta/tasks.jsonl").read_text().splitlines()
    ]
    assert tasks == [
        {"task_index": 0, "task": "place blue block"},
        {"task_index": 1, "task": "place red block"},
    ]
    assert json.loads((output / "meta/info.json").read_text())["total_tasks"] == 2
    assert pq.read_table(
        output / "data/chunk-000/episode_000001.parquet"
    )["task_index"].to_pylist() == [1]
    stats = [
        json.loads(line)
        for line in (output / "meta/episodes_stats.jsonl").read_text().splitlines()
    ]
    assert stats[1]["stats"]["task_index"]["mean"] == [1.0]
    assert manifest["sampling_mode"] == "mixed"
    assert manifest["requested_scene_tasks"] == [
        {"scene_id": "D1", "task_index": 0},
        {"scene_id": "D4", "task_index": 2},
    ]
    assert manifest["selected_episodes"][1]["task_index"] == 1
    assert manifest["selected_episodes"][1]["scene_task_index"] == 2


def test_full_collection_merges_task_outputs_into_final_dataset(
    tmp_path: Path,
    monkeypatch,
) -> None:
    planned = [
        ("D1", 0, {"segments": [{"episodes": 1}]}),
        ("D2", 0, {"segments": [{"episodes": 1}]}),
    ]
    monkeypatch.setattr(runner_module, "load_collection_plan", lambda: {})
    monkeypatch.setattr(runner_module, "planned_tasks", lambda plan: planned)

    def fake_collect(scene_id, task_index, output_dir, *args):
        output_dir.mkdir(parents=True)
        return {
            "scene_id": scene_id,
            "task_index": task_index,
            "output_dir": str(output_dir),
            "manifest": {"successful_episodes": 1},
        }

    merged = {}

    def fake_merge(shards, output_dir, *, expected_episodes):
        merged.update(
            shards=shards,
            output_dir=output_dir,
            expected_episodes=expected_episodes,
        )
        (output_dir / "meta").mkdir(parents=True)
        _write_jsonl(
            output_dir / "meta/tasks.jsonl",
            [
                {"task_index": 0, "task": "task one"},
                {"task_index": 1, "task": "task two"},
            ],
        )
        return {"successful_episodes": 2, "num_shards": 2}

    monkeypatch.setattr(runner_module, "_collect_task_job", fake_collect)
    monkeypatch.setattr(runner_module, "merge_shards", fake_merge)
    output = tmp_path / "desk01"
    staging = tmp_path / "work/task_shards"

    summary = runner_module.collect_all(output, staging_root=staging)

    assert summary["complete"] is True
    assert summary["automatic_checks_passed"] is True
    assert summary["merge"]["total_tasks"] == 2
    assert merged["expected_episodes"] == 2
    assert [path.relative_to(staging).as_posix() for path in merged["shards"]] == [
        "D1/task0_lerobot_v21",
        "D2/task0_lerobot_v21",
    ]
    assert (output / "meta/collection_summary.json").is_file()
