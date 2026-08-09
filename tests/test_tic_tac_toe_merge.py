from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tasks.common.recorder import LeRobotV21Writer, StepRecord
from tasks.tic_tac_toe.catalog import INSTRUCTIONS
from tasks.tic_tac_toe.expert.merge import merge_shards
from tasks.tic_tac_toe.game import BLACK, WHITE
from tasks.tic_tac_toe.split import build_v1_split_manifest


def _record(value: float) -> StepRecord:
    image = np.full((480, 640, 3), int(value), dtype=np.uint8)
    joints = np.full(6, value, dtype=np.float32)
    eef = np.full(7, value, dtype=np.float32)
    return StepRecord(
        observation_state=joints,
        action=joints,
        eef_state=eef,
        eef_action=eef,
        wrist_image=image,
        left_rear_image=image,
        right_rear_image=image,
        stage="test",
        tcp_pos=[0.0, 0.0, 0.0],
        target_pos=[0.0, 0.0, 0.0],
        env_success=True,
        effective_success=True,
    )


def _make_shard(root: Path, *, shard_index: int, side: str) -> None:
    writer = LeRobotV21Writer(root, fps=25)
    writer.write_episode(
        episode_index=0,
        records=[_record(float(shard_index)), _record(float(shard_index + 1))],
        save_preview=False,
        task=INSTRUCTIONS[side],
    )
    writer.write_metadata(total_episodes=1)
    split_manifest = build_v1_split_manifest()
    (writer.meta_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest) + "\n"
    )
    (writer.meta_dir / "source_snapshot.json").write_text(
        json.dumps({"snapshot_sha256": "source-hash"}) + "\n"
    )
    (writer.meta_dir / "trials.jsonl").write_text(
        json.dumps(
            {
                "attempt_index": 1,
                "episode_index": 0,
                "success": True,
                "trial": {"selection_index": shard_index},
            }
        )
        + "\n"
    )
    manifest = {
        "selection": "production",
        "automatic_checks_passed": True,
        "saved_episodes": 1,
        "scheduled_instances": 1,
        "num_shards": 2,
        "shard_index": shard_index,
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "split_version": "v1_seed42",
        "source_snapshot_sha256": "source-hash",
        "top1_successes": 1,
        "candidate_attempts": 1,
        "hard_failures": [],
        "outcome_counts": {"success": 1},
        "recording_mode": "offline",
        "observation_action_alignment": "causal",
        "action_hold_control_ticks": 2,
        "eef_rotation_continuity": "unwrapped",
        "collection_wall_time_s": 1.0,
        "selected_episodes": [
            {
                "episode_index": 0,
                "selection_index": shard_index,
                "attempt_index": 1,
                **split_manifest["collection"]["production_300"][shard_index],
            }
        ],
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(manifest) + "\n"
    )


def test_merge_reindexes_episodes_frames_tasks_and_trials(tmp_path: Path) -> None:
    shards = [tmp_path / "shard-0", tmp_path / "shard-1"]
    _make_shard(shards[0], shard_index=0, side=BLACK)
    _make_shard(shards[1], shard_index=1, side=WHITE)
    output = tmp_path / "merged"
    manifest = merge_shards(shards, output, expected_episodes=2)

    assert manifest["automatic_checks_passed"] is True
    assert [row["selection_index"] for row in manifest["selected_episodes"]] == [0, 1]
    first = pq.read_table(output / "data/chunk-000/episode_000000.parquet")
    second = pq.read_table(output / "data/chunk-000/episode_000001.parquet")
    assert first["episode_index"].to_pylist() == [0, 0]
    assert second["episode_index"].to_pylist() == [1, 1]
    assert first["index"].to_pylist() == [0, 1]
    assert second["index"].to_pylist() == [2, 3]
    assert first["task_index"].to_pylist() == [0, 0]
    assert second["task_index"].to_pylist() == [1, 1]
