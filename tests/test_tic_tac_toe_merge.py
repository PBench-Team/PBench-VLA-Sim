from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from tasks.common.recorder import LeRobotV21Writer, StepRecord
from tasks.tic_tac_toe.catalog import instruction_for
from tasks.tic_tac_toe.expert.config import COLLECTION_SCHEMA
from tasks.tic_tac_toe.expert.merge import merge_shards
from tasks.tic_tac_toe.game import BLACK, WHITE
from tasks.tic_tac_toe.layout import (
    SAMPLING_MODE,
    active_zone,
    scene_config,
    scene_config_sha256,
)
from tasks.tic_tac_toe.split import board_position, load_split_manifest, production_rows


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


def _make_shard(
    root: Path,
    *,
    shard_index: int,
    side: str,
) -> None:
    split_manifest = load_split_manifest()
    production = production_rows(split_manifest)
    selected = production[shard_index]
    writer = LeRobotV21Writer(root, fps=25)
    writer.write_episode(
        episode_index=0,
        records=[_record(float(shard_index)), _record(float(shard_index + 1))],
        save_preview=True,
        task=instruction_for(side, selected["optimal_cell"]),
    )
    writer.write_metadata(total_episodes=1)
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
        "schema": COLLECTION_SCHEMA,
        "selection": "production",
        "sampling_mode": SAMPLING_MODE,
        "scene_config": scene_config(),
        "scene_config_sha256": scene_config_sha256(),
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
                "sampling_attempt": 0,
                "active_zone": active_zone(selected["state_id"], selected["layout_seed"]),
                "yaw_mode": "randomized",
                "active_yaw_rad": 0.0 if shard_index == 0 else 0.25,
                "board_position": board_position(selected["layout_seed"]),
                "initial_state": {
                    "active_piece": {
                        "center_m": [0.0, 0.1, 0.015],
                    }
                },
                **selected,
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
    validation_report = json.loads(
        (output / "meta" / "validation_report.json").read_text()
    )
    assert validation_report["manual_review_status"] == "not_required"
    assert validation_report["next_stage_allowed"] is True
    assert [row["selection_index"] for row in manifest["selected_episodes"]] == [0, 1]
    first = pq.read_table(output / "data/chunk-000/episode_000000.parquet")
    second = pq.read_table(output / "data/chunk-000/episode_000001.parquet")
    assert first["episode_index"].to_pylist() == [0, 0]
    assert second["episode_index"].to_pylist() == [1, 1]
    assert first["index"].to_pylist() == [0, 1]
    assert second["index"].to_pylist() == [2, 3]
    assert first["task_index"].to_pylist() == [1, 1]
    assert second["task_index"].to_pylist() == [13, 13]


def test_merge_rejects_scene_configuration_mismatch(tmp_path: Path) -> None:
    shards = [tmp_path / "shard-0", tmp_path / "shard-1"]
    _make_shard(shards[0], shard_index=0, side=BLACK)
    _make_shard(shards[1], shard_index=1, side=WHITE)
    manifest_path = shards[1] / "meta" / "collection_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["scene_config_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest) + "\n")

    with pytest.raises(ValueError, match="scene configuration mismatch"):
        merge_shards(shards, tmp_path / "merged", expected_episodes=2)


def test_merge_preserves_and_validates_preview_checksums(tmp_path: Path) -> None:
    shards = [tmp_path / "shard-0", tmp_path / "shard-1"]
    _make_shard(shards[0], shard_index=0, side=BLACK)
    _make_shard(shards[1], shard_index=1, side=WHITE)

    output = tmp_path / "merged"
    manifest = merge_shards(shards, output, expected_episodes=2)
    checksum_rows = [
        json.loads(line)
        for line in (output / "meta/video_checksums.jsonl").read_text().splitlines()
    ]

    assert manifest["automatic_checks_passed"] is True
    assert all("preview" in row["sha256"] for row in checksum_rows)


def test_merge_rejects_legacy_versioned_manifest(tmp_path: Path) -> None:
    shards = [tmp_path / "shard-0", tmp_path / "shard-1"]
    _make_shard(shards[0], shard_index=0, side=BLACK)
    _make_shard(shards[1], shard_index=1, side=WHITE)
    path = shards[0] / "meta" / "collection_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["version"] = "v1_fixed"
    path.write_text(json.dumps(manifest) + "\n")

    with pytest.raises(ValueError, match="legacy versioned shard"):
        merge_shards(shards, tmp_path / "merged", expected_episodes=2)
