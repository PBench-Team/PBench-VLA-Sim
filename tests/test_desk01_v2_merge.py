from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tasks.common.recorder import VIDEO_KEYS, LeRobotV21Writer, StepRecord
from tasks.desk01_v2.expert.merge import _aggregate_manifest, merge_shards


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


def _make_shard(root: Path, *, shard_index: int) -> None:
    writer = LeRobotV21Writer(root, fps=25)
    writer.write_episode(
        episode_index=0,
        records=[_record(float(shard_index)), _record(float(shard_index + 1))],
        save_preview=True,
        task="test instruction",
    )
    writer.write_metadata(total_episodes=1)
    (writer.meta_dir / "trials.jsonl").write_text(
        json.dumps(
            {
                "attempt_index": 1,
                "episode_index": 0,
                "success": True,
                "trial": {"timings_s": {}},
            }
        )
        + "\n"
    )
    manifest = {
        "schema": "desk01_v2_collection_v1",
        "task": "desk01_v2",
        "scene_catalog_sha256": "scene-hash",
        "video_keys": list(VIDEO_KEYS),
        "requested_scene_tasks": ["D4/task0"],
        "requested_episodes": 1,
        "successful_episodes": 1,
        "attempts": 1,
        "prepared_executions": 1,
        "top1_successes": 1,
        "success_at_2": 1,
        "rollout_successes": 1,
        "target_expert_success_rate": 0.8,
        "minimum_reliability_samples": 20,
        "object_order": "left_to_right",
        "action_hold_control_ticks": 2,
        "selected_episodes": [
            {
                "episode_index": 0,
                "attempt_index": 1,
                "layout_id": f"layout-{shard_index}",
            }
        ],
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(manifest) + "\n"
    )


def _manifest(action_hold_control_ticks: int | None = 2) -> dict:
    manifest = {
        "target_expert_success_rate": 0.8,
        "minimum_reliability_samples": 20,
    }
    if action_hold_control_ticks is not None:
        manifest["action_hold_control_ticks"] = action_hold_control_ticks
    return manifest


def _aggregate(manifests: list[dict]) -> dict:
    return _aggregate_manifest(
        [Path(f"shard-{index}") for index in range(len(manifests))],
        manifests,
        [],
        [],
    )


def test_aggregate_manifest_preserves_action_hold_contract() -> None:
    assert _aggregate([_manifest(), _manifest()])["action_hold_control_ticks"] == 2


def test_aggregate_manifest_rejects_missing_or_mismatched_action_hold() -> None:
    with pytest.raises(ValueError, match="missing required manifest field"):
        _aggregate([_manifest(), _manifest(None)])
    with pytest.raises(ValueError, match="shards disagree"):
        _aggregate([_manifest(2), _manifest(1)])


def test_merge_preserves_and_validates_preview_checksums(tmp_path: Path) -> None:
    shards = [tmp_path / "shard-0", tmp_path / "shard-1"]
    _make_shard(shards[0], shard_index=0)
    _make_shard(shards[1], shard_index=1)

    output = tmp_path / "merged"
    merge_shards(shards, output, expected_episodes=2)
    checksum_rows = [
        json.loads(line)
        for line in (output / "meta/video_checksums.jsonl").read_text().splitlines()
    ]
    for episode_index, row in enumerate(checksum_rows):
        preview = (
            output
            / "videos/chunk-000/preview"
            / f"episode_{episode_index:06d}.mp4"
        )
        assert row["sha256"]["preview"] == hashlib.sha256(
            preview.read_bytes()
        ).hexdigest()

    checksum_path = shards[0] / "meta/video_checksums.jsonl"
    checksum = json.loads(checksum_path.read_text())
    checksum["sha256"]["preview"] = "0" * 64
    checksum_path.write_text(json.dumps(checksum) + "\n")
    with pytest.raises(ValueError, match="video checksum mismatch"):
        merge_shards(shards, tmp_path / "rejected", expected_episodes=2)
