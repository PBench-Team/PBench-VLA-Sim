from __future__ import annotations

from pathlib import Path

import pytest

from tasks.desk01.cli import _build_parser, _config_payload
from tasks.desk01.expert.config import CollectionConfig, attempt_schedule


def test_parallel_attempt_schedule_is_disjoint_and_reproducible() -> None:
    rows = {
        attempt_schedule(
            local,
            shard_index=shard,
            num_shards=4,
            scene_task_count=2,
            base_seed=1000,
        )
        for shard in range(4)
        for local in range(10)
    }
    assert len(rows) == 40
    assert {row[0] for row in rows} == set(range(40))


def test_collection_config_rejects_invalid_quota(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        CollectionConfig(output_dir=tmp_path, episodes=2, max_attempts=1)
    with pytest.raises(ValueError):
        CollectionConfig(output_dir=tmp_path, shard_index=2, num_shards=2)
    with pytest.raises(ValueError, match="sampling mode"):
        CollectionConfig(output_dir=tmp_path, sampling_mode="unknown")


def test_collect_cli_forwards_fixed_boxes_sampling_mode(tmp_path: Path) -> None:
    args = _build_parser().parse_args(
        [
            "collect",
            "--output-dir",
            str(tmp_path / "dataset"),
            "--episodes",
            "2",
            "--max-attempts",
            "4",
            "--sampling-mode",
            "fixed_boxes",
        ]
    )
    payload = _config_payload(args)
    assert payload["sampling_mode"] == "fixed_boxes"
    config = CollectionConfig(
        **{**payload, "output_dir": Path(payload["output_dir"])}
    )
    assert config.sampling_mode == "fixed_boxes"
