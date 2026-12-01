from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tasks.common.recorder import LeRobotV21Writer
from tasks.tic_tac_toe.expert.collection import _write_source_snapshot
from tasks.tic_tac_toe.expert.config import CollectionConfig, shard_schedule
from tasks.tic_tac_toe.expert.quality import is_recoverable_candidate_failure
from tasks.tic_tac_toe.split import board_position, load_split_manifest, production_rows


def test_four_shards_cover_production_schedule_exactly_once() -> None:
    rows = production_rows(load_split_manifest())
    shards = [
        shard_schedule(rows, shard_index=index, num_shards=4) for index in range(4)
    ]
    indices = [selection_index for shard in shards for selection_index, _ in shard]
    assert sorted(indices) == list(range(150))
    assert [len(shard) for shard in shards] == [38, 38, 37, 37]


def test_first_15_production_rows_keep_board_position_ratio() -> None:
    rows = production_rows(load_split_manifest())
    schedule = shard_schedule(
        rows,
        shard_index=0,
        num_shards=1,
        limit=15,
    )
    assert [index for index, _ in schedule] == list(range(15))
    assert Counter(board_position(row["layout_seed"]) for _, row in schedule) == {
        "left_rear": 10,
        "right_rear": 5,
    }


def test_collection_config_rejects_invalid_shard() -> None:
    with pytest.raises(ValueError, match="invalid shard"):
        CollectionConfig(
            output_dir=Path("out"),
            split_manifest=Path("split.json"),
            shard_index=4,
            num_shards=4,
        )


def test_collection_config_rejects_nonpositive_limit() -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        CollectionConfig(
            output_dir=Path("out"),
            split_manifest=Path("split.json"),
            limit=0,
        )


def test_collection_requires_every_episode_preview() -> None:
    with pytest.raises(ValueError, match="preview for every episode"):
        CollectionConfig(
            output_dir=Path("out"),
            split_manifest=Path("split.json"),
            preview_every=25,
        )
    config = CollectionConfig(
        output_dir=Path("out"),
        split_manifest=Path("split.json"),
        preview_every=1,
    )
    assert config.preview_every == 1


def test_only_recovered_pre_release_loss_is_nonfatal() -> None:
    assert is_recoverable_candidate_failure(["pre_release_loss"], state_success=True)
    assert not is_recoverable_candidate_failure(
        ["pre_release_loss"], state_success=False
    )
    assert not is_recoverable_candidate_failure(
        ["pre_release_loss", "unexpected_robot_contact"], state_success=True
    )


def test_source_snapshot_hashes_existing_collection_files(tmp_path: Path) -> None:
    snapshot = _write_source_snapshot(LeRobotV21Writer(tmp_path / "snap", fps=30))
    assert snapshot["files_sha256"]
    assert (tmp_path / "snap" / "meta" / "source_snapshot.json").is_file()
