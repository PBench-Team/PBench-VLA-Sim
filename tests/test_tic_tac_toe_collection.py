from __future__ import annotations

from pathlib import Path

import pytest

from tasks.tic_tac_toe.expert.config import CollectionConfig, shard_schedule
from tasks.tic_tac_toe.split import build_v1_split_manifest


def test_four_shards_cover_production_schedule_exactly_once() -> None:
    rows = build_v1_split_manifest()["collection"]["production_300"]
    shards = [
        shard_schedule(rows, shard_index=index, num_shards=4) for index in range(4)
    ]
    indices = [selection_index for shard in shards for selection_index, _ in shard]
    assert sorted(indices) == list(range(300))
    assert [len(shard) for shard in shards] == [75, 75, 75, 75]


def test_collection_config_rejects_invalid_shard() -> None:
    with pytest.raises(ValueError, match="invalid shard"):
        CollectionConfig(
            output_dir=Path("out"),
            split_manifest=Path("split.json"),
            selection="production",
            shard_index=4,
            num_shards=4,
        )
