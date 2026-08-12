"""Collection configuration for tic-tac-toe expert datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CollectionSelection = Literal["pilot", "production"]


def shard_schedule(rows: list[dict], *, shard_index: int, num_shards: int):
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid shard configuration")
    return list(enumerate(rows))[shard_index::num_shards]


@dataclass(frozen=True)
class CollectionConfig:
    output_dir: Path
    split_manifest: Path
    selection: CollectionSelection
    max_grasp_attempts: int = 2
    preview_every: int = 1
    shard_index: int = 0
    num_shards: int = 1
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.selection not in {"pilot", "production"}:
            raise ValueError(f"unsupported collection selection {self.selection!r}")
        if not 1 <= self.max_grasp_attempts <= 2:
            raise ValueError(
                "tic-tac-toe supports one or two declared grasp candidates"
            )
        if self.preview_every != 1:
            raise ValueError("tic-tac-toe requires a preview for every episode")
        if self.num_shards <= 0 or not 0 <= self.shard_index < self.num_shards:
            raise ValueError("invalid shard configuration")


__all__ = [
    "CollectionConfig",
    "CollectionSelection",
    "shard_schedule",
]
