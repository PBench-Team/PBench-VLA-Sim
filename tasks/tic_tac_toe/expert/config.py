"""Collection configuration for tic-tac-toe expert datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tasks.common.cadence import CadenceConfig

COLLECTION_SCHEMA = "tic_tac_toe_lerobot_v2.1_tricam_collection_v1"


def shard_schedule(
    rows: list[dict],
    *,
    shard_index: int,
    num_shards: int,
    limit: int | None = None,
):
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid shard configuration")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    schedule = list(enumerate(rows))[shard_index::num_shards]
    return schedule if limit is None else schedule[:limit]


@dataclass(frozen=True)
class CollectionConfig:
    output_dir: Path
    split_manifest: Path
    max_grasp_attempts: int = 6
    preview_every: int = 1
    shard_index: int = 0
    num_shards: int = 1
    limit: int | None = None
    overwrite: bool = False
    expert_hz: int = 50
    dataset_fps: int = 50

    def __post_init__(self) -> None:
        if not 1 <= self.max_grasp_attempts <= 6:
            raise ValueError(
                "tic-tac-toe supports one to six static expert candidates"
            )
        if self.preview_every != 1:
            raise ValueError("tic-tac-toe requires a preview for every episode")
        if self.num_shards <= 0 or not 0 <= self.shard_index < self.num_shards:
            raise ValueError("invalid shard configuration")
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit must be positive")
        CadenceConfig(expert_hz=self.expert_hz, dataset_fps=self.dataset_fps)

    @property
    def cadence(self) -> CadenceConfig:
        return CadenceConfig(
            expert_hz=self.expert_hz,
            dataset_fps=self.dataset_fps,
        )


__all__ = [
    "COLLECTION_SCHEMA",
    "CollectionConfig",
    "shard_schedule",
]
