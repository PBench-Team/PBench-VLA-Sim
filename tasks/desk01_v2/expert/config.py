"""Pure collection configuration and deterministic shard scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CollectionConfig:
    output_dir: Path
    episodes: int = 3
    max_attempts: int = 100
    seed: int = 0
    sampling_mode: str = "task_layout"
    layout_id: str | None = None
    object_order: str = "left_to_right"
    scene_ids: tuple[str, ...] = ()
    task_indices: tuple[int, ...] = ()
    settle_steps: int = 250
    max_grasp_attempts: int = 2
    target_expert_success_rate: float = 0.80
    minimum_reliability_samples: int = 20
    shard_index: int = 0
    num_shards: int = 1
    no_preview_videos: bool = False
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.episodes <= 0:
            raise ValueError("episodes must be positive")
        if self.max_attempts < self.episodes:
            raise ValueError("max_attempts must be at least episodes")
        if self.max_grasp_attempts <= 0:
            raise ValueError("max_grasp_attempts must be positive")
        if self.sampling_mode not in {"task_layout", "task_layout_restricted"}:
            raise ValueError(f"unsupported sampling mode {self.sampling_mode!r}")
        if self.object_order != "left_to_right":
            raise ValueError(f"unsupported object order {self.object_order!r}")
        if not 0.0 <= self.target_expert_success_rate <= 1.0:
            raise ValueError("target_expert_success_rate must be in [0, 1]")
        if self.minimum_reliability_samples <= 0:
            raise ValueError("minimum_reliability_samples must be positive")
        if self.num_shards <= 0 or not 0 <= self.shard_index < self.num_shards:
            raise ValueError("invalid shard configuration")


def attempt_schedule(
    local_attempt_index: int,
    *,
    shard_index: int,
    num_shards: int,
    scene_task_count: int,
    base_seed: int,
) -> tuple[int, int, int]:
    """Return global slot, scene/task index, and seed for one shard attempt."""
    if local_attempt_index < 0:
        raise ValueError("local_attempt_index must be non-negative")
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid shard configuration")
    if scene_task_count <= 0:
        raise ValueError("scene_task_count must be positive")
    global_slot = shard_index + num_shards * local_attempt_index
    return (
        global_slot,
        global_slot % scene_task_count,
        base_seed + global_slot // scene_task_count,
    )


__all__ = ["CollectionConfig", "attempt_schedule"]
