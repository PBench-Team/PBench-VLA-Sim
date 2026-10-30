"""Pure collection configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tasks.common.cadence import DEFAULT_CADENCE, CadenceConfig


@dataclass(frozen=True)
class CollectionConfig:
    output_dir: Path
    scene_id: str
    task_index: int
    episodes: int
    max_attempts: int
    seed: int
    sampling_mode: str
    layout_id: str
    settle_steps: int = 250
    max_grasp_attempts: int = 2
    target_expert_success_rate: float = 0.80
    minimum_reliability_samples: int = 20
    no_preview_videos: bool = False

    def __post_init__(self) -> None:
        if self.episodes <= 0:
            raise ValueError("episodes must be positive")
        if self.max_attempts < self.episodes:
            raise ValueError("max_attempts must be at least episodes")
        if self.max_grasp_attempts <= 0:
            raise ValueError("max_grasp_attempts must be positive")
        if self.sampling_mode not in {"task_layout", "task_layout_restricted"}:
            raise ValueError(f"unsupported sampling mode {self.sampling_mode!r}")
        if self.task_index < 0:
            raise ValueError("task_index must be non-negative")
        if not 0.0 <= self.target_expert_success_rate <= 1.0:
            raise ValueError("target_expert_success_rate must be in [0, 1]")
        if self.minimum_reliability_samples <= 0:
            raise ValueError("minimum_reliability_samples must be positive")

    @property
    def cadence(self) -> CadenceConfig:
        return DEFAULT_CADENCE
__all__ = ["CollectionConfig"]
