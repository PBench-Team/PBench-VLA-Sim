"""Typed boundary between evaluation orchestration and task implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class TaskDescriptor:
    id: str
    label: str
    control_defaults: Mapping[str, int | float]
    primary_success_key: str = "success"
    success_metric_labels: Mapping[str, str] = field(
        default_factory=lambda: {"success": "任务成功"}
    )
    benchmark_requires_training_data: bool = False
    control_semantics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlanRequest:
    dataset_root: Path
    training_data: dict[str, Any]
    episodes_per_dataset: int
    selection_seed: int
    test_seed_offset: int
    splits: tuple[str, ...]
    deterministic_sample: Callable[..., list[Any]]


@dataclass(frozen=True)
class PlanDraft:
    mode: str
    task: str
    source: dict[str, Any]
    selection: dict[str, Any]
    datasets: Sequence[dict[str, Any]]
    control_defaults: dict[str, Any]
    episodes: Sequence[dict[str, Any]]


@dataclass(frozen=True)
class EpisodeRequest:
    spec: dict[str, Any]
    worker: Any
    metadata: dict[str, Any]
    output_dir: Path
    control: dict[str, Any]
    video_prefix: Path = Path()
    video_policy: str = "all"


@dataclass(frozen=True)
class EpisodeOutcome:
    result: dict[str, Any]
    error: Exception | None


class TaskPlugin(Protocol):
    descriptor: TaskDescriptor

    def build_plan(self, request: PlanRequest) -> PlanDraft: ...

    def compile_benchmark(
        self,
        suite: dict[str, Any],
        *,
        source_path: Path,
    ) -> PlanDraft: ...

    def validate_control(self, control: dict[str, Any]) -> None: ...

    def run_episode(self, request: EpisodeRequest) -> EpisodeOutcome: ...

    def build_metrics(self, rows: Sequence[dict[str, Any]]) -> dict[str, Any]: ...


__all__ = [
    "EpisodeOutcome",
    "EpisodeRequest",
    "PlanRequest",
    "PlanDraft",
    "TaskDescriptor",
    "TaskPlugin",
]
