"""Runner-side contracts for Provider discovery and process launch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ProviderDescriptor:
    id: str
    label: str
    gpu_counts: tuple[int, ...]
    inference_batch_sizes: tuple[int, ...] = (1,)


@dataclass(frozen=True)
class WorkerLaunch:
    argv: tuple[str, ...]
    cwd: str
    env: dict[str, str]
    startup_timeout: float


class ProviderPlugin(Protocol):
    descriptor: ProviderDescriptor

    def validate_config(self, raw: dict) -> dict: ...

    def validate_checkpoint(self, config: dict, checkpoint: Path) -> Path: ...

    def build_worker_launch(
        self,
        config: dict,
        checkpoint: Path,
        gpus: tuple[int, ...],
    ) -> WorkerLaunch: ...
