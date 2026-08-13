"""Shared evaluation repository, Provider, provenance, and resume setup."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from so101_sim_robot import __version__
from so101_sim_robot.evaluation.storage import git_metadata, load_json, utc_now
from so101_sim_robot.providers.api import ProviderPlugin
from so101_sim_robot.providers.registry import load_provider

RUN_SCHEMA = "so101-sim-evaluation-run-v1"
GENERIC_CHECKPOINT_DIRECTORIES = {"checkpoint", "checkpoints", "ckpt", "ckpts"}


@dataclass(frozen=True)
class RepositoryPaths:
    source_root: Path
    repo_root: Path


@dataclass(frozen=True)
class PreparedProvider:
    plugin: ProviderPlugin
    config: dict[str, Any]
    checkpoint: Path
    gpus: tuple[int, ...]


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return normalized or "checkpoint"


def checkpoint_output_parts(checkpoint: Path) -> tuple[str, str, str]:
    """Return stable model-config, model-run, and checkpoint output identifiers."""
    path = checkpoint.expanduser().resolve()
    if (
        len(path.parents) >= 5
        and path.name == "pretrained_model"
        and path.parent.name.isdigit()
        and path.parent.parent.name == "checkpoints"
        and path.parent.parent.parent.name == "output"
    ):
        return (
            _slug(path.parents[4].name),
            _slug(path.parents[3].name),
            _slug(path.parent.name),
        )
    checkpoint_name = path.name if path.is_dir() else path.stem
    model_run_directory = path.parent
    while model_run_directory.name.lower() in GENERIC_CHECKPOINT_DIRECTORIES:
        model_run_directory = model_run_directory.parent
    model_config_directory = model_run_directory.parent
    while model_config_directory.name.lower() in GENERIC_CHECKPOINT_DIRECTORIES:
        model_config_directory = model_config_directory.parent
    return (
        _slug(model_config_directory.name),
        _slug(model_run_directory.name),
        _slug(checkpoint_name),
    )


def repository_paths() -> RepositoryPaths:
    source_root = Path(__file__).resolve().parents[2]
    repo_root = source_root.parent
    if not (repo_root / "tasks").is_dir():
        raise FileNotFoundError(
            f"project tasks directory does not exist: {repo_root / 'tasks'}"
        )
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return RepositoryPaths(source_root=source_root, repo_root=repo_root)


def prepare_provider(args: Any, deployment: dict[str, Any]) -> PreparedProvider:
    plugin = load_provider(args.provider)
    raw = deployment["providers"].get(args.provider)
    if raw is None:
        raise ValueError(f"deployment does not configure Provider {args.provider}")
    config = plugin.validate_config(raw)
    checkpoint = plugin.validate_checkpoint(config, args.checkpoint)
    gpus = tuple(args.model_gpu or ())
    if len(gpus) not in plugin.descriptor.gpu_counts:
        raise ValueError(
            f"Provider {args.provider} requires GPU count {plugin.descriptor.gpu_counts}, "
            f"got {len(gpus)}"
        )
    return PreparedProvider(plugin, config, checkpoint, gpus)


def build_provenance(repo_root: Path, provider_root: Path) -> dict[str, Any]:
    stack_path = repo_root / "stack.lock.yaml"
    stack_lock = yaml.safe_load(stack_path.read_text(encoding="utf-8"))
    if not isinstance(stack_lock, dict):
        raise ValueError(f"stack lock must be an object: {stack_path}")
    project = git_metadata(repo_root)
    project["package_version"] = __version__
    return {
        "project": project,
        "stack_lock": stack_lock,
        "provider_project": git_metadata(provider_root),
    }


def new_run_config(
    *,
    mode: str,
    immutable: dict[str, Any],
    provider_metadata: dict[str, Any],
    warmup: Any,
    provenance: dict[str, Any],
    scheduling: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": RUN_SCHEMA,
        "mode": mode,
        "created_at": utc_now(),
        "immutable": immutable,
        "provider_metadata": provider_metadata,
        "warmup": warmup,
        "provenance": provenance,
        "scheduling_history": [scheduling],
    }


def load_resume_config(
    path: Path,
    *,
    immutable: dict[str, Any],
    provider_metadata: dict[str, Any],
    scheduling: dict[str, Any],
) -> dict[str, Any]:
    previous = load_json(path)
    if previous.get("schema") != RUN_SCHEMA:
        raise ValueError(
            f"resume run schema must be {RUN_SCHEMA}; legacy runs require the old "
            "checkout or a new output directory"
        )
    if previous.get("immutable") != immutable:
        raise ValueError("resume immutable configuration does not match")
    if previous.get("provider_metadata") != provider_metadata:
        raise ValueError("resume Provider handshake does not match")
    previous.setdefault("scheduling_history", []).append(scheduling)
    return previous


__all__ = [
    "RUN_SCHEMA",
    "PreparedProvider",
    "RepositoryPaths",
    "build_provenance",
    "checkpoint_output_parts",
    "load_resume_config",
    "new_run_config",
    "prepare_provider",
    "repository_paths",
]
