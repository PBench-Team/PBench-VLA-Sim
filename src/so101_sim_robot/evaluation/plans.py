"""Canonical episode-plan construction, validation, and hashing."""

from __future__ import annotations

from typing import Any, Sequence

from so101_sim_robot.tasks.api import PlanDraft
from so101_sim_robot.tasks.plan_support import (
    canonical_sha256,
    dataset_key,
    file_sha256,
)
from so101_sim_robot.tasks.registry import task_ids

EPISODE_PLAN_SCHEMA = "so101-sim-episode-plan-v2"
PLAN_MODES = {"automatic", "benchmark"}
SPLITS = {"train_seen", "heldout"}


def build_episode_plan(
    *,
    mode: str,
    task: str,
    source: dict[str, Any],
    selection: dict[str, Any],
    datasets: Sequence[dict[str, Any]],
    control_defaults: dict[str, Any],
    episodes: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return validate_episode_plan(
        {
            "schema": EPISODE_PLAN_SCHEMA,
            "mode": mode,
            "task": task,
            "source": dict(source),
            "selection": dict(selection),
            "datasets": [dict(item) for item in datasets],
            "control_defaults": dict(control_defaults),
            "episodes": [dict(item) for item in episodes],
        }
    )


def finalize_plan(draft: PlanDraft) -> dict[str, Any]:
    return build_episode_plan(
        mode=draft.mode,
        task=draft.task,
        source=draft.source,
        selection=draft.selection,
        datasets=draft.datasets,
        control_defaults=draft.control_defaults,
        episodes=draft.episodes,
    )


def validate_episode_plan(value: Any) -> dict[str, Any]:
    required = {
        "schema",
        "mode",
        "task",
        "source",
        "selection",
        "datasets",
        "control_defaults",
        "episodes",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"episode plan must contain {sorted(required)}")
    if value.get("schema") != EPISODE_PLAN_SCHEMA:
        raise ValueError(
            f"episode plan schema must be {EPISODE_PLAN_SCHEMA}; legacy plans cannot "
            "be resumed with this version"
        )
    if value.get("mode") not in PLAN_MODES:
        raise ValueError(f"unsupported episode plan mode: {value.get('mode')!r}")
    task = value.get("task")
    if task not in task_ids():
        raise ValueError(f"unsupported episode plan task: {task!r}")

    source = value.get("source")
    if not isinstance(source, dict) or set(source) != {"kind", "id", "sha256"}:
        raise ValueError("episode plan source must contain kind, id, and sha256")
    if any(not isinstance(source[key], str) or not source[key] for key in source):
        raise ValueError("episode plan source values must be non-empty strings")

    selection = value.get("selection")
    if not isinstance(selection, dict) or set(selection) != {"strategy", "parameters"}:
        raise ValueError("episode plan selection must contain strategy and parameters")
    if not isinstance(selection["strategy"], str) or not selection["strategy"]:
        raise ValueError("episode plan selection strategy must be non-empty")
    if not isinstance(selection["parameters"], dict):
        raise ValueError("episode plan selection parameters must be an object")
    if not isinstance(value.get("datasets"), list):
        raise ValueError("episode plan datasets must be a list")
    if not isinstance(value.get("control_defaults"), dict):
        raise ValueError("episode plan control_defaults must be an object")

    episodes = value.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("episode plan episodes must be non-empty")
    seen_ids: set[str] = set()
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError(f"invalid episode plan row: {episode!r}")
        episode_id = episode.get("episode_id")
        sampling_mode = episode.get("sampling_mode")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be non-empty")
        if episode_id in seen_ids:
            raise ValueError(f"duplicate episode_id: {episode_id}")
        seen_ids.add(episode_id)
        if not isinstance(sampling_mode, str) or not sampling_mode:
            raise ValueError(f"episode {episode_id} sampling_mode must be non-empty")
        if value["mode"] == "automatic":
            if episode.get("split") not in SPLITS:
                raise ValueError(f"episode {episode_id} has invalid split")
            for key in ("dataset", "dataset_key"):
                if not isinstance(episode.get(key), str) or not episode[key]:
                    raise ValueError(f"episode {episode_id} {key} must be non-empty")
    return {
        **value,
        "source": dict(source),
        "selection": {
            "strategy": selection["strategy"],
            "parameters": dict(selection["parameters"]),
        },
        "datasets": [dict(item) for item in value["datasets"]],
        "control_defaults": dict(value["control_defaults"]),
        "episodes": [dict(item) for item in episodes],
    }


def manifest_hashes(plan: dict[str, Any]) -> dict[str, str]:
    return {
        item["name"]: item["manifest_sha256"]
        for item in plan["datasets"]
        if "manifest_sha256" in item
    }


__all__ = [
    "EPISODE_PLAN_SCHEMA",
    "build_episode_plan",
    "canonical_sha256",
    "dataset_key",
    "file_sha256",
    "finalize_plan",
    "manifest_hashes",
    "validate_episode_plan",
]
