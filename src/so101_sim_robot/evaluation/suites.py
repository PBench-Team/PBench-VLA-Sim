"""Versioned benchmark sources compiled through task plugins."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from so101_sim_robot.evaluation.plans import finalize_plan
from so101_sim_robot.tasks.registry import load_task, task_ids

BENCHMARK_SCHEMA = "so101-sim-benchmark-v1"
SUITE_ID = re.compile(r"^[a-z][a-z0-9_]*$")
BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def validate_suite_source(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("benchmark must be an object")
    required = {
        "schema",
        "suite_id",
        "task",
        "sampling_mode",
        "generation",
        "control_profile",
        "episodes",
    }
    if set(value) != required:
        raise ValueError(f"benchmark must contain {sorted(required)}")
    if value.get("schema") != BENCHMARK_SCHEMA:
        raise ValueError(f"benchmark schema must be {BENCHMARK_SCHEMA}")
    suite_id = value.get("suite_id")
    if not isinstance(suite_id, str) or not SUITE_ID.fullmatch(suite_id):
        raise ValueError("benchmark suite_id is invalid")
    task = value.get("task")
    if task not in task_ids():
        raise ValueError(f"unsupported benchmark task: {task!r}")
    if not isinstance(value.get("sampling_mode"), str) or not value["sampling_mode"]:
        raise ValueError("benchmark sampling_mode must be non-empty")
    if not isinstance(value.get("generation"), dict):
        raise ValueError("benchmark generation metadata must be an object")
    control = value.get("control_profile")
    defaults = dict(load_task(task).descriptor.control_defaults)
    if not isinstance(control, dict) or set(control) != set(defaults):
        raise ValueError(f"control_profile must contain {sorted(defaults)}")
    if control != defaults:
        raise ValueError(f"official control_profile must be {defaults}")
    episodes = value.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("benchmark episodes must be non-empty")
    seen_ids: set[str] = set()
    normalized = []
    for item in episodes:
        if not isinstance(item, dict):
            raise ValueError(f"invalid benchmark episode: {item!r}")
        episode_id = item.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be non-empty")
        if episode_id in seen_ids:
            raise ValueError(f"duplicate benchmark episode_id: {episode_id}")
        seen_ids.add(episode_id)
        normalized.append(dict(item))
    return {**value, "episodes": normalized}


def load_suite_source(suite_id: str) -> tuple[dict[str, Any], Path]:
    if not SUITE_ID.fullmatch(suite_id):
        raise ValueError(f"invalid suite id: {suite_id!r}")
    path = BENCHMARK_DIR / f"{suite_id}.json"
    if not path.is_file():
        available = sorted(item.stem for item in BENCHMARK_DIR.glob("*.json"))
        raise ValueError(f"unknown suite {suite_id!r}; available: {available}")
    value = validate_suite_source(json.loads(path.read_text(encoding="utf-8")))
    if value["suite_id"] != suite_id:
        raise ValueError(f"suite file id mismatch: {value['suite_id']!r}")
    return value, path


def compile_suite(suite_id: str) -> tuple[dict[str, Any], Path]:
    source, path = load_suite_source(suite_id)
    draft = load_task(source["task"]).compile_benchmark(source, source_path=path)
    plan = finalize_plan(draft)
    return plan, path


__all__ = [
    "BENCHMARK_DIR",
    "BENCHMARK_SCHEMA",
    "compile_suite",
    "load_suite_source",
    "validate_suite_source",
]
