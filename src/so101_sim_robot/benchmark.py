"""Versioned, checkpoint-independent benchmark plan loading."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

BENCHMARK_SCHEMA = "so101-sim-benchmark-v1"
SUITE_ID = re.compile(r"^[a-z][a-z0-9_]*$")
BENCHMARK_DIR = Path(__file__).resolve().parent / "benchmarks"
CONTROL_DEFAULTS = {
    "execute_horizon": 8,
    "action_ema_alpha": 1.0,
    "max_policy_steps": 1000,
    "final_settle_steps": 100,
    "inference_seed": 42,
}


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_benchmark(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("benchmark must be an object")
    allowed = {
        "schema",
        "suite_id",
        "task",
        "sampling_mode",
        "generation",
        "control_profile",
        "episodes",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"benchmark contains unknown keys: {', '.join(unknown)}")
    if value.get("schema") != BENCHMARK_SCHEMA:
        raise ValueError(f"benchmark schema must be {BENCHMARK_SCHEMA}")
    suite_id = value.get("suite_id")
    if not isinstance(suite_id, str) or not SUITE_ID.fullmatch(suite_id):
        raise ValueError("benchmark suite_id is invalid")
    if value.get("task") != "desk01":
        raise ValueError("benchmark task must be desk01")
    sampling_mode = value.get("sampling_mode")
    if sampling_mode not in {"initial_clearance_guided", "fixed_boxes"}:
        raise ValueError(f"unsupported benchmark sampling_mode: {sampling_mode!r}")
    control = value.get("control_profile")
    if not isinstance(control, dict) or set(control) != set(CONTROL_DEFAULTS):
        raise ValueError(f"control_profile must contain {sorted(CONTROL_DEFAULTS)}")
    if any(control[name] != expected for name, expected in CONTROL_DEFAULTS.items()):
        raise ValueError(f"official control_profile must be {CONTROL_DEFAULTS}")
    generation = value.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("benchmark generation metadata must be an object")
    episodes = value.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("benchmark episodes must be non-empty")
    normalized = []
    seen_ids: set[str] = set()
    seen_layouts: set[tuple[str, int]] = set()
    for item in episodes:
        if not isinstance(item, dict) or set(item) != {
            "episode_id",
            "scene_id",
            "task_index",
            "layout_seed",
        }:
            raise ValueError(f"invalid benchmark episode: {item}")
        episode_id = item["episode_id"]
        scene_id = item["scene_id"]
        task_index = item["task_index"]
        layout_seed = item["layout_seed"]
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be non-empty")
        if scene_id not in {"D1", "D2"}:
            raise ValueError(f"invalid scene_id: {scene_id}")
        if not isinstance(task_index, int) or task_index < 0:
            raise ValueError(f"invalid task_index: {task_index}")
        if not isinstance(layout_seed, int) or layout_seed < 0:
            raise ValueError(f"invalid layout_seed: {layout_seed}")
        if episode_id in seen_ids or (scene_id, layout_seed) in seen_layouts:
            raise ValueError(f"duplicate benchmark episode: {item}")
        seen_ids.add(episode_id)
        seen_layouts.add((scene_id, layout_seed))
        normalized.append(dict(item))
    result = dict(value)
    result["episodes"] = normalized
    return result


def load_benchmark(suite_id: str) -> tuple[dict, Path]:
    if not SUITE_ID.fullmatch(suite_id):
        raise ValueError(f"invalid suite id: {suite_id!r}")
    path = BENCHMARK_DIR / f"{suite_id}.json"
    if not path.is_file():
        available = sorted(item.stem for item in BENCHMARK_DIR.glob("*.json"))
        raise ValueError(f"unknown suite {suite_id!r}; available: {available}")
    value = validate_benchmark(json.loads(path.read_text(encoding="utf-8")))
    if value["suite_id"] != suite_id:
        raise ValueError(f"suite file id mismatch: {value['suite_id']!r}")
    return value, path
