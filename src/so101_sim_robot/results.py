"""Durable run metadata, append-only results, and summary statistics."""

from __future__ import annotations

import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def latest_results(path: Path) -> dict[str, dict]:
    return {row["episode_id"]: row for row in load_jsonl(path)}


def completed_result_is_reusable(result: dict, output_dir: Path) -> bool:
    if result.get("status") != "completed" or not isinstance(result.get("success"), bool):
        return False
    video_path = result.get("video_path")
    if not isinstance(video_path, str) or not video_path:
        return False
    path = output_dir / video_path
    return path.is_file() and path.stat().st_size > 0


def completed_sweep_result_is_reusable(
    result: dict,
    output_dir: Path,
    video_policy: str,
) -> bool:
    if result.get("status") != "completed" or not isinstance(result.get("success"), bool):
        return False
    require_video = video_policy == "all" or (
        video_policy == "failures" and result["success"] is False
    )
    if not require_video:
        return True
    video_path = result.get("video_path")
    if not isinstance(video_path, str) or not video_path:
        return False
    path = output_dir / video_path
    return path.is_file() and path.stat().st_size > 0


def timing_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "count": int(array.size),
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "max_ms": float(array.max()),
    }


def wilson_interval(successes: int, trials: int) -> list[float]:
    if trials <= 0:
        raise ValueError("Wilson interval requires at least one trial")
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    spread = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return [max(0.0, center - spread), min(1.0, center + spread)]


def _aggregate(rows: Sequence[dict]) -> dict:
    trials = len(rows)
    successes = sum(bool(row["success"]) for row in rows)
    if not trials:
        return {"successes": 0, "trials": 0, "success_rate": None, "wilson_95": None}
    return {
        "successes": successes,
        "trials": trials,
        "success_rate": successes / trials,
        "wilson_95": wilson_interval(successes, trials),
    }


def build_summary(plan: dict, results: dict[str, dict], run_config: dict) -> dict:
    episodes = plan["episodes"]
    missing = [item["episode_id"] for item in episodes if item["episode_id"] not in results]
    errors = [
        item["episode_id"]
        for item in episodes
        if item["episode_id"] in results
        and (
            results[item["episode_id"]].get("status") != "completed"
            or not isinstance(results[item["episode_id"]].get("success"), bool)
        )
    ]
    if missing or errors:
        raise RuntimeError(f"evaluation is incomplete: missing={missing}, errors={errors}")
    rows = [results[item["episode_id"]] for item in episodes]
    return {
        "schema": "so101-sim-summary-v1",
        "suite_id": plan["suite_id"],
        "provider_id": run_config["immutable"]["provider_id"],
        "checkpoint": run_config["immutable"]["checkpoint"],
        "generated_at": utc_now(),
        "overall": _aggregate(rows),
        "by_scene": {
            scene_id: _aggregate([row for row in rows if row["scene_id"] == scene_id])
            for scene_id in ("D1", "D2")
        },
        "timing": {
            "round_trip": timing_summary(
                [
                    float(value)
                    for row in rows
                    for value in row.get("round_trip_samples_ms", [])
                ]
            ),
            "model_inference": timing_summary(
                [
                    float(value)
                    for row in rows
                    for value in row.get("model_inference_samples_ms", [])
                ]
            ),
        },
        "clipped_action_steps": sum(int(row["clipped_action_steps"]) for row in rows),
        "control_profile": run_config["immutable"]["control_profile"],
        "provenance": run_config["provenance"],
    }


def _timing_values(rows: Sequence[dict], key: str) -> list[float]:
    return [float(value) for row in rows for value in row.get(key, [])]


def build_sweep_control_summary(
    plan: dict,
    results: dict[str, dict],
    control_config: dict,
) -> dict:
    episodes = plan["episodes"]
    missing = [item["episode_id"] for item in episodes if item["episode_id"] not in results]
    errors = [
        item["episode_id"]
        for item in episodes
        if item["episode_id"] in results
        and (
            results[item["episode_id"]].get("status") != "completed"
            or not isinstance(results[item["episode_id"]].get("success"), bool)
        )
    ]
    if missing or errors:
        raise RuntimeError(f"evaluation is incomplete: missing={missing}, errors={errors}")
    rows = [results[item["episode_id"]] for item in episodes]
    dataset_names = [item["name"] for item in plan["datasets"]]
    splits = ("train_seen", "heldout")
    return {
        "schema": "so101-sim-sweep-control-summary-v1",
        "control_id": control_config["control_id"],
        "control_profile": control_config["control_profile"],
        "generated_at": utc_now(),
        "overall": _aggregate(rows),
        "by_dataset": {
            name: _aggregate([row for row in rows if row["dataset"] == name])
            for name in dataset_names
        },
        "by_split": {
            split: _aggregate([row for row in rows if row["split"] == split])
            for split in splits
        },
        "by_dataset_split": {
            name: {
                split: _aggregate(
                    [
                        row
                        for row in rows
                        if row["dataset"] == name and row["split"] == split
                    ]
                )
                for split in splits
            }
            for name in dataset_names
        },
        "timing": {
            "round_trip": timing_summary(_timing_values(rows, "round_trip_samples_ms")),
            "model_inference": timing_summary(
                _timing_values(rows, "model_inference_samples_ms")
            ),
            "broker_queue": timing_summary(
                _timing_values(rows, "broker_queue_samples_ms")
            ),
            "broker_worker_round_trip": timing_summary(
                _timing_values(rows, "broker_worker_round_trip_samples_ms")
            ),
        },
        "clipped_action_steps": sum(int(row["clipped_action_steps"]) for row in rows),
    }


def git_metadata(path: Path) -> dict:
    root = path.resolve()
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        return {"path": str(root), "commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"path": str(root), "commit": None, "dirty": True}
