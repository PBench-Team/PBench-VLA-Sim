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
    video_paths = result.get("video_paths")
    if isinstance(video_paths, dict) and video_paths:
        if set(video_paths) != {"wrist", "left_rear", "right_rear"}:
            return False
        return all(
            isinstance(value, str)
            and bool(value)
            and (output_dir / value).is_file()
            and (output_dir / value).stat().st_size > 0
            for value in video_paths.values()
        )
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
    video_paths = result.get("video_paths")
    if isinstance(video_paths, dict) and video_paths:
        if set(video_paths) != {"wrist", "left_rear", "right_rear"}:
            return False
        return all(
            isinstance(value, str)
            and bool(value)
            and (output_dir / value).is_file()
            and (output_dir / value).stat().st_size > 0
            for value in video_paths.values()
        )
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


def _aggregate_metric(rows: Sequence[dict], key: str) -> dict:
    trials = len(rows)
    successes = sum(bool(row[key]) for row in rows)
    if not trials:
        return {"successes": 0, "trials": 0, "success_rate": None, "wilson_95": None}
    return {
        "successes": successes,
        "trials": trials,
        "success_rate": successes / trials,
        "wilson_95": wilson_interval(successes, trials),
    }


def _dual_success(rows: Sequence[dict]) -> dict:
    return {
        "placement_success": _aggregate_metric(rows, "placement_success"),
        "task_success": _aggregate_metric(rows, "task_success"),
    }


def _tic_tac_toe_breakdown(rows: Sequence[dict], key: str) -> dict:
    values = sorted({row[key] for row in rows}, key=lambda value: str(value))
    return {str(value): _dual_success([row for row in rows if row[key] == value]) for value in values}


def _tic_tac_toe_metrics(rows: Sequence[dict]) -> dict:
    matrix = [[0 for _ in range(9)] for _ in range(9)]
    invalid_actual: dict[str, int] = {}
    for row in rows:
        optimal = int(row["optimal_cell"])
        placed = row.get("placed_cell")
        if isinstance(placed, int) and not isinstance(placed, bool) and 0 <= placed < 9:
            matrix[optimal][placed] += 1
        else:
            reason = str(row.get("failure_reason") or "unknown")
            invalid_actual[reason] = invalid_actual.get(reason, 0) + 1
    return {
        **_dual_success(rows),
        "by_split": _tic_tac_toe_breakdown(rows, "split"),
        "by_side": _tic_tac_toe_breakdown(rows, "side_to_move"),
        "by_bucket": _tic_tac_toe_breakdown(rows, "bucket_id"),
        "by_tactic": _tic_tac_toe_breakdown(rows, "tactic"),
        "by_occupied_count": _tic_tac_toe_breakdown(rows, "occupied_count"),
        "target_actual_confusion": {
            "row_axis": "optimal_cell",
            "column_axis": "placed_cell",
            "cell_order": list(range(9)),
            "matrix": matrix,
            "invalid_actual_by_failure": dict(sorted(invalid_actual.items())),
        },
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
    common = {
        "schema": "so101-sim-summary-v1",
        "suite_id": plan["suite_id"],
        "task": plan.get("task", "desk01"),
        "provider_id": run_config["immutable"]["provider_id"],
        "checkpoint": run_config["immutable"]["checkpoint"],
        "generated_at": utc_now(),
        "overall": _aggregate(rows),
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
    if plan.get("task") == "tic_tac_toe":
        metrics = _tic_tac_toe_metrics(rows)
        common.update(metrics)
        common["overall"] = metrics["task_success"]
    else:
        common["by_scene"] = {
            scene_id: _aggregate([row for row in rows if row["scene_id"] == scene_id])
            for scene_id in ("D1", "D2")
        }
    return common


def _timing_values(rows: Sequence[dict], key: str) -> list[float]:
    return [float(value) for row in rows for value in row.get(key, [])]


def _batching_summary(rows: Sequence[dict]) -> dict | None:
    actual = [
        int(value)
        for row in rows
        for value in row.get("inference_batch_size_actual_samples", [])
    ]
    fixed = [
        int(value)
        for row in rows
        for value in row.get("inference_batch_size_fixed_samples", [])
    ]
    if not actual:
        return None
    if len(actual) != len(fixed) or any(
        actual_size <= 0 or actual_size > fixed_size
        for actual_size, fixed_size in zip(actual, fixed, strict=True)
    ):
        raise ValueError("invalid inference batch occupancy samples")
    distribution = {
        str(size): actual.count(size) for size in sorted(set(actual))
    }
    return {
        "request_count": len(actual),
        "request_weighted_actual_size": {
            "mean": float(np.mean(actual)),
            "min": min(actual),
            "max": max(actual),
            "distribution": distribution,
        },
        "request_weighted_occupancy_ratio_mean": float(
            np.mean(
                [
                    actual_size / fixed_size
                    for actual_size, fixed_size in zip(actual, fixed, strict=True)
                ]
            )
        ),
        "fixed_sizes": sorted(set(fixed)),
    }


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
    splits = tuple(dict.fromkeys(item["split"] for item in episodes))
    summary = {
        "schema": "so101-sim-sweep-control-summary-v1",
        "task": plan.get("task", "desk01"),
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
            "broker_batch_wait": timing_summary(
                _timing_values(rows, "broker_batch_wait_samples_ms")
            ),
            "broker_batch_arrival_span": timing_summary(
                _timing_values(rows, "broker_batch_arrival_span_samples_ms")
            ),
        },
        "clipped_action_steps": sum(int(row["clipped_action_steps"]) for row in rows),
    }
    batching = _batching_summary(rows)
    if batching is not None:
        summary["batching"] = batching
    if plan.get("task") == "tic_tac_toe":
        tic_metrics = _tic_tac_toe_metrics(rows)
        summary.update(tic_metrics)
        summary["overall"] = tic_metrics["task_success"]
    return summary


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
