"""Reusable-result checks and unified evaluation summary statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from so101_sim_robot.protocol.telemetry import timing_summary, utc_now
from so101_sim_robot.simulation.video import VIDEO_LAYOUT
from so101_sim_robot.tasks.metrics import aggregate_metric, wilson_interval
from so101_sim_robot.tasks.registry import load_task

SUMMARY_SCHEMA = "so101-sim-summary-v2"


def _video_is_reusable(result: dict, output_dir: Path) -> bool:
    if result.get("video_layout") != VIDEO_LAYOUT:
        return False
    video_path = result.get("video_path")
    if not isinstance(video_path, str) or not video_path:
        return False
    path = output_dir / video_path
    return path.is_file() and path.stat().st_size > 0


def completed_result_is_reusable(result: dict, output_dir: Path) -> bool:
    return (
        result.get("status") == "completed"
        and isinstance(result.get("success"), bool)
        and _video_is_reusable(result, output_dir)
    )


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
    return not require_video or _video_is_reusable(result, output_dir)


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
    return {
        "request_count": len(actual),
        "request_weighted_actual_size": {
            "mean": float(np.mean(actual)),
            "min": min(actual),
            "max": max(actual),
            "distribution": {
                str(size): actual.count(size) for size in sorted(set(actual))
            },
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


def _complete_rows(plan: dict, results: dict[str, dict]) -> list[dict]:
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
    return [results[item["episode_id"]] for item in episodes]


def build_summary(
    plan: dict[str, Any],
    results: dict[str, dict],
    run_config: dict[str, Any],
    control_config: dict[str, Any],
) -> dict[str, Any]:
    rows = _complete_rows(plan, results)
    task = load_task(plan["task"])
    primary_key = task.descriptor.primary_success_key
    immutable = run_config["immutable"]
    dataset_names = [item["name"] for item in plan["datasets"]]
    splits = tuple(dict.fromkeys(row["split"] for row in rows if "split" in row))
    summary = {
        "schema": SUMMARY_SCHEMA,
        "mode": plan["mode"],
        "task": plan["task"],
        "source_id": plan["source"]["id"],
        "provider_id": immutable["provider_id"],
        "checkpoint": immutable["checkpoint"],
        "episode_plan_sha256": immutable["episode_plan_sha256"],
        "control_id": control_config["control_id"],
        "control_profile": dict(control_config["control_profile"]),
        "generated_at": utc_now(),
        "overall": aggregate_metric(rows, primary_key),
        "by_dataset": {
            name: aggregate_metric(
                [row for row in rows if row.get("dataset") == name],
                primary_key,
            )
            for name in dataset_names
        },
        "by_split": {
            split: aggregate_metric(
                [row for row in rows if row.get("split") == split],
                primary_key,
            )
            for split in splits
        },
        "by_dataset_split": {
            name: {
                split: aggregate_metric(
                    [
                        row
                        for row in rows
                        if row.get("dataset") == name and row.get("split") == split
                    ],
                    primary_key,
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
        "task_metrics": task.build_metrics(rows),
        "provenance": run_config.get("provenance", {}),
    }
    batching = _batching_summary(rows)
    if batching is not None:
        summary["batching"] = batching
    return summary


__all__ = [
    "SUMMARY_SCHEMA",
    "build_summary",
    "completed_result_is_reusable",
    "completed_sweep_result_is_reusable",
    "timing_summary",
    "wilson_interval",
]
