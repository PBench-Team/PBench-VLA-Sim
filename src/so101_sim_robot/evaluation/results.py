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


def _value_summary(values: Sequence[float], unit: str) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None, "unit": unit}
    array = np.asarray(values, dtype=float)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "unit": unit,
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


def _success_metric_summary(
    rows: Sequence[dict],
    key: str,
    label: str,
    dataset_names: Sequence[str],
    splits: Sequence[str],
) -> dict[str, Any]:
    return {
        "label": label,
        "overall": aggregate_metric(rows, key),
        "by_dataset": {
            name: aggregate_metric(
                [row for row in rows if row.get("dataset") == name], key
            )
            for name in dataset_names
        },
        "by_split": {
            split: aggregate_metric(
                [row for row in rows if row.get("split") == split], key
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
                    key,
                )
                for split in splits
            }
            for name in dataset_names
        },
    }


def build_summary(
    plan: dict[str, Any],
    results: dict[str, dict],
    run_config: dict[str, Any],
    control_config: dict[str, Any],
) -> dict[str, Any]:
    rows = _complete_rows(plan, results)
    task = load_task(plan["task"])
    primary_key = task.descriptor.primary_success_key
    success_metric_labels = task.descriptor.success_metric_labels
    if primary_key not in success_metric_labels:
        raise ValueError(
            f"task {plan['task']!r} primary success key {primary_key!r} must be "
            "declared in success_metric_labels"
        )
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
        "success_metrics": {
            key: _success_metric_summary(rows, key, label, dataset_names, splits)
            for key, label in success_metric_labels.items()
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
    if any("ik_nonconverged_steps" in row for row in rows):
        summary["ik_diagnostics"] = {
            "solve": timing_summary(_timing_values(rows, "ik_solve_samples_ms")),
            "position_residual": _value_summary(
                _timing_values(rows, "ik_position_residual_samples_m"),
                "meter",
            ),
            "rotation_residual": _value_summary(
                _timing_values(rows, "ik_rotation_residual_samples_rad"),
                "radian",
            ),
            "nonconverged_steps": sum(
                int(row.get("ik_nonconverged_steps", 0)) for row in rows
            ),
            "held_steps": sum(int(row.get("ik_held_steps", 0)) for row in rows),
        }
    return summary


__all__ = [
    "SUMMARY_SCHEMA",
    "build_summary",
    "completed_result_is_reusable",
    "completed_sweep_result_is_reusable",
    "timing_summary",
    "wilson_interval",
]
