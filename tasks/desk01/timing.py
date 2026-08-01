"""Small helpers for desk01 wall-clock timing summaries."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def summarize_timings(
    rows: Iterable[Mapping[str, float]],
) -> dict[str, dict[str, float | int]]:
    """Aggregate sparse per-attempt stage timings."""
    values_by_stage: dict[str, list[float]] = {}
    for row in rows:
        for stage, raw_value in row.items():
            value = float(raw_value)
            if value < 0.0:
                raise ValueError(f"timing {stage!r} must be non-negative")
            values_by_stage.setdefault(str(stage), []).append(value)

    summary: dict[str, dict[str, float | int]] = {}
    for stage, values in sorted(values_by_stage.items()):
        array = np.asarray(values, dtype=float)
        summary[stage] = {
            "count": int(array.size),
            "sum_s": float(array.sum()),
            "mean_s": float(array.mean()),
            "p50_s": float(np.percentile(array, 50)),
            "p95_s": float(np.percentile(array, 95)),
            "max_s": float(array.max()),
        }
    return summary


def timing_rows_from_trials(
    trials: Iterable[Mapping[str, Any]],
) -> list[dict[str, float]]:
    """Extract timing rows from serialized trial records."""
    return [
        {
            str(stage): float(value)
            for stage, value in row.get("trial", {})
            .get("timings_s", {})
            .items()
        }
        for row in trials
    ]


def reliability_status(
    successes: int,
    attempts: int,
    *,
    target: float,
    minimum_samples: int,
) -> tuple[bool | None, str | None]:
    """Return warning-only reliability status for Success@2."""
    if not 0.0 <= target <= 1.0:
        raise ValueError("target must be in [0, 1]")
    if minimum_samples <= 0:
        raise ValueError("minimum_samples must be positive")
    if attempts < minimum_samples:
        return None, (
            "insufficient prepared executions for reliability evaluation: "
            f"{attempts}/{minimum_samples}"
        )
    rate = successes / attempts if attempts else 0.0
    if rate < target:
        return False, (
            f"Success@2 {successes}/{attempts}={rate:.3f} is below warning "
            f"target {target:.3f}; saved episodes remain valid"
        )
    return True, None


__all__ = [
    "reliability_status",
    "summarize_timings",
    "timing_rows_from_trials",
]
