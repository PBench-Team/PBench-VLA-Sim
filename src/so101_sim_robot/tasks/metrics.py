"""Task-plugin metric primitives independent of evaluation orchestration."""

from __future__ import annotations

import math
from typing import Sequence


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


def aggregate_metric(rows: Sequence[dict], key: str = "success") -> dict:
    trials = len(rows)
    successes = sum(bool(row[key]) for row in rows)
    if not trials:
        return {
            "successes": 0,
            "trials": 0,
            "success_rate": None,
            "wilson_95": None,
        }
    return {
        "successes": successes,
        "trials": trials,
        "success_rate": successes / trials,
        "wilson_95": wilson_interval(successes, trials),
    }


__all__ = ["aggregate_metric", "wilson_interval"]
