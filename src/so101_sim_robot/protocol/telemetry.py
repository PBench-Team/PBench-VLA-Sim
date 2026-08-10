"""Shared timing and timestamp primitives for evaluation artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

import numpy as np


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


__all__ = ["timing_summary", "utc_now"]
