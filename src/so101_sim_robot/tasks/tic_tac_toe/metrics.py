"""Tic-Tac-Toe placement/task metrics and target/actual confusion matrix."""

from __future__ import annotations

from typing import Any, Sequence

from so101_sim_robot.tasks.metrics import aggregate_metric


def _dual_success(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "placement_success": aggregate_metric(rows, "placement_success"),
        "task_success": aggregate_metric(rows, "task_success"),
    }


def _breakdown(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    values = sorted({row[key] for row in rows}, key=lambda value: str(value))
    return {
        str(value): _dual_success([row for row in rows if row[key] == value])
        for value in values
    }


def build_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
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
        "by_split": _breakdown(rows, "split") if rows and "split" in rows[0] else {},
        "by_side": _breakdown(rows, "side_to_move"),
        "by_bucket": _breakdown(rows, "bucket_id"),
        "by_tactic": _breakdown(rows, "tactic"),
        "by_occupied_count": _breakdown(rows, "occupied_count"),
        "target_actual_confusion": {
            "row_axis": "optimal_cell",
            "column_axis": "placed_cell",
            "cell_order": list(range(9)),
            "matrix": matrix,
            "invalid_actual_by_failure": dict(sorted(invalid_actual.items())),
        },
    }


__all__ = ["build_metrics"]
