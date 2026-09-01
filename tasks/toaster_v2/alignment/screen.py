"""Detect ACTION_SPEC 3.7 cleanliness on completeness-passers.

Completeness is ``evaluate_task`` and is the collection gate.  These checks
flag the six ways a clip can still finish while looking wrong on video.
They rank inventory and are stored as diagnostics; they do not block
collection or stitching.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from tasks.toaster_v2.ids import REAL_DATASET_QUOTA, TASK_IDS

# ACTION_SPEC 3.7.2: 0.105 and 0.621 were sideways scrapes; the other 20
# mechanism steps sat in 0.739-0.951.  0.70 is the gap, not a new number.
MIN_MECHANISM_DRIVE = 0.70
# ACTION_SPEC 3.7.3: a 16 N rim hit at 53 mm hid behind a 31 N floor landing.
# Passing clips' nonzero rim median is 3.5 N (a graze); 10 N is a real catch.
MAX_RIM_N = 10.0
MAX_STRAY_N = 10.0
# ACTION_SPEC 3.7.6: the visible bystander knock was 13 N.  Light 1 N brushes
# show up on 19 clips and barely move the other slice.
MAX_BYSTANDER_N = 10.0
# ACTION_SPEC 3.7.4: a clean pick closes on a slice that has not moved.  Settle
# plus pad contact already reads ~4.5 mm; 15 mm is past p95 of the 225 passers.
MAX_GRASP_MOVED_MM = 15.0

GATES = {
    "min_mechanism_drive": MIN_MECHANISM_DRIVE,
    "max_rim_n": MAX_RIM_N,
    "max_stray_n": MAX_STRAY_N,
    "max_bystander_n": MAX_BYSTANDER_N,
    "max_grasp_moved_mm": MAX_GRASP_MOVED_MM,
    "arm_collision": True,
    "carry_drop": True,
}


def _floats(values: Sequence[Any]) -> list[float]:
    out: list[float] = []
    for value in values:
        if value is None:
            continue
        out.append(float(value))
    return out


def _nested_max(rows: Mapping[str, Any] | None, key: str) -> float:
    if not rows:
        return 0.0
    return max((float((row or {}).get(key) or 0.0) for row in rows.values()), default=0.0)


def replay_diagnostics(case: Mapping[str, Any]) -> dict[str, Any]:
    result = case.get("result") or {}
    replay = result.get("replay") or {}
    return dict(replay.get("diagnostics") or {})


def clip_metrics(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    """Collapse one replay's 3.7 diagnostics into comparable scalars."""

    drives = _floats((diagnostics.get("mechanism_drive") or {}).values())
    return {
        "min_mechanism_drive": min(drives) if drives else None,
        "max_rim_n": _nested_max(diagnostics.get("seat_impact"), "rim_n"),
        "max_stray_n": _nested_max(diagnostics.get("seat_impact"), "stray_n"),
        "max_grasp_moved_mm": _nested_max(
            diagnostics.get("grasp_disturbance"), "moved_mm"
        ),
        "max_bystander_n": _nested_max(diagnostics.get("bystander_contact"), "peak_n"),
        "arm_collision": dict(diagnostics.get("arm_collision") or {}),
        "carry_drop": dict(diagnostics.get("carry_drop") or {}),
    }


def reject_reasons(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    """3.7 flags.  Empty means the clip is also clean; flags do not block collection."""

    reasons: list[str] = []
    if metrics.get("carry_drop"):
        reasons.append("carry_drop")
    if metrics.get("arm_collision"):
        reasons.append("arm_collision")
    drive = metrics.get("min_mechanism_drive")
    if drive is not None and float(drive) < MIN_MECHANISM_DRIVE:
        reasons.append("mechanism_drive")
    if float(metrics.get("max_rim_n") or 0.0) >= MAX_RIM_N:
        reasons.append("seat_rim")
    if float(metrics.get("max_stray_n") or 0.0) >= MAX_STRAY_N:
        reasons.append("seat_stray")
    if float(metrics.get("max_bystander_n") or 0.0) >= MAX_BYSTANDER_N:
        reasons.append("bystander")
    if float(metrics.get("max_grasp_moved_mm") or 0.0) >= MAX_GRASP_MOVED_MM:
        reasons.append("grasp_disturbance")
    return tuple(reasons)


def rank_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    """Lower is cleaner.  Drive first, then rim, then grasp, then stray/bystander."""

    drive = metrics.get("min_mechanism_drive")
    return (
        -(float(drive) if drive is not None else 1.0),
        float(metrics.get("max_rim_n") or 0.0),
        float(metrics.get("max_grasp_moved_mm") or 0.0),
        float(metrics.get("max_stray_n") or 0.0),
        float(metrics.get("max_bystander_n") or 0.0),
    )


def _case_key(case: Mapping[str, Any]) -> tuple[int, str, int]:
    return (int(case["layout_id"]), str(case["task_id"]), int(case["episode"]))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def screen_summary(
    summary: Mapping[str, Any],
    *,
    pool: Sequence[tuple[int, str, int]],
) -> dict[str, Any]:
    """Score completeness-passers in ``pool``.  3.7 flags are detection only."""

    pool_set = set(pool)
    by_key = {_case_key(case): case for case in summary.get("cases") or []}
    passing: list[tuple[tuple[int, str, int], Mapping[str, Any], dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    accepted_rows: list[dict[str, Any]] = []
    collectable_rows: list[dict[str, Any]] = []
    for key in sorted(pool_set):
        case = by_key.get(key)
        if case is None or not bool(case.get("success")):
            continue
        metrics = clip_metrics(replay_diagnostics(case))
        reasons = reject_reasons(metrics)
        row = {
            "layout_id": key[0],
            "task_id": key[1],
            "episode": key[2],
            "metrics": metrics,
            "reasons": list(reasons),
            "rank": list(rank_key(metrics)),
            "clean": not reasons,
        }
        passing.append((key, case, metrics))
        collectable_rows.append(row)
        if reasons:
            rejected.append(row)
        else:
            accepted_rows.append(row)

    collectable_rows.sort(
        key=lambda row: (
            row["layout_id"],
            row["task_id"],
            0 if row["clean"] else 1,
            row["rank"],
            row["episode"],
        )
    )
    accepted_rows.sort(
        key=lambda row: (row["layout_id"], row["task_id"], row["rank"], row["episode"])
    )
    cells: list[dict[str, Any]] = []
    for layout_id, tasks in REAL_DATASET_QUOTA.items():
        for task_id in TASK_IDS:
            if task_id not in tasks:
                continue
            quota = int(tasks[task_id])
            cell_pool = [key for key in pool_set if key[0] == layout_id and key[1] == task_id]
            completeness = sum(
                1
                for key in cell_pool
                if key in by_key and bool(by_key[key].get("success"))
            )
            cell_collectable = [
                row
                for row in collectable_rows
                if row["layout_id"] == layout_id and row["task_id"] == task_id
            ]
            cell_accepted = [
                row
                for row in accepted_rows
                if row["layout_id"] == layout_id and row["task_id"] == task_id
            ]
            cells.append(
                {
                    "layout_id": layout_id,
                    "task_id": task_id,
                    "quota": quota,
                    "pool_size": len(cell_pool),
                    "completeness_passed": completeness,
                    "collectable": len(cell_collectable),
                    "accepted": len(cell_accepted),
                    "shortfall": max(quota - len(cell_collectable), 0),
                    "collectable_episodes": [row["episode"] for row in cell_collectable],
                    "accepted_episodes": [row["episode"] for row in cell_accepted],
                    "rejected_episodes": [
                        {
                            "episode": row["episode"],
                            "reasons": row["reasons"],
                        }
                        for row in rejected
                        if row["layout_id"] == layout_id and row["task_id"] == task_id
                    ],
                }
            )
    return {
        "task_name": "toaster_v2",
        "phase": "cleanliness_screen",
        "gates": GATES,
        "pool_size": len(pool_set),
        "completeness_passed": len(passing),
        "collectable": len(collectable_rows),
        "accepted": len(accepted_rows),
        "rejected": len(rejected),
        "quota_total": sum(sum(tasks.values()) for tasks in REAL_DATASET_QUOTA.values()),
        "collectable_vs_quota": sum(cell["collectable"] for cell in cells),
        "accepted_vs_quota": sum(cell["accepted"] for cell in cells),
        "cells_below_quota": sum(1 for cell in cells if cell["shortfall"] > 0),
        "cells": cells,
        "collectable_cases": collectable_rows,
        "accepted_cases": accepted_rows,
        "rejected_cases": rejected,
    }


def run_screen(
    summary_path: Path,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Load an alignment summary, score every completeness-passer, write the report."""

    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    pool = [
        (int(case["layout_id"]), str(case["task_id"]), int(case["episode"]))
        for case in summary.get("cases") or []
    ]
    report = screen_summary(summary, pool=pool)
    report["source_summary"] = str(Path(summary_path).resolve())
    report["pool_variant_dir"] = None
    if output_dir is None:
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/tasks/toaster_v2") / f"{stamp}_clean_screen"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report["output_dir"] = str(output_dir.resolve())
    _write_json(output_dir / "screen.json", report)
    return report


__all__ = [
    "GATES",
    "MAX_BYSTANDER_N",
    "MAX_GRASP_MOVED_MM",
    "MAX_RIM_N",
    "MAX_STRAY_N",
    "MIN_MECHANISM_DRIVE",
    "clip_metrics",
    "rank_key",
    "reject_reasons",
    "run_screen",
    "screen_summary",
]
