"""Analytic first guess for the five frozen furniture poses.

Priority is layout first, trajectory second.  This module never writes a
per-clip scene.  Grasp ``object_xy`` is a contact point on a slot or pocket,
not the furniture origin, so it is not subtracted from the layout centre.
The millimetre-scale suggestion is the median of the historical clip furniture
bias across a layout's baseline cells — that bias was already measured relative
to the numbered pose.  Baking it in is a later, explicit edit of
``layout.TOASTER_LAYOUTS`` or ``layout.LAYOUT_RESIDUAL_M``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tasks.toaster_v2.catalog import baseline_cases
from tasks.toaster_v2.ids import BASELINE_CASES, LAYOUT_IDS, clip_stem
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v2.replay.clips import CLIP_DIR, VARIANT_DIR

CONTAINER_TASKS = frozenset({"task3", "task4", "task5", "task6"})
TOASTER_TASKS = frozenset({"task3", "task4", "task5", "task6", "task7"})


def _median_mm(rows: Sequence[Sequence[float]]) -> list[float] | None:
    if not rows:
        return None
    array = np.asarray(rows, dtype=float)
    return np.round(np.median(array, axis=0), 2).tolist()


def _spread_mm(rows: Sequence[Sequence[float]]) -> list[float] | None:
    if len(rows) < 2:
        return None
    array = np.asarray(rows, dtype=float)
    return np.round(np.ptp(array, axis=0), 2).tolist()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _cell_payloads(layout_id: int, task_id: str) -> list[dict[str, Any]]:
    stem = clip_stem(layout_id, task_id)
    reference = CLIP_DIR / f"{stem}.json"
    if not reference.exists():
        return []
    payloads = [_load_json(reference)]
    payloads.extend(
        _load_json(path) for path in sorted(VARIANT_DIR.glob(f"{stem}_ep*.json"))
    )
    return payloads


def propose_layout_shifts(
    cases: Sequence[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Return one shared millimetre suggestion per layout.

    The suggestion is the median historical toaster/container bias of the
    baseline clips.  Episode-level ``object_xy`` scatter is reported so it is
    obvious why a per-clip scene is not allowed.
    """

    selected = tuple(cases) if cases is not None else BASELINE_CASES
    by_layout: dict[int, list[str]] = defaultdict(list)
    for layout_id, task_id in selected:
        by_layout[layout_id].append(task_id)

    layouts: list[dict[str, Any]] = []
    for layout_id in LAYOUT_IDS:
        scene = scene_for_layout(layout_id)
        toaster_bias: list[list[float]] = []
        container_bias: list[list[float]] = []
        toaster_cell_medians: list[list[float]] = []
        container_cell_medians: list[list[float]] = []
        toaster_xy: list[list[float]] = []
        container_xy: list[list[float]] = []
        cells: list[dict[str, Any]] = []
        for task_id in by_layout.get(layout_id, []):
            payloads = _cell_payloads(layout_id, task_id)
            cell_toaster_bias = [
                list(payload.get("toaster_bias_mm") or [0.0, 0.0, 0.0])
                for payload in payloads
            ]
            cell_container_bias = [
                list(payload.get("container_bias_mm") or [0.0, 0.0, 0.0])
                for payload in payloads
            ]
            toaster_bias.extend(cell_toaster_bias)
            container_bias.extend(cell_container_bias)
            toaster_median = _median_mm(cell_toaster_bias)
            container_median = _median_mm(cell_container_bias)
            if toaster_median is not None and task_id in TOASTER_TASKS:
                toaster_cell_medians.append(toaster_median)
            if container_median is not None and task_id in CONTAINER_TASKS:
                container_cell_medians.append(container_median)
            for payload in payloads:
                for anchor in payload.get("anchors") or ():
                    owner = str(anchor.get("owner"))
                    xy = [float(anchor["object_xy"][0]), float(anchor["object_xy"][1])]
                    if owner == "toaster":
                        toaster_xy.append(xy)
                    elif owner == "container":
                        container_xy.append(xy)
            cells.append(
                {
                    "task_id": task_id,
                    "clip_count": len(payloads),
                    "median_toaster_bias_mm": toaster_median,
                    "median_container_bias_mm": container_median,
                    "historical_reference_bias_mm": (
                        None
                        if not payloads
                        else {
                            "episode": int(payloads[0]["episode"]),
                            "toaster_bias_mm": list(
                                payloads[0].get("toaster_bias_mm") or [0.0, 0.0, 0.0]
                            ),
                            "container_bias_mm": list(
                                payloads[0].get("container_bias_mm")
                                or [0.0, 0.0, 0.0]
                            ),
                        }
                    ),
                }
            )
        layouts.append(
            {
                "layout_id": layout_id,
                "current_toaster_xy_m": list(scene.toaster_center_xy_m),
                "current_container_xyz_m": list(scene.bread_box_center_m),
                "suggested_toaster_shift_mm": _median_mm(toaster_cell_medians),
                "suggested_container_shift_mm": _median_mm(container_cell_medians),
                "toaster_bias_range_mm": _spread_mm(toaster_bias),
                "container_bias_range_mm": _spread_mm(container_bias),
                "toaster_anchor_xy_range_mm": (
                    None
                    if not toaster_xy
                    else np.round(np.ptp(np.asarray(toaster_xy), axis=0) * 1000.0, 2).tolist()
                ),
                "container_anchor_xy_range_mm": (
                    None
                    if not container_xy
                    else np.round(
                        np.ptp(np.asarray(container_xy), axis=0) * 1000.0, 2
                    ).tolist()
                ),
                "clip_count": len(toaster_bias),
                "cells": cells,
            }
        )
    return {
        "policy": "five_frozen_layouts",
        "note": (
            "Suggested shifts give each baseline task one vote (median of "
            "per-cell medians of historical clip furniture bias), already "
            "relative to the numbered pose. "
            "Anchor xy scatter is the episode-level spread; it is not a reason "
            "to give each clip its own scene.  Bake a candidate only after a "
            "physics replay on that shared pose."
        ),
        "baseline_cases": [
            {"layout_id": layout_id, "task_id": task_id}
            for layout_id, task_id in selected
        ],
        "layouts": layouts,
    }


def fit_payload() -> dict[str, Any]:
    return propose_layout_shifts(baseline_cases())


__all__ = ["fit_payload", "propose_layout_shifts"]
