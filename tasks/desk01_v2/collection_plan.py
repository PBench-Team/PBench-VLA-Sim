"""Load and validate the authoritative DESK01 v2 collection plan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tasks.desk01_v2.catalog import TASK_NAME, get_scene, load_scenes
from tasks.desk01_v2.layout import SAMPLING_MODES
from tasks.desk01_v2.layouts import (
    restricted_task_block_center_y_max,
    task_box_placements,
    task_layout_ids,
)

PLAN_PATH = Path(__file__).resolve().parent / "data" / "collection_plan.json"
PLAN_SCHEMA = "desk01_v2_collection_plan_v1"


def load_collection_plan(path: Path = PLAN_PATH) -> dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_collection_plan(plan)
    if errors:
        raise ValueError("; ".join(errors))
    return plan


def validate_collection_plan(plan: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if plan.get("schema") != PLAN_SCHEMA:
        errors.append(f"schema must be {PLAN_SCHEMA}")
    if plan.get("task") != TASK_NAME:
        errors.append(f"task must be {TASK_NAME}")
    if plan.get("status") != "collection_active":
        errors.append("status must be collection_active")

    catalog_ids = [scene["scene_id"] for scene in load_scenes()]
    scene_rows = plan.get("scenes")
    if not isinstance(scene_rows, list):
        return [*errors, "scenes must be a list"]
    if [row.get("scene_id") for row in scene_rows] != catalog_ids:
        errors.append("plan scenes must match the D1-D5 catalog order")

    seen_seeds: set[int] = set()
    calculated_total = 0
    for scene_row in scene_rows:
        scene_id = str(scene_row.get("scene_id"))
        try:
            scene = get_scene(scene_id)
        except KeyError:
            errors.append(f"unknown scene {scene_id!r}")
            continue
        task_rows = scene_row.get("tasks")
        if not isinstance(task_rows, list):
            errors.append(f"{scene_id}: tasks must be a list")
            continue
        if [row.get("task_index") for row in task_rows] != list(
            range(len(scene["tasks"]))
        ):
            errors.append(f"{scene_id}: task indices must cover the catalog in order")
        scene_total = 0
        for task_row in task_rows:
            task_index = int(task_row.get("task_index", -1))
            segments = task_row.get("segments")
            tag = f"{scene_id}/task{task_index}"
            if not isinstance(segments, list) or not segments:
                errors.append(f"{tag}: segments must be a non-empty list")
                continue
            if [segment.get("sequence") for segment in segments] != list(
                range(len(segments))
            ):
                errors.append(f"{tag}: segment sequences must be contiguous")
            task_total = 0
            for segment in segments:
                layout_id = segment.get("layout_id")
                if layout_id not in task_layout_ids(scene, task_index):
                    errors.append(f"{tag}: invalid layout_id {layout_id!r}")
                    continue
                sampling_mode = segment.get("sampling_mode")
                if sampling_mode not in SAMPLING_MODES:
                    errors.append(f"{tag}: invalid sampling_mode {sampling_mode!r}")
                if sampling_mode == "task_layout_restricted":
                    try:
                        restricted_task_block_center_y_max(scene)
                    except ValueError as exc:
                        errors.append(f"{tag}: {exc}")
                if segment.get("object_order") != "left_to_right":
                    errors.append(f"{tag}: object_order must be left_to_right")
                episodes = int(segment.get("episodes", 0))
                max_attempts = int(segment.get("max_attempts", 0))
                seed = int(segment.get("seed", -1))
                if episodes <= 0 or max_attempts < episodes:
                    errors.append(f"{tag}: invalid episode/attempt quota")
                if seed < 0 or seed in seen_seeds:
                    errors.append(f"{tag}: seed must be non-negative and unique")
                seen_seeds.add(seed)
                expected = {
                    item.asset_id: list(item.center_m[:2])
                    for item in task_box_placements(scene, task_index, layout_id)
                }
                actual = segment.get("box_centers_m")
                if set(actual or {}) != set(expected) or any(
                    not np.allclose(actual[box_id], center, atol=1e-12)
                    for box_id, center in expected.items()
                ):
                    errors.append(f"{tag}: box centers do not match {layout_id}")
                task_total += episodes
            if task_total != int(task_row.get("total_episodes", -1)):
                errors.append(f"{tag}: segment quotas do not match task total")
            scene_total += task_total
        if scene_total != int(scene_row.get("total_episodes", -1)):
            errors.append(f"{scene_id}: task quotas do not match scene total")
        calculated_total += scene_total
    if calculated_total != int(plan.get("total_episodes", -1)):
        errors.append("scene quotas do not match total_episodes")
    return errors


def get_task_plan(
    scene_id: str,
    task_index: int,
    *,
    path: Path = PLAN_PATH,
) -> dict[str, Any]:
    plan = load_collection_plan(path)
    for scene in plan["scenes"]:
        if scene["scene_id"] != scene_id:
            continue
        for task in scene["tasks"]:
            if int(task["task_index"]) == task_index:
                return task
    raise KeyError(f"collection plan has no {scene_id}/task{task_index}")


__all__ = [
    "PLAN_PATH",
    "PLAN_SCHEMA",
    "get_task_plan",
    "load_collection_plan",
    "validate_collection_plan",
]
