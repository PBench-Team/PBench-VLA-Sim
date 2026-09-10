"""Load the frozen D1-D5 production collection plan."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from tasks.desk01_v2.catalog import TASK_NAME, get_scene, load_scenes
from tasks.desk01_v2.layout import (
    SAMPLING_MODES,
    restricted_task_block_center_y_max,
    task_layout_ids,
)

PLAN_PATH = Path(__file__).resolve().parent / "data" / "collection_plan.json"
PLAN_SCHEMA = "desk01_v2_collection_plan_v2"
OBJECT_ORDER = "left_to_right"
# 逐 task 对齐真机数据集 desk01_v21（422 条，9 个 task 与仿真 instruction 一一对应）。
REAL_DATASET_QUOTA: Mapping[tuple[str, int], int] = MappingProxyType(
    {
        ("D1", 0): 50,
        ("D1", 1): 50,
        ("D2", 0): 50,
        ("D3", 0): 50,
        ("D4", 0): 50,
        ("D4", 1): 50,
        ("D4", 2): 21,
        ("D5", 0): 50,
        ("D5", 1): 51,
    }
)
TOTAL_EPISODES = sum(REAL_DATASET_QUOTA.values())


def load_collection_plan(path: Path = PLAN_PATH) -> dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    errors = _validate_collection_plan(plan)
    if errors:
        raise ValueError("; ".join(errors))
    return plan


def _validate_collection_plan(plan: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if plan.get("schema") != PLAN_SCHEMA:
        errors.append(f"schema must be {PLAN_SCHEMA}")
    if plan.get("task") != TASK_NAME:
        errors.append(f"task must be {TASK_NAME}")
    if plan.get("object_order") != OBJECT_ORDER:
        errors.append(f"object_order must be {OBJECT_ORDER}")

    scene_rows = plan.get("scenes")
    if not isinstance(scene_rows, list):
        return [*errors, "scenes must be a list"]
    catalog_ids = [scene["scene_id"] for scene in load_scenes()]
    if [row.get("scene_id") for row in scene_rows] != catalog_ids:
        errors.append("plan scenes must match D1-D5 in order")

    seeds: set[int] = set()
    total = 0
    for scene_row in scene_rows:
        scene_id = str(scene_row.get("scene_id"))
        try:
            scene = get_scene(scene_id)
        except KeyError:
            errors.append(f"unknown scene {scene_id!r}")
            continue
        tasks = scene_row.get("tasks")
        if not isinstance(tasks, list):
            errors.append(f"{scene_id}: tasks must be a list")
            continue
        if [row.get("task_index") for row in tasks] != list(
            range(len(scene["tasks"]))
        ):
            errors.append(f"{scene_id}: tasks must cover the catalog in order")
        for task in tasks:
            task_index = int(task.get("task_index", -1))
            tag = f"{scene_id}/task{task_index}"
            segments = task.get("segments")
            if not isinstance(segments, list) or not segments:
                errors.append(f"{tag}: segments must be a non-empty list")
                continue
            task_total = 0
            for segment in segments:
                layout_id = segment.get("layout_id")
                if layout_id not in task_layout_ids(scene, task_index):
                    errors.append(f"{tag}: invalid layout {layout_id!r}")
                sampling_mode = segment.get("sampling_mode")
                if sampling_mode not in SAMPLING_MODES:
                    errors.append(f"{tag}: invalid sampling mode {sampling_mode!r}")
                elif sampling_mode == "task_layout_restricted":
                    try:
                        restricted_task_block_center_y_max(scene)
                    except ValueError as exc:
                        errors.append(f"{tag}: {exc}")
                episodes = int(segment.get("episodes", 0))
                max_attempts = int(segment.get("max_attempts", 0))
                seed = int(segment.get("seed", -1))
                if episodes <= 0 or max_attempts < episodes:
                    errors.append(f"{tag}: invalid episode/attempt quota")
                if seed < 0 or seed in seeds:
                    errors.append(f"{tag}: seed must be non-negative and unique")
                seeds.add(seed)
                task_total += episodes
            quota = REAL_DATASET_QUOTA.get((scene_id, task_index))
            if quota is None:
                errors.append(f"{tag}: no real-dataset quota")
            elif task_total != quota:
                errors.append(f"{tag}: segments must total {quota}")
            total += task_total
    if total != TOTAL_EPISODES:
        errors.append(f"plan must contain {TOTAL_EPISODES} episodes")
    return errors


def planned_tasks(plan: dict[str, Any]) -> list[tuple[str, int, dict[str, Any]]]:
    return [
        (str(scene["scene_id"]), int(task["task_index"]), task)
        for scene in plan["scenes"]
        for task in scene["tasks"]
    ]


def get_task_plan(
    scene_id: str,
    task_index: int,
    *,
    path: Path = PLAN_PATH,
) -> dict[str, Any]:
    for planned_scene, planned_task, task in planned_tasks(
        load_collection_plan(path)
    ):
        if (planned_scene, planned_task) == (scene_id, task_index):
            return task
    raise KeyError(f"collection plan has no {scene_id}/task{task_index}")


__all__ = [
    "OBJECT_ORDER",
    "PLAN_PATH",
    "REAL_DATASET_QUOTA",
    "TOTAL_EPISODES",
    "get_task_plan",
    "load_collection_plan",
    "planned_tasks",
]
