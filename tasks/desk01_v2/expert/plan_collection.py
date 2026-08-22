"""Execute one task's ordered segments from the DESK01 v2 collection plan."""

from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tasks.desk01_v2.collection_plan import (
    PLAN_PATH,
    get_task_plan,
    load_collection_plan,
)
from tasks.desk01_v2.expert.collection import collect
from tasks.desk01_v2.expert.config import CollectionConfig
from tasks.desk01_v2.expert.merge import merge_shards


def collect_task_from_plan(
    scene_id: str,
    task_index: int,
    output_dir: Path,
    *,
    plan_path: Path = PLAN_PATH,
    no_preview_videos: bool = False,
) -> dict[str, Any]:
    """Collect plan segments in order and merge them into one task dataset."""
    task = get_task_plan(scene_id, task_index, path=plan_path)
    output_dir = output_dir.resolve()

    def config(segment: dict[str, Any], target: Path) -> CollectionConfig:
        return CollectionConfig(
            output_dir=target,
            episodes=int(segment["episodes"]),
            max_attempts=int(segment["max_attempts"]),
            seed=int(segment["seed"]),
            sampling_mode=str(segment["sampling_mode"]),
            layout_id=str(segment["layout_id"]),
            object_order=str(segment["object_order"]),
            scene_ids=(scene_id,),
            task_indices=(task_index,),
            no_preview_videos=no_preview_videos,
        )

    if len(task["segments"]) == 1:
        return collect(config(task["segments"][0], output_dir))

    staging_root = output_dir.parent / f".{output_dir.name}_segments"
    if output_dir.exists() or staging_root.exists():
        raise FileExistsError("output or plan staging directory already exists")
    staging_root.mkdir(parents=True)
    segment_dirs: list[Path] = []
    for segment in task["segments"]:
        segment_dir = staging_root / (
            f"segment_{int(segment['sequence']):02d}_{segment['layout_id']}_lerobot_v21"
        )
        collect(config(segment, segment_dir))
        segment_dirs.append(segment_dir)
    manifest = merge_shards(
        segment_dirs,
        output_dir,
        expected_episodes=int(task["total_episodes"]),
    )
    shutil.rmtree(staging_root)
    return manifest


def _planned_tasks(plan: dict[str, Any]) -> list[tuple[str, int, int]]:
    return [
        (
            str(scene["scene_id"]),
            int(task["task_index"]),
            int(task["total_episodes"]),
        )
        for scene in plan["scenes"]
        for task in scene["tasks"]
    ]


def _collect_planned_task(
    scene_id: str,
    task_index: int,
    output_dir: Path,
    plan_path: Path,
    no_preview_videos: bool,
) -> dict[str, Any]:
    manifest = collect_task_from_plan(
        scene_id,
        task_index,
        output_dir,
        plan_path=plan_path,
        no_preview_videos=no_preview_videos,
    )
    return {
        "scene_id": scene_id,
        "task_index": task_index,
        "output_dir": str(output_dir),
        "manifest": manifest,
    }


def collect_all_from_plan(
    output_root: Path,
    *,
    plan_path: Path = PLAN_PATH,
    workers: int = 1,
    no_preview_videos: bool = False,
) -> dict[str, Any]:
    """Collect every D1-D5 task from the authoritative plan."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    output_root = output_root.resolve()
    plan_path = plan_path.resolve()
    if output_root.exists():
        raise FileExistsError(f"output root already exists: {output_root}")
    plan = load_collection_plan(plan_path)
    tasks = _planned_tasks(plan)
    output_root.mkdir(parents=True)
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    def record_result(
        scene_id: str,
        task_index: int,
        result: dict[str, Any] | None,
        error: Exception | None,
    ) -> None:
        tag = f"{scene_id}/task{task_index}"
        if error is None:
            assert result is not None
            completed.append(result)
            print(f"completed collection task: {tag}", file=sys.stderr, flush=True)
        else:
            failures.append(
                {
                    "scene_id": scene_id,
                    "task_index": task_index,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            print(f"failed collection task: {tag}: {error}", file=sys.stderr, flush=True)

    if workers == 1:
        for scene_id, task_index, _ in tasks:
            output_dir = output_root / scene_id / f"task{task_index}_lerobot_v21"
            try:
                result = _collect_planned_task(
                    scene_id,
                    task_index,
                    output_dir,
                    plan_path,
                    no_preview_videos,
                )
            except Exception as error:
                record_result(scene_id, task_index, None, error)
            else:
                record_result(scene_id, task_index, result, None)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = {}
            for scene_id, task_index, _ in tasks:
                output_dir = (
                    output_root / scene_id / f"task{task_index}_lerobot_v21"
                )
                future = pool.submit(
                    _collect_planned_task,
                    scene_id,
                    task_index,
                    output_dir,
                    plan_path,
                    no_preview_videos,
                )
                futures[future] = (scene_id, task_index)
            for future in as_completed(futures):
                scene_id, task_index = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    record_result(scene_id, task_index, None, error)
                else:
                    record_result(scene_id, task_index, result, None)

    completed.sort(key=lambda row: (row["scene_id"], row["task_index"]))
    failures.sort(key=lambda row: (row["scene_id"], row["task_index"]))
    summary = {
        "schema": "desk01_v2_full_collection_v1",
        "task": "desk01_v2",
        "plan": str(plan_path),
        "output_root": str(output_root),
        "workers": min(workers, len(tasks)),
        "requested_tasks": len(tasks),
        "requested_episodes": sum(total for _, _, total in tasks),
        "completed_tasks": len(completed),
        "successful_episodes": sum(
            int(row["manifest"].get("successful_episodes", 0))
            for row in completed
        ),
        "complete": not failures and len(completed) == len(tasks),
        "tasks": completed,
        "failures": failures,
    }
    (output_root / "collection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    if failures:
        failed_tags = ", ".join(
            f"{row['scene_id']}/task{row['task_index']}" for row in failures
        )
        raise RuntimeError(f"collection failed for: {failed_tags}")
    return summary


__all__ = ["collect_all_from_plan", "collect_task_from_plan"]
