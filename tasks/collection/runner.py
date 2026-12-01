"""Unified orchestration for generating all four SO101 simulation datasets.

- ``desk01`` and ``tic_tac_toe`` run scripted experts with parallel sharding.
- ``microwave`` and ``toaster_v2`` replay bundled frozen real2sim drives
  (``tasks/<task>/data/real2sim_drives/``) and render three cameras offline.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tasks.common.cadence import DEFAULT_CADENCE

TASK_NAMES = ("desk01", "tic_tac_toe", "microwave", "toaster_v2")
DATASET_DIR_NAMES = {task: task for task in TASK_NAMES}


class CollectionRunError(RuntimeError):
    def __init__(self, report: dict[str, Any]) -> None:
        super().__init__("one or more dataset collections failed")
        self.report = report


def _selected_tasks(tasks: Sequence[str] | None) -> tuple[str, ...]:
    if not tasks:
        return TASK_NAMES
    unknown = sorted(set(tasks).difference(TASK_NAMES))
    if unknown:
        raise ValueError(f"unknown collection tasks: {', '.join(unknown)}")
    selected = set(tasks)
    return tuple(task for task in TASK_NAMES if task in selected)


def _default_work_dir(output_dir: Path) -> Path:
    return output_dir / ".work"


def collection_plan(
    output_dir: Path,
    *,
    tasks: Sequence[str] | None = None,
    work_dir: Path | None = None,
    workers: int = 8,
    egl_device: int | None = None,
) -> dict[str, Any]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if egl_device is not None and egl_device < 0:
        raise ValueError("egl_device must be non-negative")
    output_dir = Path(output_dir).resolve()
    work_dir = (
        _default_work_dir(output_dir)
        if work_dir is None
        else Path(work_dir).resolve()
    )
    selected = _selected_tasks(tasks)
    if work_dir == output_dir or work_dir == output_dir / "collection_summary.json" or work_dir in output_dir.parents:
        raise ValueError("output_dir and work_dir must not overlap")
    for task in selected:
        target = output_dir / DATASET_DIR_NAMES[task]
        task_work = work_dir / task
        if (
            work_dir == target
            or target in work_dir.parents
            or work_dir in target.parents
            or task_work == target
            or target in task_work.parents
            or task_work in target.parents
        ):
            raise ValueError("output_dir and work_dir must not overlap")
    return {
        "schema": "so101_unified_collection_v2",
        "output_dir": str(output_dir),
        "work_dir": str(work_dir),
        "tasks": [
            {
                "task": task,
                "output_dir": str(output_dir / DATASET_DIR_NAMES[task]),
                "work_dir": str(work_dir / task),
            }
            for task in selected
        ],
        "workers": workers,
        "egl_device": egl_device,
        **DEFAULT_CADENCE.to_dict(),
    }


def _collect_one(
    task: str,
    *,
    output_dir: Path,
    work_dir: Path,
    workers: int,
    save_preview: bool,
    keep_work: bool,
    egl_device: int | None,
) -> dict[str, Any]:
    if task == "desk01":
        from tasks.desk01_v2.collection.runner import collect_all

        return collect_all(
            output_dir,
            staging_root=work_dir,
            workers=min(workers, 9),
            no_preview_videos=not save_preview,
            keep_work=keep_work,
        )
    if task == "tic_tac_toe":
        from tasks.tic_tac_toe.expert.runner import (
            DEFAULT_NUM_SHARDS,
            collect_all_shards,
        )
        from tasks.tic_tac_toe.split import DEFAULT_SPLIT_MANIFEST_PATH

        return collect_all_shards(
            output_dir,
            work_dir,
            split_manifest=DEFAULT_SPLIT_MANIFEST_PATH,
            num_shards=DEFAULT_NUM_SHARDS,
            workers=min(workers, DEFAULT_NUM_SHARDS),
            keep_work=keep_work,
        )
    if task in {"microwave", "toaster_v2"}:
        import importlib

        from tasks.common.real2sim_export import export_dataset

        module_name = f"tasks.{task}.real2sim"
        module = importlib.import_module(module_name)
        return export_dataset(
            module_name,
            module.DEFAULT_DRIVES_DIR,
            output_dir,
            work_dir=work_dir,
            workers=workers,
            egl_device=egl_device,
            save_preview=save_preview,
            keep_work=keep_work,
        )
    raise AssertionError(f"unhandled task {task}")


def _result_summary(result: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "schema",
        "gate",
        "complete",
        "automatic_checks_passed",
        "requested_tasks",
        "completed_tasks",
        "requested_episodes",
        "expected_episodes",
        "successful_episodes",
        "saved_episodes",
        "episodes",
        "frames",
        "planned",
        "attempts",
        "hard_failures",
        "failures",
        "rejected",
        "stop_reason",
    )
    summary = {key: result[key] for key in keys if key in result}
    merge = result.get("merge")
    if isinstance(merge, dict):
        summary["merge"] = {
            key: value
            for key, value in merge.items()
            if key
            in {
                "automatic_checks_passed",
                "successful_episodes",
                "saved_episodes",
                "num_shards",
                "total_tasks",
            }
        }
    return summary


def collect_datasets(
    output_dir: Path,
    *,
    tasks: Sequence[str] | None = None,
    work_dir: Path | None = None,
    workers: int = 8,
    egl_device: int | None = None,
    save_preview: bool = True,
    keep_work: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    plan = collection_plan(
        output_dir,
        tasks=tasks,
        work_dir=work_dir,
        workers=workers,
        egl_device=egl_device,
    )
    plan["save_preview"] = save_preview
    plan["keep_work"] = keep_work
    plan["dry_run"] = dry_run
    if dry_run:
        return plan

    output_dir = Path(plan["output_dir"])
    work_dir = Path(plan["work_dir"])
    for row in plan["tasks"]:
        destination = Path(row["output_dir"])
        if destination.exists():
            raise FileExistsError(f"output already exists: {destination}")

    prev_gl = os.environ.get("MUJOCO_GL")
    prev_egl = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if egl_device is not None:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device)

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    try:
        for row in plan["tasks"]:
            task = str(row["task"])
            try:
                result = _collect_one(
                    task,
                    output_dir=Path(row["output_dir"]),
                    work_dir=Path(row["work_dir"]),
                    workers=workers,
                    save_preview=save_preview,
                    keep_work=keep_work,
                    egl_device=egl_device,
                )
            except Exception as error:  # noqa: BLE001 - preserve independent failures
                failures.append(
                    {
                        "task": task,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            else:
                summary = _result_summary(result)
                results.append(
                    {
                        "task": task,
                        "output_dir": row["output_dir"],
                        "report": summary,
                    }
                )
                if result.get("automatic_checks_passed") is not True:
                    failures.append(
                        {
                            "task": task,
                            "error": "collection automatic checks failed",
                        }
                    )
    finally:
        if egl_device is not None:
            if prev_gl is None:
                os.environ.pop("MUJOCO_GL", None)
            else:
                os.environ["MUJOCO_GL"] = prev_gl
            if prev_egl is None:
                os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
            else:
                os.environ["MUJOCO_EGL_DEVICE_ID"] = prev_egl

    if not keep_work and work_dir.exists() and not any(work_dir.iterdir()):
        work_dir.rmdir()

    completed_tasks = [
        row["task"]
        for row in results
        if row["report"].get("automatic_checks_passed") is True
    ]
    report = {
        **plan,
        "completed_tasks": completed_tasks,
        "results": results,
        "failures": failures,
        "automatic_checks_passed": (
            not failures and len(completed_tasks) == len(plan["tasks"])
        ),
    }
    (output_dir / "collection_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if not report["automatic_checks_passed"]:
        raise CollectionRunError(report)
    return report


__all__ = [
    "DATASET_DIR_NAMES",
    "TASK_NAMES",
    "CollectionRunError",
    "collect_datasets",
    "collection_plan",
]
