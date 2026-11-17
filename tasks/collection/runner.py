"""Unified orchestration for the expert-collected simulation datasets.

microwave and toaster are built by real2sim replay of the real datasets instead
(``artifacts/tasks/<task>/real2sim/``) and are not collected here; their datasets are exported from the
frozen drives with ``python -m tasks.<task>.real2sim`` (``tasks/common/real2sim_export.py``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tasks.common.cadence import DEFAULT_CADENCE

TASK_NAMES = ("desk01", "tic_tac_toe")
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


def _default_work_root(output_root: Path) -> Path:
    return output_root.parent / f".{output_root.name}_collection_work"


def collection_plan(
    output_root: Path,
    *,
    tasks: Sequence[str] | None = None,
    work_root: Path | None = None,
    max_workers: int = 10,
) -> dict[str, Any]:
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    output_root = Path(output_root).resolve()
    work_root = (
        _default_work_root(output_root)
        if work_root is None
        else Path(work_root).resolve()
    )
    selected = _selected_tasks(tasks)
    if (
        output_root == work_root
        or output_root in work_root.parents
        or work_root in output_root.parents
    ):
        raise ValueError("output_root and work_root must not overlap")
    return {
        "schema": "so101_unified_collection_v1",
        "output_root": str(output_root),
        "work_root": str(work_root),
        "tasks": [
            {
                "task": task,
                "output_dir": str(output_root / DATASET_DIR_NAMES[task]),
                "work_dir": str(work_root / task),
            }
            for task in selected
        ],
        "max_workers": max_workers,
        **DEFAULT_CADENCE.to_dict(),
    }


def _collect_one(
    task: str,
    *,
    output_dir: Path,
    work_dir: Path,
    max_workers: int,
    save_preview: bool,
) -> dict[str, Any]:
    if task == "desk01":
        from tasks.desk01_v2.collection.runner import collect_all

        return collect_all(
            output_dir,
            staging_root=work_dir / "task_shards",
            workers=min(max_workers, 9),
            no_preview_videos=not save_preview,
        )
    if task == "tic_tac_toe":
        from tasks.tic_tac_toe.expert.runner import (
            DEFAULT_NUM_SHARDS,
            collect_all_shards,
        )
        from tasks.tic_tac_toe.split import DEFAULT_SPLIT_MANIFEST_PATH

        return collect_all_shards(
            output_dir,
            work_dir / "shards",
            split_manifest=DEFAULT_SPLIT_MANIFEST_PATH,
            num_shards=DEFAULT_NUM_SHARDS,
            workers=min(max_workers, DEFAULT_NUM_SHARDS),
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
        "planned",
        "attempts",
        "hard_failures",
        "failures",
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
    output_root: Path,
    *,
    tasks: Sequence[str] | None = None,
    work_root: Path | None = None,
    max_workers: int = 10,
    save_preview: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    plan = collection_plan(
        output_root,
        tasks=tasks,
        work_root=work_root,
        max_workers=max_workers,
    )
    plan["save_preview"] = save_preview
    plan["dry_run"] = dry_run
    if dry_run:
        return plan

    output_root = Path(plan["output_root"])
    work_root = Path(plan["work_root"])
    for row in plan["tasks"]:
        destination = Path(row["output_dir"])
        if destination.exists():
            raise FileExistsError(f"output already exists: {destination}")

    output_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for row in plan["tasks"]:
        task = str(row["task"])
        try:
            result = _collect_one(
                task,
                output_dir=Path(row["output_dir"]),
                work_dir=Path(row["work_dir"]),
                max_workers=max_workers,
                save_preview=save_preview,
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
    (output_root / "collection_summary.json").write_text(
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
