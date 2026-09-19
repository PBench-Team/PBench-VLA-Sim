"""Unified orchestration for the four production simulation datasets."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tasks.common.cadence import CadenceConfig

TASK_NAMES = ("desk01", "microwave", "tic_tac_toe", "toaster")
DATASET_DIR_NAMES = {task: task for task in TASK_NAMES}
MICROWAVE_WORKERS = 7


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
    expert_hz: int = 50,
    dataset_fps: int = 50,
    microwave_evidence_root: Path | None = None,
) -> dict[str, Any]:
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    cadence = CadenceConfig(expert_hz=expert_hz, dataset_fps=dataset_fps)
    output_root = Path(output_root).resolve()
    work_root = (
        _default_work_root(output_root)
        if work_root is None
        else Path(work_root).resolve()
    )
    selected = _selected_tasks(tasks)
    if "microwave" in selected and microwave_evidence_root is None:
        raise ValueError(
            "--microwave-evidence-root is required when collecting microwave"
        )
    if "microwave" in selected and max_workers < MICROWAVE_WORKERS:
        raise ValueError(
            f"microwave requires max_workers >= {MICROWAVE_WORKERS}"
        )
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
        **cadence.to_dict(),
        "microwave_evidence_root": (
            None
            if microwave_evidence_root is None
            else str(Path(microwave_evidence_root).resolve())
        ),
    }


def _collect_one(
    task: str,
    *,
    output_dir: Path,
    work_dir: Path,
    max_workers: int,
    expert_hz: int,
    dataset_fps: int,
    save_preview: bool,
    microwave_evidence_root: Path | None,
    allow_failed_microwave_validation: bool,
) -> dict[str, Any]:
    if task == "desk01":
        from tasks.desk01_v2.collection.runner import collect_all

        return collect_all(
            output_dir,
            staging_root=work_dir / "task_shards",
            workers=min(max_workers, 9),
            no_preview_videos=not save_preview,
            expert_hz=expert_hz,
            dataset_fps=dataset_fps,
        )
    if task == "microwave":
        from tasks.microwave.collection.runner import (
            MAX_PARALLEL_TASKS,
            collect_all_tasks,
        )

        assert MAX_PARALLEL_TASKS == MICROWAVE_WORKERS
        assert microwave_evidence_root is not None
        return collect_all_tasks(
            output_dir,
            evidence_root=microwave_evidence_root,
            max_workers=MAX_PARALLEL_TASKS,
            save_preview=save_preview,
            allow_failed_strategy_validation=(
                allow_failed_microwave_validation
            ),
            expert_hz=expert_hz,
            dataset_fps=dataset_fps,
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
            expert_hz=expert_hz,
            dataset_fps=dataset_fps,
        )
    if task == "toaster":
        from tasks.toaster_v2.alignment.run import MAX_PARALLEL_CASES
        from tasks.toaster_v2.collection.plan import (
            FROZEN_SCREEN,
            frozen_stitch_paths,
        )
        from tasks.toaster_v2.collection.runner import run_collect
        from tasks.toaster_v2.replay.clips import FULL_EXPORT_DIR

        return run_collect(
            FROZEN_SCREEN,
            output_dir=output_dir,
            stitch_path=list(frozen_stitch_paths()),
            max_workers=min(max_workers, MAX_PARALLEL_CASES),
            save_preview=save_preview,
            variant_dir=FULL_EXPORT_DIR,
            expert_hz=expert_hz,
            dataset_fps=dataset_fps,
            verify_actions=True,
            tiered=True,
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
    expert_hz: int = 50,
    dataset_fps: int = 50,
    save_preview: bool = True,
    microwave_evidence_root: Path | None = None,
    allow_failed_microwave_validation: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    plan = collection_plan(
        output_root,
        tasks=tasks,
        work_root=work_root,
        max_workers=max_workers,
        expert_hz=expert_hz,
        dataset_fps=dataset_fps,
        microwave_evidence_root=microwave_evidence_root,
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
                expert_hz=expert_hz,
                dataset_fps=dataset_fps,
                save_preview=save_preview,
                microwave_evidence_root=microwave_evidence_root,
                allow_failed_microwave_validation=(
                    allow_failed_microwave_validation
                ),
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
    "MICROWAVE_WORKERS",
    "TASK_NAMES",
    "CollectionRunError",
    "collect_datasets",
    "collection_plan",
]
