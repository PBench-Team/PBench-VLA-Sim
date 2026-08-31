"""Same-task task3/task4 segment swap: contact replay, joint-space bridge.

Does not borrow mechanism clips from other tasks.  Identity combinations
(the original mother clip) are skipped.  Completeness and ACTION_SPEC 3.7
are re-measured on the stitched clip.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

from tasks.toaster_v2.alignment.inventory import SegmentIndex, load_index
from tasks.toaster_v2.alignment.run import DEFAULT_MAX_WORKERS, MAX_PARALLEL_CASES
from tasks.toaster_v2.alignment.screen import clip_metrics, reject_reasons
from tasks.toaster_v2.catalog import get_task
from tasks.toaster_v2.ids import LAYOUT_IDS
from tasks.toaster_v2.replay.compose import stitch_clip, stitch_episode
from tasks.toaster_v2.replay.segments import Segment, primitive_key, walk_spec

STITCH_TASKS = ("task3", "task4")


@dataclass(frozen=True)
class StitchPlan:
    layout_id: int
    task_id: str
    segments: tuple[Segment, ...]

    @property
    def episode(self) -> int:
        return stitch_episode(self.segments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "task_id": self.task_id,
            "episode": self.episode,
            "source": "stitched",
            "sources": [
                {
                    "source_task": segment.source_task,
                    "episode": segment.episode,
                    "step_index": segment.step_index,
                    "primitive": segment.primitive,
                    "first_frame": segment.first_frame,
                    "last_frame": segment.last_frame,
                }
                for segment in self.segments
            ],
        }


def _identity(segments: Sequence[Segment]) -> bool:
    keys = {(s.layout_id, s.source_task, s.episode) for s in segments}
    return len(keys) == 1


def iter_same_task_plans(
    index: SegmentIndex,
    *,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    per_cell: int | None = None,
    limit: int | None = None,
) -> tuple[StitchPlan, ...]:
    """Cartesian same-task swaps, excluding the original mother clip."""

    selected_tasks = tuple(task_ids) if task_ids else STITCH_TASKS
    selected_layouts = tuple(layout_ids) if layout_ids else LAYOUT_IDS
    if per_cell is not None and per_cell < 1:
        raise ValueError("per_cell must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    plans: list[StitchPlan] = []
    for layout_id in selected_layouts:
        for task_id in selected_tasks:
            spec = get_task(task_id)
            if len(spec.steps) < 2:
                continue
            pools = []
            empty = False
            for _index, step, pre, _post in walk_spec(spec):
                found = index.find(
                    layout_id,
                    primitive_key(step),
                    pre,
                    clean=True,
                    source_task=task_id,
                )
                if not found:
                    empty = True
                    break
                pools.append(found)
            if empty:
                continue
            combos = [
                combo
                for combo in product(*pools)
                if not _identity(combo)
            ]
            combos.sort(key=lambda combo: tuple(segment.episode for segment in combo))
            if per_cell is not None:
                combos = combos[:per_cell]
            for combo in combos:
                plans.append(
                    StitchPlan(
                        layout_id=layout_id,
                        task_id=task_id,
                        segments=tuple(combo),
                    )
                )
    plans.sort(
        key=lambda plan: (
            plan.layout_id,
            plan.task_id,
            tuple(segment.episode for segment in plan.segments),
        )
    )
    if limit is not None:
        plans = plans[:limit]
    return tuple(plans)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _probe_plan(
    plan: Mapping[str, Any],
    video_dir: str | None,
) -> dict[str, Any]:
    from tasks.toaster_v2.expert.probe import run_task_probe
    from tasks.toaster_v2.replay.clips import clip_for_episode

    segments = tuple(Segment.from_dict(row) for row in plan["segments"])
    clips = tuple(
        clip_for_episode(segment.layout_id, segment.source_task, segment.episode)
        for segment in segments
    )
    stitched = stitch_clip(segments, clips, task_id=str(plan["task_id"]))
    output = None
    if video_dir is not None:
        output = (
            Path(video_dir)
            / f"layout{plan['layout_id']}_{plan['task_id']}_ep{stitched.episode:06d}.mp4"
        )
    result = run_task_probe(
        str(plan["task_id"]),
        layout_id=int(plan["layout_id"]),
        clip=stitched,
        output_path=output,
        save_individual_views=False,
    )
    result["source"] = "stitched"
    result["episode"] = stitched.episode
    result["sources"] = list(plan["sources"])
    success = bool(result.get("success") is True)
    metrics = clip_metrics((result.get("replay") or {}).get("diagnostics") or {})
    reasons = reject_reasons(metrics) if success else ()
    result["metrics"] = metrics
    result["reasons"] = list(reasons)
    result["accepted"] = success and not reasons
    return result


def _plan_payload(plan: StitchPlan) -> dict[str, Any]:
    payload = plan.to_dict()
    payload["segments"] = [segment.to_dict() for segment in plan.segments]
    return payload


def _summarize_cells(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cells: dict[tuple[int, str], dict[str, Any]] = {}
    for case in cases:
        key = (int(case["layout_id"]), str(case["task_id"]))
        row = cells.setdefault(
            key,
            {
                "layout_id": key[0],
                "task_id": key[1],
                "planned": 0,
                "passed": 0,
                "failed": 0,
                "accepted": 0,
                "rejected": 0,
            },
        )
        row["planned"] += 1
        if case.get("success"):
            row["passed"] += 1
            if case.get("accepted"):
                row["accepted"] += 1
            else:
                row["rejected"] += 1
        else:
            row["failed"] += 1
    return [cells[key] for key in sorted(cells)]


def run_stitch(
    segments_path: Path,
    *,
    output_dir: Path | None = None,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = False,
    per_cell: int | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Enumerate same-task swaps and optionally replay them."""

    index = load_index(segments_path)
    plans = iter_same_task_plans(
        index,
        task_ids=task_ids,
        layout_ids=layout_ids,
        per_cell=per_cell,
        limit=limit,
    )
    previews = [
        index.compose_preview(layout_id, task_id, same_task=True)
        for layout_id in (layout_ids or LAYOUT_IDS)
        for task_id in (task_ids or STITCH_TASKS)
        if len(get_task(task_id).steps) >= 2
    ]
    if output_dir is None:
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/tasks/toaster_v2") / f"{stamp}_task34_stitch"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_rows = [_plan_payload(plan) for plan in plans]
    _write_jsonl(output_dir / "plans.jsonl", plan_rows)
    report: dict[str, Any] = {
        "task_name": "toaster_v2",
        "phase": "same_task_stitch",
        "source": "stitched",
        "segments_path": str(Path(segments_path).resolve()),
        "output_dir": str(output_dir.resolve()),
        "tasks": list(task_ids or STITCH_TASKS),
        "layouts": list(layout_ids or LAYOUT_IDS),
        "planned": len(plans),
        "same_task_preview": previews,
        "dry_run": dry_run,
    }
    if dry_run or not plans:
        report["passed"] = 0
        report["failed"] = 0
        report["accepted"] = 0
        report["rejected"] = 0
        report["cells"] = []
        report["cases"] = []
        _write_json(output_dir / "summary.json", report)
        return report

    video_dir = (output_dir / "videos") if record_video else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(max_workers), MAX_PARALLEL_CASES, len(plans)))
    results: dict[tuple[int, str, int], dict[str, Any]] = {}
    video_dir_s = str(video_dir) if video_dir is not None else None
    if workers == 1:
        for plan in plans:
            results[(plan.layout_id, plan.task_id, plan.episode)] = _probe_plan(
                _plan_payload(plan), video_dir_s
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_probe_plan, _plan_payload(plan), video_dir_s): plan
                for plan in plans
            }
            for future in as_completed(futures):
                plan = futures[future]
                key = (plan.layout_id, plan.task_id, plan.episode)
                try:
                    results[key] = future.result()
                except Exception as error:
                    results[key] = {
                        "success": False,
                        "task_id": plan.task_id,
                        "layout_id": plan.layout_id,
                        "episode": plan.episode,
                        "source": "stitched",
                        "sources": plan.to_dict()["sources"],
                        "error": f"{type(error).__name__}: {error}",
                        "accepted": False,
                        "reasons": [],
                    }

    cases = []
    for plan in plans:
        row = results[(plan.layout_id, plan.task_id, plan.episode)]
        cases.append(
            {
                "layout_id": plan.layout_id,
                "task_id": plan.task_id,
                "episode": plan.episode,
                "success": bool(row.get("success") is True),
                "accepted": bool(row.get("accepted") is True),
                "reasons": list(row.get("reasons") or []),
                "source": "stitched",
                "sources": list(row.get("sources") or plan.to_dict()["sources"]),
                "result": row,
            }
        )
    passed = sum(int(case["success"]) for case in cases)
    accepted = sum(int(case["accepted"]) for case in cases)
    report.update(
        {
            "passed": passed,
            "failed": len(cases) - passed,
            "accepted": accepted,
            "rejected": passed - accepted,
            "cells": _summarize_cells(cases),
            "cases": cases,
        }
    )
    _write_json(output_dir / "summary.json", report)
    return report


__all__ = [
    "STITCH_TASKS",
    "StitchPlan",
    "iter_same_task_plans",
    "run_stitch",
]
