"""Segment stitch: contact replay, joint-space bridge.

Multi-step tasks draw usable segments by (layout, primitive, pre-state).
Cross-task borrowing is allowed, and ``relaxed`` narrows the pre-state
match to the mechanisms each primitive actually touches.  Identity
combinations (every segment from the same mother clip) are skipped.
One-step tasks can promote a foreign segment as a whole episode.
Completeness is the collection gate; 3.7 is re-measured as detection only.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby, pairwise, product
from pathlib import Path
from typing import Any, Mapping, Sequence

from tasks.toaster_v2.alignment.inventory import SegmentIndex, load_index
from tasks.toaster_v2.alignment.run import DEFAULT_MAX_WORKERS, MAX_PARALLEL_CASES
from tasks.toaster_v2.alignment.screen import clip_metrics, reject_reasons
from tasks.toaster_v2.catalog import get_task, is_covered
from tasks.toaster_v2.ids import LAYOUT_IDS, REAL_DATASET_QUOTA
from tasks.toaster_v2.replay.compose import (
    BRIDGE_DIRECT,
    BRIDGE_MODES,
    stitch_clip,
    stitch_episode,
)
from tasks.toaster_v2.replay.segments import Segment, primitive_key, walk_spec

STITCH_TASKS = ("task3", "task4", "task5", "task6")
PROMOTE_TASKS = ("task0", "task1", "task2", "task7", "task8", "task9")
DEFAULT_CROSS_TASK_PER_CELL = 32


@dataclass(frozen=True)
class StitchPlan:
    layout_id: int
    task_id: str
    segments: tuple[Segment, ...]
    bridge: str = BRIDGE_DIRECT

    @property
    def episode(self) -> int:
        return stitch_episode(self.segments, bridge=self.bridge)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "task_id": self.task_id,
            "episode": self.episode,
            "source": "stitched",
            "bridge": self.bridge,
            "sources": [
                {
                    "source_task": segment.source_task,
                    "episode": segment.episode,
                    "step_index": segment.step_index,
                    "primitive": segment.primitive,
                    "first_frame": segment.first_frame,
                    "last_frame": segment.last_frame,
                    "bridge": self.bridge,
                }
                for segment in self.segments
            ],
        }


def _identity(segments: Sequence[Segment]) -> bool:
    keys = {(s.layout_id, s.source_task, s.episode) for s in segments}
    return len(keys) == 1


def _has_linked_pair(segments: Sequence[Segment]) -> bool:
    return any(
        previous.source_task == current.source_task
        and previous.episode == current.episode
        and current.step_index == previous.step_index + 1
        for previous, current in pairwise(segments)
    )


def _combo_rank(combo: Sequence[Segment]) -> tuple:
    dirty = sum(int(not segment.clean) for segment in combo)
    return (
        dirty,
        tuple(
            (segment.source_task, segment.episode, segment.step_index)
            for segment in combo
        ),
    )


def _step_ids(combo: Sequence[Segment]) -> tuple[tuple[int, str, int, int], ...]:
    return tuple(
        (position, segment.source_task, segment.episode, segment.step_index)
        for position, segment in enumerate(combo)
    )


def _capped(
    combos: Sequence[Sequence[Segment]], cap: int | None
) -> list[tuple[Segment, ...]]:
    """Spend the cap across donors instead of on one mother's whole block.

    ``_combo_rank`` orders by episode id once the dirty count ties, so a cell
    with thousands of clean combinations used to spend its entire cap on the
    lowest numbered first segment.  Within one dirty tier this takes the
    combination whose per-step donors have been used least, the same
    provenance measure the collection planner applies when it fills a cell.
    """

    ranked = sorted(combos, key=_combo_rank)
    if cap is None:
        return [tuple(combo) for combo in ranked]
    steps: Counter = Counter()
    mothers: Counter = Counter()
    out: list[tuple[Segment, ...]] = []
    for _dirty, tier in groupby(ranked, key=lambda combo: _combo_rank(combo)[0]):
        pending = [(tuple(combo), _step_ids(combo)) for combo in tier]
        while pending and len(out) < cap:
            def spread(item: tuple) -> tuple:
                _combo, ids = item
                reuse = [steps[key] for key in ids]
                return (
                    sum(count > 0 for count in reuse),
                    tuple(sorted(reuse, reverse=True)),
                    sum(mothers[(key[1], key[2])] for key in ids),
                    tuple(key[1:] for key in ids),
                )

            index = min(range(len(pending)), key=lambda i: spread(pending[i]))
            combo, ids = pending.pop(index)
            out.append(combo)
            steps.update(ids)
            mothers.update({(key[1], key[2]) for key in ids})
        if len(out) >= cap:
            break
    return out


def iter_stitch_plans(
    index: SegmentIndex,
    *,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    per_cell: int | None = None,
    limit: int | None = None,
    same_task: bool = False,
    require_foreign: bool = False,
    bridge: str = BRIDGE_DIRECT,
    linked_only: bool = False,
    relaxed: bool = False,
) -> tuple[StitchPlan, ...]:
    """Cartesian swaps for multi-step tasks, excluding the original mother clip."""

    selected_tasks = tuple(task_ids) if task_ids is not None else STITCH_TASKS
    selected_layouts = tuple(layout_ids) if layout_ids is not None else LAYOUT_IDS
    if per_cell is not None and per_cell < 1:
        raise ValueError("per_cell must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if bridge not in BRIDGE_MODES:
        raise ValueError(f"unknown stitch bridge {bridge!r}")
    cap = per_cell
    if cap is None and not same_task:
        cap = DEFAULT_CROSS_TASK_PER_CELL
    plans: list[StitchPlan] = []
    for layout_id in selected_layouts:
        for task_id in selected_tasks:
            if task_id not in REAL_DATASET_QUOTA.get(layout_id, {}):
                continue
            spec = get_task(task_id)
            if len(spec.steps) < 2:
                continue
            pools = []
            empty = False
            source = task_id if same_task else None
            for _index, step, pre, _post in walk_spec(spec, layout_id):
                found = index.find(
                    layout_id,
                    primitive_key(step),
                    pre,
                    source_task=source,
                    relaxed=relaxed,
                )
                if not found:
                    empty = True
                    break
                pools.append(found)
            if empty:
                continue
            combos = []
            for combo in product(*pools):
                if _identity(combo):
                    continue
                if require_foreign and all(
                    segment.source_task == task_id for segment in combo
                ):
                    continue
                if linked_only and not _has_linked_pair(combo):
                    continue
                combos.append(combo)
            for combo in _capped(combos, cap):
                plans.append(
                    StitchPlan(
                        layout_id=layout_id,
                        task_id=task_id,
                        segments=tuple(combo),
                        bridge=bridge,
                    )
                )
    plans.sort(
        key=lambda plan: (
            plan.layout_id,
            plan.task_id,
            tuple(
                (segment.source_task, segment.episode, segment.step_index)
                for segment in plan.segments
            ),
        )
    )
    if limit is not None:
        plans = plans[:limit]
    return tuple(plans)


def iter_same_task_plans(
    index: SegmentIndex,
    *,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    per_cell: int | None = None,
    limit: int | None = None,
    bridge: str = BRIDGE_DIRECT,
    linked_only: bool = False,
    relaxed: bool = False,
) -> tuple[StitchPlan, ...]:
    """Cartesian same-task swaps, excluding the original mother clip."""

    return iter_stitch_plans(
        index,
        task_ids=task_ids,
        layout_ids=layout_ids,
        per_cell=per_cell,
        limit=limit,
        same_task=True,
        bridge=bridge,
        linked_only=linked_only,
        relaxed=relaxed,
    )


def iter_promotion_plans(
    index: SegmentIndex,
    *,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    per_cell: int | None = None,
    limit: int | None = None,
    bridge: str = BRIDGE_DIRECT,
    relaxed: bool = False,
) -> tuple[StitchPlan, ...]:
    """Replay a foreign one-step segment as a complete target task."""

    selected_tasks = tuple(task_ids) if task_ids is not None else PROMOTE_TASKS
    selected_layouts = tuple(layout_ids) if layout_ids is not None else LAYOUT_IDS
    if per_cell is not None and per_cell < 1:
        raise ValueError("per_cell must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if bridge not in BRIDGE_MODES:
        raise ValueError(f"unknown stitch bridge {bridge!r}")
    cap = DEFAULT_CROSS_TASK_PER_CELL if per_cell is None else per_cell
    plans: list[StitchPlan] = []
    for layout_id in selected_layouts:
        for task_id in selected_tasks:
            if task_id not in REAL_DATASET_QUOTA.get(layout_id, {}):
                continue
            spec = get_task(task_id)
            if len(spec.steps) != 1:
                continue
            step, pre = spec.steps[0], walk_spec(spec, layout_id)[0][2]
            found = [
                segment
                for segment in index.find(
                    layout_id, primitive_key(step), pre, relaxed=relaxed
                )
                if segment.source_task != task_id
            ]
            found.sort(key=lambda segment: _combo_rank((segment,)))
            for segment in found[:cap]:
                plans.append(
                    StitchPlan(
                        layout_id=layout_id,
                        task_id=task_id,
                        segments=(segment,),
                        bridge=bridge,
                    )
                )
    plans.sort(
        key=lambda plan: (
            plan.layout_id,
            plan.task_id,
            plan.segments[0].source_task,
            plan.segments[0].episode,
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
    variant_dir: str | None = None,
) -> dict[str, Any]:
    from tasks.toaster_v2.alignment.run import _activate_variant_dir
    from tasks.toaster_v2.expert.probe import run_task_probe
    from tasks.toaster_v2.replay.clips import clip_for_episode

    if variant_dir is not None:
        _activate_variant_dir(variant_dir)
    segments = tuple(Segment.from_dict(row) for row in plan["segments"])
    clips = tuple(
        clip_for_episode(segment.layout_id, segment.source_task, segment.episode)
        for segment in segments
    )
    try:
        stitched = stitch_clip(
            segments,
            clips,
            task_id=str(plan["task_id"]),
            bridge=str(plan.get("bridge", BRIDGE_DIRECT)),
        )
    except ValueError as error:
        return {
            "success": False,
            "accepted": False,
            "clean": False,
            "layout_id": int(plan["layout_id"]),
            "task_id": str(plan["task_id"]),
            "episode": int(plan["episode"]),
            "source": "stitched",
            "sources": list(plan["sources"]),
            "error": f"ValueError: {error}",
            "reasons": [],
        }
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
    result["clean"] = success and not reasons
    result["accepted"] = success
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
                "clean": 0,
                "rejected": 0,
            },
        )
        row["planned"] += 1
        if case.get("success"):
            row["passed"] += 1
            row["accepted"] += 1
            if case.get("clean"):
                row["clean"] += 1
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
    variant_dir: Path | str | None = None,
    same_task: bool = False,
    promote: bool = True,
    require_foreign: bool = False,
    bridge: str = BRIDGE_DIRECT,
    linked_only: bool = False,
    relaxed: bool = False,
) -> dict[str, Any]:
    """Enumerate segment swaps / promotions and optionally replay them."""

    from tasks.toaster_v2.alignment.run import _activate_variant_dir

    if variant_dir is not None:
        _activate_variant_dir(variant_dir)
    index = load_index(segments_path)
    selected_tasks = tuple(task_ids) if task_ids is not None else tuple(STITCH_TASKS)
    multi = tuple(task for task in selected_tasks if len(get_task(task).steps) >= 2)
    single = tuple(task for task in selected_tasks if len(get_task(task).steps) == 1)
    plans = list(
        iter_stitch_plans(
            index,
            task_ids=multi,
            layout_ids=layout_ids,
            per_cell=per_cell,
            same_task=same_task,
            require_foreign=require_foreign,
            bridge=bridge,
            linked_only=linked_only,
            relaxed=relaxed,
        )
    )
    if promote:
        promo_tasks = single if task_ids is not None else PROMOTE_TASKS
        plans.extend(
            iter_promotion_plans(
                index,
                task_ids=promo_tasks,
                layout_ids=layout_ids,
                per_cell=per_cell,
                bridge=bridge,
                relaxed=relaxed,
            )
        )
    if limit is not None:
        plans = plans[:limit]
    plans = sorted(
        plans,
        key=lambda plan: (
            plan.layout_id,
            plan.task_id,
            tuple(
                (segment.source_task, segment.episode, segment.step_index)
                for segment in plan.segments
            ),
        ),
    )
    previews = [
        index.compose_preview(
            layout_id, task_id, same_task=same_task, relaxed=relaxed
        )
        for layout_id in (layout_ids or LAYOUT_IDS)
        for task_id in (multi or selected_tasks)
        # An uncovered cell has no quota and no placement to walk.
        if is_covered(layout_id, task_id) and len(get_task(task_id).steps) >= 2
    ]
    if output_dir is None:
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/tasks/toaster_v2") / f"{stamp}_stitch"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_rows = [_plan_payload(plan) for plan in plans]
    _write_jsonl(output_dir / "plans.jsonl", plan_rows)
    report: dict[str, Any] = {
        "task_name": "toaster_v2",
        "phase": "segment_stitch",
        "source": "stitched",
        "segments_path": str(Path(segments_path).resolve()),
        "output_dir": str(output_dir.resolve()),
        "tasks": list(selected_tasks if task_ids is not None else (*STITCH_TASKS, *PROMOTE_TASKS)),
        "layouts": list(layout_ids or LAYOUT_IDS),
        "planned": len(plans),
        "same_task": same_task,
        "promote": promote,
        "require_foreign": require_foreign,
        "bridge": bridge,
        "linked_only": linked_only,
        "relaxed": relaxed,
        "variant_dir": (
            str(Path(variant_dir).resolve()) if variant_dir is not None else None
        ),
        "compose_preview": previews,
        "dry_run": dry_run,
    }
    if dry_run or not plans:
        report["passed"] = 0
        report["failed"] = 0
        report["accepted"] = 0
        report["clean"] = 0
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
    variant_dir_s = None if variant_dir is None else str(Path(variant_dir).resolve())
    if workers == 1:
        for plan in plans:
            results[(plan.layout_id, plan.task_id, plan.episode)] = _probe_plan(
                _plan_payload(plan), video_dir_s, variant_dir_s
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _probe_plan, _plan_payload(plan), video_dir_s, variant_dir_s
                ): plan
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
                        "clean": False,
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
                "clean": bool(row.get("clean") is True),
                "reasons": list(row.get("reasons") or []),
                "source": "stitched",
                "sources": list(row.get("sources") or plan.to_dict()["sources"]),
                "result": row,
            }
        )
    passed = sum(int(case["success"]) for case in cases)
    accepted = sum(int(case["accepted"]) for case in cases)
    clean = sum(int(case["clean"]) for case in cases)
    report.update(
        {
            "passed": passed,
            "failed": len(cases) - passed,
            "accepted": accepted,
            "clean": clean,
            "rejected": passed - clean,
            "cells": _summarize_cells(cases),
            "cases": cases,
        }
    )
    _write_json(output_dir / "summary.json", report)
    return report


__all__ = [
    "DEFAULT_CROSS_TASK_PER_CELL",
    "PROMOTE_TASKS",
    "STITCH_TASKS",
    "StitchPlan",
    "iter_promotion_plans",
    "iter_same_task_plans",
    "iter_stitch_plans",
    "run_stitch",
]
