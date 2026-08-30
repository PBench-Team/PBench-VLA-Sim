"""Staged search: one table height, then per-layout scene XY, then bread.

Scene parameters are scored on button, slider, and placement.  A missed grasp
moves the seated slice, not the toaster or the box.  Actions stay untouched.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from tasks.toaster_v2.alignment.run import iter_alignment_jobs
from tasks.toaster_v2.ids import LAYOUT_IDS, TRAJECTORY_SAMPLE_COUNT
from tasks.toaster_v3.bread import BREAD_AXES, BreadShift
from tasks.toaster_v3.evaluate import DEFAULT_MAX_WORKERS, run_eval
from tasks.toaster_v3.groups import (
    PLACE_TASK_IDS,
    SCENE_TASK_IDS,
    TRANSFER_TASK_IDS,
    place_task_ids_for_layout,
    scene_task_ids_for_layout,
    transfer_task_ids_for_layout,
)
from tasks.toaster_v3.layout import SHARED_TABLE_Z_M, layout_bread, layout_shift
from tasks.toaster_v3.pose import (
    CONTAINER_AXES,
    TABLE_Z_CANDIDATES_M,
    TOASTER_AXES,
    PoseShift,
)

SEARCH_STEPS_M = (-0.008, -0.004, -0.002, -0.001, 0.001, 0.002, 0.004, 0.008)
MAX_ROUNDS = 2


def _pose_magnitude_m(pose: PoseShift) -> float:
    parts = (
        pose.toaster_xy_m[0],
        pose.toaster_xy_m[1],
        pose.container_xy_m[0],
        pose.container_xy_m[1],
        pose.table_z_m,
    )
    return float(sum(value * value for value in parts) ** 0.5)


def _bread_magnitude_m(bread: BreadShift) -> float:
    parts = (
        bread.slot_along_m,
        bread.slot_across_m,
        bread.container_along_m,
        bread.container_across_m,
    )
    return float(sum(value * value for value in parts) ** 0.5)


def _group_passed(report: dict[str, Any]) -> dict[str, int]:
    scene = place = transfer = 0
    for case in report.get("cases", ()):
        if not case.get("success"):
            continue
        task_id = case["task_id"]
        if task_id in SCENE_TASK_IDS:
            scene += 1
        if task_id in PLACE_TASK_IDS:
            place += 1
        if task_id in TRANSFER_TASK_IDS:
            transfer += 1
    return {
        "scene": scene,
        "place": place,
        "transfer": transfer,
        "passed": int(report["passed"]),
        "failed": int(report["failed"]),
        "case_count": int(report["case_count"]),
    }


def _scene_score(report: dict[str, Any], pose: PoseShift) -> tuple[int, int, int, float]:
    groups = _group_passed(report)
    return (
        groups["scene"],
        groups["place"],
        groups["passed"],
        -_pose_magnitude_m(pose),
    )


def _pass_score(report: dict[str, Any], magnitude_m: float) -> tuple[int, float]:
    return (int(report["passed"]), -magnitude_m)


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    return _group_passed(report)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _evaluate(
    output_dir: Path,
    tag: str,
    *,
    layout_ids: Sequence[int] | None,
    task_ids: Sequence[str] | None,
    poses: dict[int, PoseShift] | None,
    pose: PoseShift | None,
    breads: dict[int, BreadShift] | None,
    bread: BreadShift | None,
    scope: str,
    trajectories: int,
    max_workers: int,
    record_video: bool,
    cache: dict[tuple[Any, ...], dict[str, Any]],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    pose_key = ()
    if poses is not None:
        pose_key = tuple(
            (
                layout_id,
                item.toaster_xy_m,
                item.container_xy_m,
                item.table_z_m,
            )
            for layout_id, item in sorted(poses.items())
        )
    elif pose is not None:
        pose_key = (
            pose.toaster_xy_m,
            pose.container_xy_m,
            pose.table_z_m,
        )
    bread_key = ()
    if breads is not None:
        bread_key = tuple(
            (
                layout_id,
                item.slot_along_m,
                item.container_along_m,
                item.slot_across_m,
                item.container_across_m,
            )
            for layout_id, item in sorted(breads.items())
        )
    elif bread is not None:
        bread_key = (
            bread.slot_along_m,
            bread.container_along_m,
            bread.slot_across_m,
            bread.container_across_m,
        )
    key = (
        tuple(layout_ids) if layout_ids is not None else None,
        tuple(task_ids) if task_ids is not None else None,
        pose_key,
        bread_key,
    )
    if key in cache:
        report = dict(cache[key])
        report["cached"] = True
        history.append({"tag": tag, "cached": True, **_summary(report)})
        return report
    report = run_eval(
        output_dir / tag,
        policy="furniture",
        scope=scope,
        trajectories=trajectories,
        task_ids=task_ids,
        layout_ids=layout_ids,
        pose=pose,
        poses=poses,
        bread=bread,
        breads=breads,
        max_workers=max_workers,
        record_video=record_video,
    )
    cache[key] = report
    history.append({"tag": tag, **_summary(report)})
    return report


def search_shared_table_z(
    *,
    seeds: dict[int, PoseShift],
    breads: dict[int, BreadShift],
    scope: str,
    trajectories: int,
    max_workers: int,
    record_video: bool,
    output_dir: Path,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    """Pick one table height using button, slider, then placement, then all 82."""

    history: list[dict[str, Any]] = []
    best_z = 0.0
    best_report: dict[str, Any] | None = None
    best_score: tuple[int, int, int, float] | None = None
    rows = []
    for table_z_m in TABLE_Z_CANDIDATES_M:
        poses = {
            layout_id: seed.with_table_z(table_z_m) for layout_id, seed in seeds.items()
        }
        tag = f"z_{int(round(table_z_m * 1000.0))}mm"
        dummy = PoseShift(table_z_m=table_z_m)
        report = _evaluate(
            output_dir,
            tag,
            layout_ids=tuple(seeds),
            task_ids=None,
            poses=poses,
            pose=None,
            breads=breads,
            bread=None,
            scope=scope,
            trajectories=trajectories,
            max_workers=max_workers,
            record_video=record_video,
            cache=cache,
            history=history,
        )
        score = _scene_score(report, dummy)
        rows.append(
            {
                "table_z_mm": round(table_z_m * 1000.0, 2),
                "score": list(score),
                **_summary(report),
                "tag": tag,
            }
        )
        if best_score is None or score > best_score:
            best_z, best_report, best_score = table_z_m, report, score
    assert best_report is not None and best_score is not None
    result = {
        "phase": "shared_table_z",
        "table_z_mm": round(best_z * 1000.0, 2),
        "candidates": rows,
        "best": _summary(best_report),
        "history": history,
    }
    _write_json(output_dir / "summary.json", result)
    return result


def _descend_pose(
    layout_id: int,
    *,
    seed: PoseShift,
    bread: BreadShift,
    axes: Sequence[str],
    task_ids: Sequence[str],
    scope: str,
    trajectories: int,
    max_workers: int,
    record_video: bool,
    output_dir: Path,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    history: list[dict[str, Any]] = []
    current = seed.clamped().rounded()

    def evaluate(pose: PoseShift, tag: str) -> dict[str, Any]:
        report = _evaluate(
            output_dir,
            tag,
            layout_ids=(layout_id,),
            task_ids=task_ids,
            poses=None,
            pose=pose,
            breads=None,
            bread=bread,
            scope=scope,
            trajectories=trajectories,
            max_workers=max_workers,
            record_video=record_video,
            cache=cache,
            history=history,
        )
        history[-1]["pose"] = pose.to_dict()
        history[-1]["bread"] = bread.to_dict()
        return report

    best_report = evaluate(current, "seed")
    best_score = _pass_score(best_report, _pose_magnitude_m(current))
    round_index = 0
    while round_index < MAX_ROUNDS:
        round_index += 1
        improved = False
        for axis in axes:
            axis_best = current
            axis_score = best_score
            for step in SEARCH_STEPS_M:
                candidate = current.shifted(axis, step)
                if candidate == current:
                    continue
                tag = f"r{round_index}_{axis}_{int(round(step * 1000.0))}mm"
                report = evaluate(candidate, tag)
                score = _pass_score(report, _pose_magnitude_m(candidate))
                if score > axis_score:
                    axis_best, axis_score = candidate, score
            if axis_score > best_score:
                current, best_score = axis_best, axis_score
                improved = True
        if not improved:
            break
    final = evaluate(current, "final")
    return {
        "layout_id": layout_id,
        "task_ids": list(task_ids),
        "axes": list(axes),
        "seed": seed.to_dict(),
        "best_pose": current.to_dict(),
        "best_bread": bread.to_dict(),
        "best_passed": final["passed"],
        "best_failed": final["failed"],
        "evaluations": len(history),
        "history": history,
    }


def _descend_bread(
    layout_id: int,
    *,
    pose: PoseShift,
    seed: BreadShift,
    task_ids: Sequence[str],
    scope: str,
    trajectories: int,
    max_workers: int,
    record_video: bool,
    output_dir: Path,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    history: list[dict[str, Any]] = []
    current = seed.clamped().rounded()

    def evaluate(bread: BreadShift, tag: str) -> dict[str, Any]:
        report = _evaluate(
            output_dir,
            tag,
            layout_ids=(layout_id,),
            task_ids=task_ids,
            poses=None,
            pose=pose,
            breads=None,
            bread=bread,
            scope=scope,
            trajectories=trajectories,
            max_workers=max_workers,
            record_video=record_video,
            cache=cache,
            history=history,
        )
        history[-1]["pose"] = pose.to_dict()
        history[-1]["bread"] = bread.to_dict()
        return report

    best_report = evaluate(current, "seed")
    best_score = _pass_score(best_report, _bread_magnitude_m(current))
    round_index = 0
    while round_index < MAX_ROUNDS:
        round_index += 1
        improved = False
        for axis in BREAD_AXES:
            axis_best = current
            axis_score = best_score
            for step in SEARCH_STEPS_M:
                candidate = current.shifted(axis, step)
                if candidate == current:
                    continue
                tag = f"r{round_index}_{axis}_{int(round(step * 1000.0))}mm"
                report = evaluate(candidate, tag)
                score = _pass_score(report, _bread_magnitude_m(candidate))
                if score > axis_score:
                    axis_best, axis_score = candidate, score
            if axis_score > best_score:
                current, best_score = axis_best, axis_score
                improved = True
        if not improved:
            break
    final = evaluate(current, "final")
    return {
        "layout_id": layout_id,
        "task_ids": list(task_ids),
        "axes": list(BREAD_AXES),
        "seed": seed.to_dict(),
        "best_pose": pose.to_dict(),
        "best_bread": current.to_dict(),
        "best_passed": final["passed"],
        "best_failed": final["failed"],
        "evaluations": len(history),
        "history": history,
    }


def search_layout(
    layout_id: int,
    *,
    seed: PoseShift | None = None,
    bread: BreadShift | None = None,
    table_z_m: float | None = None,
    search_bread: bool = True,
    scope: str = "covered",
    trajectories: int | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Toaster XY from button/slider, bread from grasp, container XY from place."""

    if trajectories is None:
        trajectories = TRAJECTORY_SAMPLE_COUNT if scope == "covered" else 1
    jobs = iter_alignment_jobs(
        scope=scope, trajectories=trajectories, layout_ids=(layout_id,)
    )
    if not jobs:
        raise ValueError(f"no alignment jobs for layout {layout_id}")
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        output_dir = (
            Path("artifacts/tasks/toaster_v3")
            / f"{stamp}_search_layout{layout_id}_{scope}"
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    pose = (seed or layout_shift(layout_id)).clamped().rounded()
    if table_z_m is not None:
        pose = pose.with_table_z(table_z_m)
    bread_shift = (bread or layout_bread(layout_id)).clamped().rounded()

    toaster = _descend_pose(
        layout_id,
        seed=pose,
        bread=bread_shift,
        axes=TOASTER_AXES,
        task_ids=scene_task_ids_for_layout(layout_id),
        scope=scope,
        trajectories=trajectories,
        max_workers=max_workers,
        record_video=record_video,
        output_dir=output_dir / "toaster",
        cache=cache,
    )
    pose = PoseShift.from_dict(toaster["best_pose"])
    bread_row: dict[str, Any] | None = None
    if search_bread:
        bread_row = _descend_bread(
            layout_id,
            pose=pose,
            seed=bread_shift,
            task_ids=transfer_task_ids_for_layout(layout_id),
            scope=scope,
            trajectories=trajectories,
            max_workers=max_workers,
            record_video=record_video,
            output_dir=output_dir / "bread",
            cache=cache,
        )
        bread_shift = BreadShift.from_dict(bread_row["best_bread"])
    container = _descend_pose(
        layout_id,
        seed=pose,
        bread=bread_shift,
        axes=CONTAINER_AXES,
        task_ids=place_task_ids_for_layout(layout_id),
        scope=scope,
        trajectories=trajectories,
        max_workers=max_workers,
        record_video=record_video,
        output_dir=output_dir / "container",
        cache=cache,
    )
    pose = PoseShift.from_dict(container["best_pose"])
    result = {
        "task_name": "toaster_v3",
        "phase": "layout_scene_search",
        "layout_id": layout_id,
        "scope": scope,
        "trajectories": trajectories,
        "job_count": len(jobs),
        "refine": False,
        "tool_residual": "zero",
        "search_bread": search_bread,
        "best_pose": pose.to_dict(),
        "best_bread": bread_shift.to_dict(),
        "toaster": toaster,
        "bread": bread_row,
        "container": container,
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "summary.json", result)
    return result


def search_all_layouts(
    *,
    scope: str = "covered",
    trajectories: int | None = None,
    layout_ids: Sequence[int] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = False,
    output_dir: Path | None = None,
    skip_table_z: bool = False,
    search_bread: bool = True,
) -> dict[str, Any]:
    selected = tuple(LAYOUT_IDS if layout_ids is None else layout_ids)
    if trajectories is None:
        trajectories = TRAJECTORY_SAMPLE_COUNT if scope == "covered" else 1
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        kind = "xy" if skip_table_z else "shared"
        output_dir = Path("artifacts/tasks/toaster_v3") / f"{stamp}_search_{kind}_{scope}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    breads = {layout_id: layout_bread(layout_id) for layout_id in selected}
    table: dict[str, Any]
    if skip_table_z:
        if SHARED_TABLE_Z_M is None:
            raise ValueError("skip_table_z requires SHARED_TABLE_Z_M")
        table_z_m = float(SHARED_TABLE_Z_M)
        seeds = {layout_id: layout_shift(layout_id) for layout_id in selected}
        table = {
            "phase": "shared_table_z_frozen",
            "table_z_mm": round(table_z_m * 1000.0, 2),
            "candidates": [],
            "best": None,
            "history": [],
        }
        (output_dir / "table_z").mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "table_z" / "summary.json", table)
    else:
        seeds = {
            layout_id: layout_shift(layout_id).with_table_z(0.0) for layout_id in selected
        }
        table = search_shared_table_z(
            seeds=seeds,
            breads=breads,
            scope=scope,
            trajectories=trajectories,
            max_workers=max_workers,
            record_video=record_video,
            output_dir=output_dir / "table_z",
            cache=cache,
        )
        table_z_m = float(table["table_z_mm"]) / 1000.0
    layouts = []
    poses: dict[int, PoseShift] = {}
    final_breads: dict[int, BreadShift] = {}
    for layout_id in selected:
        row = search_layout(
            layout_id,
            seed=seeds[layout_id].with_table_z(table_z_m),
            bread=breads[layout_id],
            table_z_m=table_z_m,
            search_bread=search_bread,
            scope=scope,
            trajectories=trajectories,
            max_workers=max_workers,
            record_video=record_video,
            output_dir=output_dir / f"layout{layout_id}",
        )
        layouts.append(row)
        poses[layout_id] = PoseShift.from_dict(row["best_pose"]).with_table_z(table_z_m)
        final_breads[layout_id] = BreadShift.from_dict(row["best_bread"])
    final = run_eval(
        output_dir / "final",
        policy="furniture",
        scope=scope,
        trajectories=trajectories,
        layout_ids=selected,
        poses=poses,
        breads=final_breads,
        max_workers=max_workers,
        record_video=record_video,
    )
    report = {
        "task_name": "toaster_v3",
        "phase": "xy_refine" if skip_table_z else "shared_table_scene_search",
        "scope": scope,
        "trajectories": trajectories,
        "refine": False,
        "tool_residual": "zero",
        "skip_table_z": skip_table_z,
        "search_bread": search_bread,
        "search_steps_mm": [round(step * 1000.0, 2) for step in SEARCH_STEPS_M],
        "shared_table_z_mm": table["table_z_mm"],
        "table_z": table,
        "output_dir": str(output_dir),
        "layouts": layouts,
        "poses": {str(layout_id): pose.to_dict() for layout_id, pose in poses.items()},
        "breads": {
            str(layout_id): item.to_dict() for layout_id, item in final_breads.items()
        },
        "passed": final["passed"],
        "failed": final["failed"],
        "case_count": final["case_count"],
        "groups": _group_passed(final),
        "final": _summary(final),
    }
    _write_json(output_dir / "summary.json", report)
    return report


__all__ = [
    "MAX_ROUNDS",
    "SEARCH_STEPS_M",
    "search_all_layouts",
    "search_layout",
    "search_shared_table_z",
]
