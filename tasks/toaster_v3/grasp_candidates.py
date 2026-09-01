"""Sweep furniture XY (keep-or-lower z) for poses that clear transfer clips.

Button/slider search already locked toaster XY for the scene.  Transfer still
fails mostly because the jaws never close on the box, or a slot pick drops
mid-carry.  This sweep holds the other object and the seated slice at the
frozen layout values and scores every clip of task3/4/5/6/8/9.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from tasks.toaster_v2.alignment.run import iter_alignment_jobs
from tasks.toaster_v2.ids import LAYOUT_IDS
from tasks.toaster_v3.bread import BreadShift
from tasks.toaster_v3.evaluate import DEFAULT_MAX_WORKERS, run_probe_jobs
from tasks.toaster_v3.groups import TRANSFER_TASK_IDS, transfer_task_ids_for_layout
from tasks.toaster_v3.layout import layout_bread, layout_shift
from tasks.toaster_v3.pose import PoseShift

BOX_SOURCE_TASK_IDS = ("task3", "task5", "task9")
SLOT_SOURCE_TASK_IDS = ("task4", "task6", "task8")


def _grid_mm(lo: int, hi: int, step: int) -> tuple[int, ...]:
    if step < 1:
        raise ValueError("step must be positive")
    return tuple(range(lo, hi + 1, step))


def _offset_grid_mm(center_mm: float, span_mm: int, step_mm: int) -> tuple[int, ...]:
    center = int(round(center_mm))
    return _grid_mm(center - span_mm, center + span_mm, step_mm)


def _source_ok(per_task: dict[str, dict[str, int]], task_ids: Sequence[str]) -> bool:
    present = [task_id for task_id in task_ids if task_id in per_task]
    if not present:
        return False
    return all(per_task[task_id]["passed"] == per_task[task_id]["total"] for task_id in present)


def _with_xy(seed: PoseShift, target: str, x_m: float, y_m: float) -> PoseShift:
    if target == "toaster":
        return PoseShift(
            toaster_xy_m=(x_m, y_m),
            container_xy_m=seed.container_xy_m,
            table_z_m=seed.table_z_m,
        ).clamped().rounded()
    if target == "container":
        return PoseShift(
            toaster_xy_m=seed.toaster_xy_m,
            container_xy_m=(x_m, y_m),
            table_z_m=seed.table_z_m,
        ).clamped().rounded()
    raise ValueError(f"unknown grasp sweep target {target!r}")


def rank_transfer_cells(
    cells: Sequence[tuple[int, int, PoseShift]],
    task_ids: Sequence[str],
    tallies: dict[int, dict[str, list[bool]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (ranked, perfect) rows.  Perfect means every transfer clip passed."""

    ranked: list[dict[str, Any]] = []
    perfect: list[dict[str, Any]] = []
    for cell_id, (x_mm, y_mm, pose) in enumerate(cells):
        per_task = {
            task_id: {
                "passed": sum(tallies[cell_id][task_id]),
                "total": len(tallies[cell_id][task_id]),
            }
            for task_id in task_ids
        }
        passed = sum(item["passed"] for item in per_task.values())
        total = sum(item["total"] for item in per_task.values())
        box_ok = _source_ok(per_task, BOX_SOURCE_TASK_IDS)
        slot_ok = _source_ok(per_task, SLOT_SOURCE_TASK_IDS)
        row = {
            "xy_mm": [float(x_mm), float(y_mm)],
            "pose": pose.to_dict(),
            "passed": passed,
            "total": total,
            "box_ok": box_ok,
            "slot_ok": slot_ok,
            "both_ok": bool(box_ok and slot_ok) if (box_ok or slot_ok) else passed == total and total > 0,
            "per_task": per_task,
        }
        if row["total"] > 0 and row["passed"] == row["total"]:
            row["both_ok"] = True
            perfect.append(row)
        ranked.append(row)
    ranked.sort(
        key=lambda item: (
            item["passed"],
            item["both_ok"],
            item["box_ok"],
            item["slot_ok"],
        ),
        reverse=True,
    )
    return ranked, perfect


def sweep_layout_grasp(
    layout_id: int,
    *,
    target: str = "container",
    span_mm: int = 12,
    step_mm: int = 2,
    trajectories: int = 3,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict[str, Any]:
    if target not in ("toaster", "container"):
        raise ValueError(f"unknown grasp sweep target {target!r}")
    task_ids = transfer_task_ids_for_layout(layout_id)
    jobs = iter_alignment_jobs(
        scope="covered",
        trajectories=trajectories,
        task_ids=task_ids,
        layout_ids=(layout_id,),
    )
    if not jobs:
        raise ValueError(f"no transfer jobs for layout {layout_id}")
    seed = layout_shift(layout_id)
    bread = layout_bread(layout_id).to_dict()
    center = seed.toaster_xy_m if target == "toaster" else seed.container_xy_m
    x_mm = _offset_grid_mm(center[0] * 1000.0, span_mm, step_mm)
    y_mm = _offset_grid_mm(center[1] * 1000.0, span_mm, step_mm)
    cells: list[tuple[int, int, PoseShift]] = []
    specs: list[tuple[int, int, str, int, dict[str, Any] | None, dict[str, Any] | None]] = []
    for x_mm_i in x_mm:
        for y_mm_i in y_mm:
            pose = _with_xy(seed, target, x_mm_i / 1000.0, y_mm_i / 1000.0)
            cell_id = len(cells)
            cells.append((x_mm_i, y_mm_i, pose))
            payload = pose.to_dict()
            for _, task_id, episode in jobs:
                specs.append(
                    (cell_id, layout_id, task_id, episode, payload, bread)
                )
    tallies: dict[int, dict[str, list[bool]]] = {
        cell_id: {task_id: [] for task_id in task_ids} for cell_id, _ in enumerate(cells)
    }
    for cell_id, result in run_probe_jobs(
        specs, policy="furniture", max_workers=max_workers
    ):
        task_id = str(result.get("task_id") or "")
        if task_id in tallies[cell_id]:
            tallies[cell_id][task_id].append(bool(result.get("success") is True))
    ranked, perfect = rank_transfer_cells(cells, task_ids, tallies)
    return {
        "layout_id": layout_id,
        "target": target,
        "task_ids": list(task_ids),
        "job_count": len(jobs),
        "cell_count": len(cells),
        "seed": seed.to_dict(),
        "bread": bread,
        "x_mm": list(x_mm),
        "y_mm": list(y_mm),
        "span_mm": span_mm,
        "step_mm": step_mm,
        "frozen_passed": next(
            (
                row["passed"]
                for row in ranked
                if row["xy_mm"]
                == [
                    round(center[0] * 1000.0, 2),
                    round(center[1] * 1000.0, 2),
                ]
            ),
            None,
        ),
        "perfect_count": len(perfect),
        "perfect": perfect,
        "top": ranked[:20],
        "ranked": ranked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tasks.toaster_v3.grasp_candidates")
    parser.add_argument("--layout", type=int, action="append", choices=LAYOUT_IDS)
    parser.add_argument(
        "--target",
        choices=("container", "toaster", "both"),
        default="both",
    )
    parser.add_argument("--span", type=int, default=12, help="±mm around the frozen XY")
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    layouts = tuple(args.layout) if args.layout else LAYOUT_IDS
    targets = ("container", "toaster") if args.target == "both" else (args.target,)
    stamp = datetime.now().strftime("%Y%m%d%H%M")
    if args.output is None:
        args.output = (
            Path("artifacts/tasks/toaster_v3")
            / f"{stamp}_grasp_candidates.json"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sweeps = []
    for target in targets:
        for layout_id in layouts:
            report = sweep_layout_grasp(
                layout_id,
                target=target,
                span_mm=args.span,
                step_mm=args.step,
                max_workers=args.max_workers,
            )
            slim = dict(report)
            ranked = slim.pop("ranked")
            sweeps.append({**slim, "ranked": ranked})
            print(
                json.dumps(
                    {
                        "layout_id": layout_id,
                        "target": target,
                        "cell_count": report["cell_count"],
                        "job_count": report["job_count"],
                        "perfect_count": report["perfect_count"],
                        "frozen_passed": report["frozen_passed"],
                        "top": report["top"][:5],
                        "perfect": report["perfect"][:10],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )
    payload = {
        "task_name": "toaster_v3",
        "phase": "grasp_candidates",
        "layouts": list(layouts),
        "targets": list(targets),
        "span_mm": args.span,
        "step_mm": args.step,
        "output": str(args.output),
        "sweeps": sweeps,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "sweep_count": len(sweeps)}))


if __name__ == "__main__":
    main()
