"""Sweep toaster XY (keep-or-lower z) for poses that clear every button+slider clip."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from tasks.toaster_v2.alignment.run import iter_alignment_jobs
from tasks.toaster_v3.bread import BreadShift
from tasks.toaster_v3.evaluate import DEFAULT_MAX_WORKERS, run_probe_jobs
from tasks.toaster_v3.groups import SCENE_TASK_IDS, scene_task_ids_for_layout
from tasks.toaster_v3.pose import PoseShift


def _grid_mm(lo: int, hi: int, step: int) -> tuple[int, ...]:
    if step < 1:
        raise ValueError("step must be positive")
    return tuple(range(lo, hi + 1, step))


def sweep_layout_scene(
    layout_id: int,
    *,
    table_z_m: float = 0.0,
    x_mm: tuple[int, ...] = _grid_mm(-16, 8, 1),
    y_mm: tuple[int, ...] = _grid_mm(-8, 8, 1),
    trajectories: int = 3,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict:
    task_ids = scene_task_ids_for_layout(layout_id)
    jobs = iter_alignment_jobs(
        scope="covered",
        trajectories=trajectories,
        task_ids=task_ids,
        layout_ids=(layout_id,),
    )
    if not jobs:
        raise ValueError(f"no scene jobs for layout {layout_id}")
    bread = BreadShift().to_dict()
    cells: list[tuple[int, int, PoseShift]] = []
    specs = []
    for x_mm_i in x_mm:
        for y_mm_i in y_mm:
            pose = PoseShift(
                toaster_xy_m=(x_mm_i / 1000.0, y_mm_i / 1000.0),
                table_z_m=table_z_m,
            ).clamped().rounded()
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

    ranked = []
    perfect = []
    for cell_id, (x_mm_i, y_mm_i, pose) in enumerate(cells):
        per_task = {
            task_id: {
                "passed": sum(tallies[cell_id][task_id]),
                "total": len(tallies[cell_id][task_id]),
            }
            for task_id in task_ids
        }
        passed = sum(item["passed"] for item in per_task.values())
        total = sum(item["total"] for item in per_task.values())
        button_ids = [tid for tid in ("task0", "task1") if tid in per_task]
        slider_ids = [tid for tid in ("task2", "task7") if tid in per_task]
        buttons_ok = bool(button_ids) and all(
            per_task[tid]["passed"] == per_task[tid]["total"] for tid in button_ids
        )
        sliders_ok = bool(slider_ids) and all(
            per_task[tid]["passed"] == per_task[tid]["total"] for tid in slider_ids
        )
        row = {
            "toaster_xy_mm": [float(x_mm_i), float(y_mm_i)],
            "table_z_mm": round(table_z_m * 1000.0, 2),
            "passed": passed,
            "total": total,
            "buttons_ok": buttons_ok,
            "sliders_ok": sliders_ok,
            "both_ok": bool(buttons_ok and sliders_ok),
            "per_task": per_task,
        }
        ranked.append(row)
        if row["both_ok"]:
            perfect.append(row)
    ranked.sort(key=lambda item: (item["passed"], item["buttons_ok"], item["sliders_ok"]), reverse=True)
    return {
        "layout_id": layout_id,
        "task_ids": list(task_ids),
        "job_count": len(jobs),
        "cell_count": len(cells),
        "table_z_mm": round(table_z_m * 1000.0, 2),
        "x_mm": list(x_mm),
        "y_mm": list(y_mm),
        "perfect_count": len(perfect),
        "perfect": perfect,
        "top": ranked[:20],
        "ranked": ranked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tasks.toaster_v3.scene_candidates")
    parser.add_argument("--layout", type=int, default=1)
    parser.add_argument("--z-mm", type=float, default=0.0)
    parser.add_argument("--x-min", type=int, default=-16)
    parser.add_argument("--x-max", type=int, default=8)
    parser.add_argument("--y-min", type=int, default=-8)
    parser.add_argument("--y-max", type=int, default=8)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = sweep_layout_scene(
        args.layout,
        table_z_m=args.z_mm / 1000.0,
        x_mm=_grid_mm(args.x_min, args.x_max, args.step),
        y_mm=_grid_mm(args.y_min, args.y_max, args.step),
        max_workers=args.max_workers,
    )
    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        args.output = (
            Path("artifacts/tasks/toaster_v3")
            / f"{stamp}_scene_candidates_layout{args.layout}.json"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    slim = dict(report)
    slim.pop("ranked")
    args.output.write_text(
        json.dumps({**slim, "ranked": report["ranked"]}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "perfect_count": report["perfect_count"],
                "top": report["top"][:10],
                "perfect": report["perfect"][:20],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
