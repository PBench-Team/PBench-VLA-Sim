"""Run alignment jobs on the five frozen layouts."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from tasks.toaster_v2.catalog import baseline_cases, covered_layout_cases
from tasks.toaster_v2.ids import (
    LAYOUT_IDS,
    TASK_IDS,
    TRAJECTORY_SAMPLE_COUNT,
)

DEFAULT_MAX_WORKERS = 10
MAX_PARALLEL_CASES = 24
ALIGN_SCOPES = ("baseline", "covered")


def _json_default(value: Any) -> Any:
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def _selected_cells(
    scope: str,
    task_ids: Sequence[str] | None,
    layout_ids: Sequence[int] | None,
) -> tuple[tuple[int, str], ...]:
    selected_tasks = None if task_ids is None else tuple(task_ids)
    selected_layouts = None if layout_ids is None else tuple(layout_ids)
    if scope == "baseline":
        return baseline_cases(selected_tasks, selected_layouts)
    if scope == "covered":
        return covered_layout_cases(selected_tasks, selected_layouts)
    raise ValueError(f"unknown alignment scope {scope!r}")


def _activate_variant_dir(variant_dir: Path | str | None) -> None:
    from tasks.toaster_v2.replay.clips import VARIANT_DIR_ENV, _clip_variants_cached

    if variant_dir is None:
        os.environ.pop(VARIANT_DIR_ENV, None)
    else:
        os.environ[VARIANT_DIR_ENV] = str(Path(variant_dir).resolve())
    _clip_variants_cached.cache_clear()


def iter_alignment_jobs(
    *,
    scope: str = "baseline",
    trajectories: int = 1,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    variant_dir: Path | str | None = None,
) -> tuple[tuple[int, str, int], ...]:
    """``(layout_id, task_id, episode)`` jobs for one alignment slice."""

    if trajectories < 1:
        raise ValueError("trajectories must be positive")
    from tasks.toaster_v2.replay.clips import sample_cell_clips

    _activate_variant_dir(variant_dir)
    jobs: list[tuple[int, str, int]] = []
    for layout_id, task_id in _selected_cells(scope, task_ids, layout_ids):
        for clip in sample_cell_clips(layout_id, task_id, count=trajectories):
            jobs.append((layout_id, task_id, clip.episode))
    return tuple(jobs)


def describe_alignment_plan(
    *,
    scope: str = "covered",
    trajectories: int = TRAJECTORY_SAMPLE_COUNT,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    variant_dir: Path | str | None = None,
) -> dict[str, Any]:
    """List sampled episodes per cell without running physics."""

    from tasks.toaster_v2.replay.clips import cell_clip_pool, sample_cell_clips

    if trajectories < 1:
        raise ValueError("trajectories must be positive")
    _activate_variant_dir(variant_dir)
    cells = _selected_cells(scope, task_ids, layout_ids)
    rows = []
    job_count = 0
    short_cells = 0
    for layout_id, task_id in cells:
        pool = cell_clip_pool(layout_id, task_id)
        sampled = sample_cell_clips(layout_id, task_id, count=trajectories)
        shortfall = len(sampled) < trajectories
        short_cells += int(shortfall)
        job_count += len(sampled)
        rows.append(
            {
                "layout_id": layout_id,
                "task_id": task_id,
                "pool_size": len(pool),
                "sampled_episodes": [clip.episode for clip in sampled],
                "shortfall": shortfall,
            }
        )
    return {
        "scope": scope,
        "trajectories": trajectories,
        "cell_count": len(cells),
        "job_count": job_count,
        "short_cells": short_cells,
        "cells": rows,
    }


def _probe_case(
    layout_id: int,
    task_id: str,
    episode: int,
    video_dir: Path | None,
    variant_dir: str | None = None,
) -> dict[str, Any]:
    from tasks.toaster_v2.expert.probe import run_task_probe

    _activate_variant_dir(variant_dir)
    output = None
    if video_dir is not None:
        output = video_dir / f"layout{layout_id}_{task_id}_ep{episode:06d}.mp4"
    return run_task_probe(
        task_id,
        layout_id=layout_id,
        episode=episode,
        output_path=output,
        save_individual_views=False,
    )


def run_alignment(
    output_dir: Path | None = None,
    *,
    scope: str = "baseline",
    trajectories: int | None = None,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = True,
    variant_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Replay the selected cells and write a structured report."""

    if trajectories is None:
        trajectories = TRAJECTORY_SAMPLE_COUNT if scope == "covered" else 1
    if trajectories < 1:
        raise ValueError("trajectories must be positive")
    selected = iter_alignment_jobs(
        scope=scope,
        trajectories=trajectories,
        task_ids=task_ids,
        layout_ids=layout_ids,
        variant_dir=variant_dir,
    )
    if not selected:
        raise ValueError("no alignment jobs match the requested task/layout filters")
    plan = describe_alignment_plan(
        scope=scope,
        trajectories=trajectories,
        task_ids=task_ids,
        layout_ids=layout_ids,
        variant_dir=variant_dir,
    )
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        suffix = "covered_align" if scope == "covered" else "baseline_align"
        output_dir = Path("artifacts/tasks/toaster_v2") / f"{stamp}_{suffix}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = (output_dir / "videos") if record_video else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(int(max_workers), MAX_PARALLEL_CASES, len(selected)))
    results: dict[tuple[int, str, int], dict[str, Any]] = {}
    variant_dir_s = (
        str(Path(variant_dir).resolve()) if variant_dir is not None else None
    )
    if workers == 1:
        for layout_id, task_id, episode in selected:
            results[(layout_id, task_id, episode)] = _probe_case(
                layout_id, task_id, episode, video_dir, variant_dir_s
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _probe_case,
                    layout_id,
                    task_id,
                    episode,
                    video_dir,
                    variant_dir_s,
                ): (
                    layout_id,
                    task_id,
                    episode,
                )
                for layout_id, task_id, episode in selected
            }
            for future in as_completed(futures):
                layout_id, task_id, episode = futures[future]
                results[(layout_id, task_id, episode)] = future.result()

    cases = []
    passed = 0
    for layout_id, task_id, episode in selected:
        row = results[(layout_id, task_id, episode)]
        success = bool(row.get("success") is True)
        passed += int(success)
        cases.append(
            {
                "layout_id": layout_id,
                "task_id": task_id,
                "episode": episode,
                "success": success,
                "result": row,
            }
        )
    cell_rows = []
    for cell in plan["cells"]:
        cell_jobs = [
            case
            for case in cases
            if case["layout_id"] == cell["layout_id"]
            and case["task_id"] == cell["task_id"]
        ]
        cell_rows.append(
            {
                **cell,
                "passed": sum(int(case["success"]) for case in cell_jobs),
                "failed": sum(int(not case["success"]) for case in cell_jobs),
            }
        )
    phase = "covered_alignment" if scope == "covered" else "baseline_alignment"
    report = {
        "task_name": "toaster_v2",
        "phase": phase,
        "scope": scope,
        "trajectories": trajectories,
        "variant_dir": (
            str(Path(variant_dir).resolve()) if variant_dir is not None else None
        ),
        "output_dir": str(output_dir),
        "case_count": len(selected),
        "cell_count": plan["cell_count"],
        "short_cells": plan["short_cells"],
        "passed": passed,
        "failed": len(selected) - passed,
        "automatic_checks_passed": passed == len(selected),
        "cells": cell_rows,
        "cases": cases,
    }
    _write_json(output_dir / "summary.json", report)
    return report


__all__ = [
    "ALIGN_SCOPES",
    "DEFAULT_MAX_WORKERS",
    "LAYOUT_IDS",
    "MAX_PARALLEL_CASES",
    "TASK_IDS",
    "describe_alignment_plan",
    "iter_alignment_jobs",
    "run_alignment",
]
