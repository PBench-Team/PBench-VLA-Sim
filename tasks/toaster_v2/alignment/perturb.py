"""Replay small task-space perturbations of successful real trajectories."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from tasks.toaster_v2.alignment.run import DEFAULT_MAX_WORKERS, MAX_PARALLEL_CASES
from tasks.toaster_v2.alignment.screen import clip_metrics, reject_reasons
from tasks.toaster_v2.ids import LAYOUT_IDS, TASK_IDS
from tasks.toaster_v2.replay.perturb import PERTURB_METHOD, perturb_clip


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _source_rows(screen: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = list(screen.get("collectable_cases") or [])
    if rows:
        return rows
    return list(screen.get("accepted_cases") or []) + list(
        screen.get("rejected_cases") or []
    )


def perturbation_jobs(
    screen: Mapping[str, Any],
    *,
    layout_ids: Sequence[int] | None = None,
    task_ids: Sequence[str] | None = None,
    magnitude_mm: float = 2.0,
    sources_per_cell: int = 1,
) -> tuple[dict[str, Any], ...]:
    if magnitude_mm <= 0.0:
        raise ValueError("magnitude_mm must be positive")
    if sources_per_cell < 1:
        raise ValueError("sources_per_cell must be positive")
    layouts = set(layout_ids or LAYOUT_IDS)
    tasks = set(task_ids or TASK_IDS)
    by_cell: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in _source_rows(screen):
        key = (int(row["layout_id"]), str(row["task_id"]))
        if key[0] in layouts and key[1] in tasks:
            by_cell[key].append(row)
    shifts = (
        (-magnitude_mm, 0.0),
        (0.0, -magnitude_mm),
        (0.0, magnitude_mm),
        (magnitude_mm, 0.0),
    )
    jobs = []
    for (layout_id, task_id), rows in sorted(by_cell.items()):
        rows.sort(
            key=lambda row: (
                0 if row.get("clean", not (row.get("reasons") or [])) else 1,
                tuple(row.get("rank") or ()),
                int(row["episode"]),
            )
        )
        for row in rows[:sources_per_cell]:
            for shift in shifts:
                jobs.append(
                    {
                        "layout_id": layout_id,
                        "task_id": task_id,
                        "source_episode": int(row["episode"]),
                        "tool_shift_mm": list(shift),
                    }
                )
    return tuple(jobs)


def _probe_job(
    job: Mapping[str, Any], video_dir: str | None, variant_dir: str | None
) -> dict[str, Any]:
    from tasks.toaster_v2.alignment.run import _activate_variant_dir
    from tasks.toaster_v2.expert.probe import run_task_probe
    from tasks.toaster_v2.replay.clips import clip_for_episode

    if variant_dir is not None:
        _activate_variant_dir(variant_dir)
    layout_id = int(job["layout_id"])
    task_id = str(job["task_id"])
    source_episode = int(job["source_episode"])
    shift = tuple(float(value) for value in job["tool_shift_mm"])
    mother = clip_for_episode(layout_id, task_id, source_episode)
    clip = perturb_clip(mother, tool_shift_mm=shift)
    output = None
    if video_dir is not None:
        output = Path(video_dir) / (
            f"layout{layout_id}_{task_id}_ep{clip.episode:09d}.mp4"
        )
    result = run_task_probe(
        task_id,
        layout_id=layout_id,
        clip=clip,
        output_path=output,
        save_individual_views=False,
    )
    success = bool(result.get("success") is True)
    metrics = clip_metrics((result.get("replay") or {}).get("diagnostics") or {})
    reasons = reject_reasons(metrics) if success else ()
    source = {
        "source_task": task_id,
        "episode": source_episode,
        "method": PERTURB_METHOD,
        "tool_shift_mm": list(shift),
    }
    result.update(
        {
            "source": "perturbed",
            "episode": clip.episode,
            "sources": [source],
            "metrics": metrics,
            "reasons": list(reasons),
            "clean": success and not reasons,
            "accepted": success,
        }
    )
    return result


def run_perturb(
    screen_path: Path,
    *,
    output_dir: Path | None = None,
    layout_ids: Sequence[int] | None = None,
    task_ids: Sequence[str] | None = None,
    magnitude_mm: float = 2.0,
    sources_per_cell: int = 1,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = False,
    variant_dir: Path | str | None = None,
) -> dict[str, Any]:
    screen = json.loads(Path(screen_path).read_text(encoding="utf-8"))
    jobs = perturbation_jobs(
        screen,
        layout_ids=layout_ids,
        task_ids=task_ids,
        magnitude_mm=magnitude_mm,
        sources_per_cell=sources_per_cell,
    )
    if output_dir is None:
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/tasks/toaster_v2") / f"{stamp}_perturb"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = output_dir / "videos" if record_video else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(max_workers), MAX_PARALLEL_CASES, len(jobs) or 1))
    variant = None if variant_dir is None else str(Path(variant_dir).resolve())
    video = None if video_dir is None else str(video_dir)
    results: dict[tuple[int, str, int, tuple[float, ...]], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_probe_job, job, video, variant): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            key = (
                int(job["layout_id"]),
                str(job["task_id"]),
                int(job["source_episode"]),
                tuple(float(v) for v in job["tool_shift_mm"]),
            )
            try:
                results[key] = future.result()
            except Exception as error:
                results[key] = {
                    "success": False,
                    "accepted": False,
                    "clean": False,
                    "reasons": [],
                    "error": f"{type(error).__name__}: {error}",
                    "source": "perturbed",
                    "sources": [
                        {
                            "source_task": key[1],
                            "episode": key[2],
                            "method": PERTURB_METHOD,
                            "tool_shift_mm": list(key[3]),
                        }
                    ],
                }
    cases = []
    for job in jobs:
        key = (
            int(job["layout_id"]),
            str(job["task_id"]),
            int(job["source_episode"]),
            tuple(float(v) for v in job["tool_shift_mm"]),
        )
        result = results[key]
        cases.append(
            {
                "layout_id": key[0],
                "task_id": key[1],
                "episode": result.get("episode"),
                "success": bool(result.get("success")),
                "accepted": bool(result.get("accepted")),
                "clean": bool(result.get("clean")),
                "reasons": list(result.get("reasons") or []),
                "source": "perturbed",
                "sources": list(result.get("sources") or []),
                "result": result,
            }
        )
    report = {
        "task_name": "toaster_v2",
        "phase": "trajectory_perturbation",
        "method": PERTURB_METHOD,
        "screen_path": str(Path(screen_path).resolve()),
        "variant_dir": variant,
        "magnitude_mm": float(magnitude_mm),
        "sources_per_cell": int(sources_per_cell),
        "planned": len(cases),
        "passed": sum(case["success"] for case in cases),
        "failed": sum(not case["success"] for case in cases),
        "accepted": sum(case["accepted"] for case in cases),
        "clean": sum(case["clean"] for case in cases),
        "cases": cases,
    }
    _write_json(output_dir / "summary.json", report)
    return report


__all__ = ["perturbation_jobs", "run_perturb"]
