"""Run the ten baseline cells on the five frozen layouts."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from tasks.toaster_v2.catalog import baseline_cases
from tasks.toaster_v2.ids import LAYOUT_IDS, TASK_IDS

DEFAULT_MAX_WORKERS = 10
MAX_PARALLEL_CASES = 10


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


def _probe_case(layout_id: int, task_id: str, video_dir: Path | None) -> dict[str, Any]:
    from tasks.toaster_v2.expert.probe import run_task_probe

    output = None if video_dir is None else video_dir / f"layout{layout_id}_{task_id}.mp4"
    return run_task_probe(
        task_id,
        layout_id=layout_id,
        output_path=output,
        save_individual_views=False,
    )


def run_alignment(
    output_dir: Path | None = None,
    *,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = True,
) -> dict[str, Any]:
    """Replay the selected baseline cells and write a structured report."""

    selected = baseline_cases(
        None if task_ids is None else tuple(task_ids),
        None if layout_ids is None else tuple(layout_ids),
    )
    if not selected:
        raise ValueError("no baseline cases match the requested task/layout filters")
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/tasks/toaster_v2") / f"{stamp}_baseline_align"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = (output_dir / "videos") if record_video else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(int(max_workers), MAX_PARALLEL_CASES, len(selected)))
    results: dict[tuple[int, str], dict[str, Any]] = {}
    if workers == 1:
        for layout_id, task_id in selected:
            results[(layout_id, task_id)] = _probe_case(layout_id, task_id, video_dir)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_probe_case, layout_id, task_id, video_dir): (
                    layout_id,
                    task_id,
                )
                for layout_id, task_id in selected
            }
            for future in as_completed(futures):
                layout_id, task_id = futures[future]
                results[(layout_id, task_id)] = future.result()

    cases = []
    passed = 0
    for layout_id, task_id in selected:
        row = results[(layout_id, task_id)]
        success = bool(row.get("success") is True)
        passed += int(success)
        cases.append(
            {
                "layout_id": layout_id,
                "task_id": task_id,
                "success": success,
                "result": row,
            }
        )
    report = {
        "task_name": "toaster_v2",
        "phase": "baseline_alignment",
        "output_dir": str(output_dir),
        "case_count": len(selected),
        "passed": passed,
        "failed": len(selected) - passed,
        "automatic_checks_passed": passed == len(selected),
        "cases": cases,
    }
    _write_json(output_dir / "summary.json", report)
    return report


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "LAYOUT_IDS",
    "MAX_PARALLEL_CASES",
    "TASK_IDS",
    "run_alignment",
]
