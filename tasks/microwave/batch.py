"""Parallel microwave probes with one three-view review video per task."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from tasks.microwave.catalog import TASKS, get_task

MAX_PARALLEL_TASKS = 7
DEFAULT_MAX_WORKERS = MAX_PARALLEL_TASKS
CAMERA_ROLES = ("wrist", "left_rear", "right_rear")


def default_output_dir(now: datetime | None = None) -> Path:
    timestamp = (datetime.now() if now is None else now).strftime("%Y%m%d%H%M")
    workspace_root = Path(__file__).resolve().parents[3]
    return (
        workspace_root
        / "artifacts"
        / "tasks"
        / "microwave"
        / f"{timestamp}_parallel_review"
    )


def task_video_path(output_dir: Path, task_id: str) -> Path:
    return output_dir / "videos" / f"{task_id}_three_view.mp4"


def run_task_probe(
    task_id: str,
    *,
    output_path: Path,
    save_individual_views: bool,
) -> dict[str, Any]:
    """Lazy import keeps the parent process free of MuJoCo render state."""

    from tasks.microwave.probe import run_task_probe as implementation

    return implementation(
        task_id,
        output_path=output_path,
        save_individual_views=save_individual_views,
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, values: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _selected_task_ids(task_ids: Sequence[str] | None) -> tuple[str, ...]:
    if task_ids is None:
        return tuple(task.task_id for task in TASKS)
    selected = tuple(get_task(task_id).task_id for task_id in task_ids)
    if not selected:
        raise ValueError("task selection must be non-empty")
    if len(selected) != len(set(selected)):
        raise ValueError("task selection contains duplicates")
    for task_id in selected:
        get_task(task_id)
    return selected


def _inspect_video(path: Path, *, output_dir: Path) -> dict[str, Any]:
    inspection: dict[str, Any] = {
        "path": str(path.relative_to(output_dir)),
        "exists": path.is_file(),
        "bytes": 0,
        "frame_count": 0,
        "duration_s": 0.0,
        "decode_ok": False,
        "decode_error": None,
    }
    if not path.is_file():
        inspection["decode_error"] = "missing video"
        return inspection
    inspection["bytes"] = path.stat().st_size
    if inspection["bytes"] <= 0:
        inspection["decode_error"] = "empty video"
        return inspection
    try:
        import imageio_ffmpeg

        frame_count, duration_s = imageio_ffmpeg.count_frames_and_secs(str(path))
        inspection["frame_count"] = int(frame_count)
        inspection["duration_s"] = float(duration_s)
        inspection["decode_ok"] = frame_count > 0
    except Exception as error:
        inspection["decode_error"] = f"{type(error).__name__}: {error}"
    return inspection


def _run_case(payload: tuple[int, str, str]) -> tuple[int, dict[str, Any]]:
    case_index, output_dir, task_id = payload
    spec = get_task(task_id)
    destination = Path(output_dir)
    video_path = task_video_path(destination, task_id)
    try:
        probe = run_task_probe(
            task_id,
            output_path=video_path,
            save_individual_views=False,
        )
    except Exception as error:
        probe = {
            "success": False,
            "error_stage": "case_worker",
            "error": f"{type(error).__name__}: {error}",
        }
    video = _inspect_video(video_path, output_dir=destination)
    return case_index, {
        "case_index": case_index,
        "task_id": task_id,
        "task_index": spec.task_index,
        "instruction": spec.instruction,
        "probe": probe,
        "video": video,
        "passed": bool(
            probe.get("execution_checks_passed") is True and video["decode_ok"]
        ),
    }


def _worker_failure(
    payload: tuple[int, str, str], error: Exception
) -> tuple[int, dict[str, Any]]:
    case_index, output_dir, task_id = payload
    spec = get_task(task_id)
    failure = f"{type(error).__name__}: {error}"
    return case_index, {
        "case_index": case_index,
        "task_id": task_id,
        "task_index": spec.task_index,
        "instruction": spec.instruction,
        "probe": {
            "success": False,
            "error_stage": "case_worker",
            "error": failure,
        },
        "video": _inspect_video(
            task_video_path(Path(output_dir), task_id),
            output_dir=Path(output_dir),
        ),
        "passed": False,
    }


def run_parallel_probes(
    output_dir: Path | None = None,
    *,
    task_ids: Sequence[str] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict[str, Any]:
    """Run all or a selected subset of microwave tasks in isolated processes."""

    if not isinstance(max_workers, int) or isinstance(max_workers, bool):
        raise TypeError("max_workers must be an integer")
    if not 1 <= max_workers <= MAX_PARALLEL_TASKS:
        raise ValueError(f"max_workers must be in [1, {MAX_PARALLEL_TASKS}]")
    selected = _selected_task_ids(task_ids)
    actual_workers = min(max_workers, len(selected))
    destination = default_output_dir() if output_dir is None else Path(output_dir)
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise FileExistsError(f"batch output path is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "videos").mkdir()
    _write_json(
        destination / "config_snapshot.json",
        {
            "task": "microwave",
            "stage": "parallel_review",
            "selected_task_ids": list(selected),
            "parallelism": {
                "requested_max_workers": max_workers,
                "actual_workers": actual_workers,
                "hard_limit": MAX_PARALLEL_TASKS,
            },
            "video_contract": {
                "camera_roles_left_to_right": list(CAMERA_ROLES),
                "path": "videos/<task_id>_three_view.mp4",
            },
        },
    )
    payloads = [
        (index, str(destination), task_id)
        for index, task_id in enumerate(selected, start=1)
    ]
    started = perf_counter()
    rows: list[dict[str, Any]] = []

    def record(result: tuple[int, dict[str, Any]]) -> None:
        _index, row = result
        rows.append(row)
        print(
            f"completed={len(rows):02d}/{len(payloads):02d} "
            f"task={row['task_id']} passed={row['passed']}",
            file=sys.stderr,
            flush=True,
        )

    if actual_workers == 1:
        for payload in payloads:
            record(_run_case(payload))
    else:
        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            futures = {
                executor.submit(_run_case, payload): payload for payload in payloads
            }
            for future in as_completed(futures):
                payload = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = _worker_failure(payload, error)
                record(result)

    rows.sort(key=lambda row: int(row["case_index"]))
    _write_jsonl(destination / "results.jsonl", rows)
    execution_checks_passed = bool(rows) and all(row["passed"] for row in rows)
    report = {
        "task": "microwave",
        "stage": "parallel_review",
        "selected_task_ids": list(selected),
        "parallelism": {
            "requested_max_workers": max_workers,
            "actual_workers": actual_workers,
            "hard_limit": MAX_PARALLEL_TASKS,
        },
        "elapsed_duration_s": perf_counter() - started,
        "execution_checks_passed": execution_checks_passed,
        "manual_review_status": "required",
        "next_stage_allowed": False,
        "counts": {
            "tasks_passed": sum(bool(row["passed"]) for row in rows),
            "tasks_total": len(rows),
            "videos_decoded": sum(bool(row["video"]["decode_ok"]) for row in rows),
            "videos_total": len(rows),
        },
        "videos": {row["task_id"]: row["video"]["path"] for row in rows},
        "failed_tasks": [row["task_id"] for row in rows if not row["passed"]],
        "evidence": {
            "config_snapshot": "config_snapshot.json",
            "results": "results.jsonl",
        },
    }
    _write_json(destination / "validation_report.json", report)
    return report


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "MAX_PARALLEL_TASKS",
    "default_output_dir",
    "run_parallel_probes",
    "task_video_path",
]
