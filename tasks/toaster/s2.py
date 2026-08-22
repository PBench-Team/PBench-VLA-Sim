"""Four-layout S2 matrix for toaster task0 through task9."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from tasks.toaster.catalog import TASKS, TaskSpec, get_task
from tasks.toaster.layout import LAYOUT_IDS, scene_for_layout
from tasks.toaster.strategy import strategy_for_layout
from tasks.toaster.validation import DEFAULT_SETTLE_STEPS, validate_task

VIDEO_VIEWS = ("preview", "wrist", "left_rear", "right_rear", "desk_top")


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


def _append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                default=_json_default,
            )
            + "\n"
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_s2_output_dir(now: datetime | None = None) -> Path:
    timestamp = (datetime.now() if now is None else now).strftime("%Y%m%d%H%M")
    return (
        Path("artifacts")
        / "tasks"
        / "toaster"
        / f"{timestamp}_four_layout_ten_tasks_s2"
    )


def _selected_specs(task_ids: Sequence[str] | None) -> tuple[TaskSpec, ...]:
    if task_ids is None:
        return TASKS
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("task selection contains duplicates")
    return tuple(get_task(task_id) for task_id in task_ids)


def _selected_layouts(layout_ids: Sequence[int] | None) -> tuple[int, ...]:
    if layout_ids is None:
        return LAYOUT_IDS
    if len(layout_ids) != len(set(layout_ids)):
        raise ValueError("layout selection contains duplicates")
    selected = tuple(layout_ids)
    for layout_id in selected:
        scene_for_layout(layout_id)
    return selected


def run_task_probe(
    task_id: str,
    *,
    layout_id: int,
    output_path: Path | None = None,
    save_individual_views: bool = True,
    save_desk_top_view: bool = True,
) -> dict[str, Any]:
    """Lazy boundary to keep catalog and CLI imports renderer-free."""

    from tasks.toaster.expert.probe import run_task_probe as implementation

    return implementation(
        task_id,
        layout_id=layout_id,
        output_path=output_path,
        save_individual_views=save_individual_views,
        save_desk_top_view=save_desk_top_view,
    )


def expected_video_paths(preview_path: Path) -> dict[str, Path]:
    return {
        "preview": preview_path,
        "wrist": preview_path.with_name(f"{preview_path.stem}_wrist.mp4"),
        "left_rear": preview_path.with_name(f"{preview_path.stem}_left_rear.mp4"),
        "right_rear": preview_path.with_name(f"{preview_path.stem}_right_rear.mp4"),
        "desk_top": preview_path.with_name(f"{preview_path.stem}_desk_top.mp4"),
    }


def _inspect_video(
    path: Path,
    *,
    task_id: str,
    layout_id: int,
    view: str,
    output_dir: Path,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task_id": task_id,
        "layout_id": layout_id,
        "view": view,
        "path": str(path.relative_to(output_dir)),
        "exists": path.is_file(),
        "bytes": 0,
        "sha256": None,
        "decode_ok": False,
        "decode_error": None,
        "frame_count": 0,
        "duration_s": 0.0,
    }
    if not path.is_file():
        row["decode_error"] = "missing video"
        return row
    row["bytes"] = path.stat().st_size
    row["sha256"] = _file_sha256(path)
    if row["bytes"] <= 0:
        row["decode_error"] = "empty video"
        return row
    try:
        import imageio_ffmpeg

        frame_count, duration_s = imageio_ffmpeg.count_frames_and_secs(str(path))
        row["frame_count"] = int(frame_count)
        row["duration_s"] = float(duration_s)
        decoded = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=120,
        )
        row["decode_ok"] = bool(decoded.returncode == 0 and frame_count > 0)
        if not row["decode_ok"]:
            row["decode_error"] = decoded.stderr.strip() or "no decoded frames"
    except Exception as error:
        row["decode_error"] = f"{type(error).__name__}: {error}"
    return row


def _validate_task_videos(
    task_id: str,
    layout_id: int,
    paths: dict[str, Path],
    *,
    output_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = [
        _inspect_video(
            paths[view],
            task_id=task_id,
            layout_id=layout_id,
            view=view,
            output_dir=output_dir,
        )
        for view in VIDEO_VIEWS
    ]
    frame_counts = [int(row["frame_count"]) for row in rows]
    all_present = all(bool(row["exists"]) and row["bytes"] > 0 for row in rows)
    all_decodable = all(bool(row["decode_ok"]) for row in rows)
    frame_counts_match = bool(frame_counts) and len(set(frame_counts)) == 1
    passed = bool(
        all_present
        and all_decodable
        and frame_counts_match
        and frame_counts[0] > 0
    )
    return (
        {
            "expected_views": list(VIDEO_VIEWS),
            "all_present": all_present,
            "all_decodable": all_decodable,
            "frame_counts_match": frame_counts_match,
            "frame_count": frame_counts[0] if frame_counts_match else None,
            "passed": passed,
        },
        rows,
    )


def _config_snapshot(
    output_dir: Path,
    specs: Sequence[TaskSpec],
    layout_ids: Sequence[int],
    *,
    settle_steps: int,
) -> dict[str, Any]:
    return {
        "task": "toaster",
        "stage": "S2_four_layout_ten_tasks",
        "output_dir": str(output_dir),
        "settle_steps": settle_steps,
        "tasks": [spec.to_dict() for spec in specs],
        "layouts": {
            str(layout_id): {
                "scene": asdict(scene_for_layout(layout_id)),
                "strategy": asdict(strategy_for_layout(layout_id)),
            }
            for layout_id in layout_ids
        },
        "required_video_views": list(VIDEO_VIEWS),
        "planning_failure_policy": {
            "execute": False,
            "record_initial_state_video": True,
        },
    }


def run_s2_validation(
    output_dir: Path | None = None,
    *,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
) -> dict[str, Any]:
    """Run the selected layout-task Cartesian product through the S2 gate."""

    if not isinstance(settle_steps, int) or isinstance(settle_steps, bool):
        raise TypeError("settle_steps must be an integer")
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    specs = _selected_specs(task_ids)
    layouts = _selected_layouts(layout_ids)
    destination = default_s2_output_dir() if output_dir is None else Path(output_dir)
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise FileExistsError(f"S2 output path is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    _write_json(
        destination / "config_snapshot.json",
        _config_snapshot(
            destination,
            specs,
            layouts,
            settle_steps=settle_steps,
        ),
    )
    results_path = destination / "results.jsonl"
    checksums_path = destination / "video_checksums.jsonl"
    results_path.touch()
    checksums_path.touch()

    rows: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    total = len(layouts) * len(specs)
    for case_index, (layout_id, spec) in enumerate(
        ((layout_id, spec) for layout_id in layouts for spec in specs),
        start=1,
    ):
        scene = scene_for_layout(layout_id)
        try:
            static = validate_task(spec, settle_steps=settle_steps, scene=scene).to_dict()
        except Exception as error:
            static = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        preview = (
            destination
            / "videos"
            / f"layout{layout_id}"
            / spec.task_id
            / "attempt_01_preview.mp4"
        )
        try:
            probe = run_task_probe(
                spec.task_id,
                layout_id=layout_id,
                output_path=preview,
                save_individual_views=True,
                save_desk_top_view=True,
            )
        except Exception as error:
            probe = {"success": False, "error": f"{type(error).__name__}: {error}"}
        video_validation, inspected = _validate_task_videos(
            spec.task_id,
            layout_id,
            expected_video_paths(preview),
            output_dir=destination,
        )
        for video in inspected:
            videos.append(video)
            _append_jsonl(checksums_path, video)
        row = {
            "layout_id": layout_id,
            "task_id": spec.task_id,
            "instruction": spec.instruction,
            "static_validation": static,
            "probe": probe,
            "video_validation": video_validation,
            "passed": bool(
                static.get("passed") is True
                and probe.get("success") is True
                and video_validation["passed"]
            ),
        }
        rows.append(row)
        _append_jsonl(results_path, row)
        print(
            f"s2 {case_index:02d}/{total:02d} layout={layout_id} "
            f"task={spec.task_id} passed={row['passed']}",
            flush=True,
        )

    selected_checks_passed = bool(rows) and all(row["passed"] for row in rows)
    full_matrix_selected = layouts == LAYOUT_IDS and specs == TASKS
    automatic_checks_passed = bool(full_matrix_selected and selected_checks_passed)
    failed = [row for row in rows if not row["passed"]]
    report = {
        "task": "toaster",
        "stage": "S2_four_layout_ten_tasks",
        "selected_layout_ids": list(layouts),
        "selected_task_ids": [spec.task_id for spec in specs],
        "selected_checks_passed": selected_checks_passed,
        "automatic_checks_passed": automatic_checks_passed,
        "manual_review_status": "pending",
        "next_stage_allowed": False,
        "next_stage_blocker": (
            "manual multi-view review"
            if automatic_checks_passed
            else "automatic S2 checks"
        ),
        "counts": {
            "cases_passed": sum(bool(row["passed"]) for row in rows),
            "cases_total": len(rows),
            "static_passed": sum(
                row["static_validation"].get("passed") is True for row in rows
            ),
            "dynamic_passed": sum(row["probe"].get("success") is True for row in rows),
            "videos_total": len(videos),
            "videos_decoded": sum(bool(video["decode_ok"]) for video in videos),
        },
        "failed_cases": [
            {
                "layout_id": row["layout_id"],
                "task_id": row["task_id"],
                "static_passed": row["static_validation"].get("passed") is True,
                "probe_success": row["probe"].get("success") is True,
                "video_passed": row["video_validation"]["passed"],
                "error_stage": row["probe"].get("error_stage"),
                "planning_error": row["probe"].get("planning_error"),
                "failure_reason": row["probe"].get("execution", {}).get(
                    "failure_reason"
                ),
            }
            for row in failed
        ],
        "evidence": {
            "config_snapshot": "config_snapshot.json",
            "results": "results.jsonl",
            "video_checksums": "video_checksums.jsonl",
        },
    }
    _write_json(destination / "validation_report.json", report)
    return report


__all__ = [
    "VIDEO_VIEWS",
    "default_s2_output_dir",
    "expected_video_paths",
    "run_s2_validation",
    "run_task_probe",
]
