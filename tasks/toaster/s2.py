"""Four-layout S2 matrix for toaster task0 through task9."""

from __future__ import annotations

import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from tasks.toaster.catalog import TASKS, TaskSpec, covered_cases, get_task, layouts_for_task
from tasks.toaster.environment import arm_dynamics_snapshot, make_env
from tasks.toaster.layout import LAYOUT_IDS, scene_for_layout
from tasks.toaster.validation import DEFAULT_SETTLE_STEPS, validate_task

MAX_PARALLEL_CASES = 40
DEFAULT_MAX_WORKERS = MAX_PARALLEL_CASES
THREE_VIEW_CAMERA_ROLES = ("wrist", "left_rear", "right_rear")
VIDEO_VIEWS = ("three_view",)


def _clip_provenance(layout_id: int, specs: Sequence[TaskSpec]) -> dict[str, Any]:
    """Which real episode drives each task here, and how it was registered."""

    from tasks.toaster.replay.clips import clip_for

    provenance: dict[str, Any] = {}
    for spec in specs:
        try:
            clip = clip_for(layout_id, spec.task_id)
        except KeyError:
            provenance[spec.task_id] = None
            continue
        provenance[spec.task_id] = {
            "episode": clip.episode,
            "frames": clip.frame_count,
            "anchors": [
                {"frame": a.frame, "owner": a.owner, "kind": a.kind}
                for a in clip.anchors
            ],
            "toaster_bias_mm": (clip.bias_m["toaster"] * 1000.0).round(1).tolist(),
            "container_bias_mm": (clip.bias_m["container"] * 1000.0).round(1).tolist(),
            "grip_bias_rad": clip.grip_bias_rad,
        }
    return provenance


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


def _write_jsonl(path: Path, values: Sequence[Any]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for value in values:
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
        / f"{timestamp}_five_layout_ten_tasks_s2"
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
    layout_id: int | None,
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
    return {"three_view": preview_path}


def case_video_path(output_dir: Path, task_id: str, layout_id: int) -> Path:
    return output_dir / "videos" / task_id / f"layout{layout_id}_three_view.mp4"


def task_montage_path(
    output_dir: Path,
    task_id: str,
    layout_ids: Sequence[int],
) -> Path:
    suffix = "_".join(str(layout_id) for layout_id in layout_ids)
    return (
        output_dir
        / "videos"
        / task_id
        / f"layouts_{suffix}_three_view_vertical.mp4"
    )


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


def _run_s2_case(
    payload: tuple[int, str, str, int, int],
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    case_index, output_dir, task_id, layout_id, settle_steps = payload
    destination = Path(output_dir)
    spec = get_task(task_id)
    scene = scene_for_layout(layout_id)
    try:
        static = validate_task(spec, settle_steps=settle_steps, scene=scene).to_dict()
    except Exception as error:
        static = {"passed": False, "error": f"{type(error).__name__}: {error}"}
    preview = case_video_path(destination, task_id, layout_id)
    try:
        probe = run_task_probe(
            task_id,
            layout_id=layout_id,
            output_path=preview,
            save_individual_views=False,
            save_desk_top_view=False,
        )
    except Exception as error:
        probe = {
            "success": False,
            "error_stage": "case_worker",
            "error": f"{type(error).__name__}: {error}",
        }
    video_validation, inspected = _validate_task_videos(
        task_id,
        layout_id,
        expected_video_paths(preview),
        output_dir=destination,
    )
    row = {
        "case_index": case_index,
        "layout_id": layout_id,
        "task_id": task_id,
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
    return case_index, row, inspected


def _case_worker_failure(
    payload: tuple[int, str, str, int, int],
    error: Exception,
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    case_index, output_dir, task_id, layout_id, _settle_steps = payload
    destination = Path(output_dir)
    video_validation, inspected = _validate_task_videos(
        task_id,
        layout_id,
        expected_video_paths(case_video_path(destination, task_id, layout_id)),
        output_dir=destination,
    )
    failure = f"{type(error).__name__}: {error}"
    return (
        case_index,
        {
            "case_index": case_index,
            "layout_id": layout_id,
            "task_id": task_id,
            "instruction": get_task(task_id).instruction,
            "static_validation": {"passed": False, "error": failure},
            "probe": {
                "success": False,
                "error_stage": "case_worker",
                "error": failure,
            },
            "video_validation": video_validation,
            "passed": False,
        },
        inspected,
    )


def _build_task_montage(
    payload: tuple[str, str, tuple[int, ...]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    output_dir, task_id, layout_ids = payload
    destination = Path(output_dir)
    sources = [case_video_path(destination, task_id, layout_id) for layout_id in layout_ids]
    output = task_montage_path(destination, task_id, layout_ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    missing = [str(path.relative_to(destination)) for path in sources if not path.is_file()]
    ffmpeg_error: str | None = None
    if not missing:
        try:
            import imageio_ffmpeg

            inputs = [item for path in sources for item in ("-i", str(path))]
            filters = [
                f"[{index}:v]setpts=PTS-STARTPTS,setsar=1[row{index}]"
                for index in range(len(sources))
            ]
            if len(sources) == 1:
                filters.append("[row0]null[outv]")
            else:
                rows = "".join(f"[row{index}]" for index in range(len(sources)))
                filters.append(
                    f"{rows}vstack=inputs={len(sources)}:shortest=0[outv]"
                )
            encoded = subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-v",
                    "error",
                    *inputs,
                    "-filter_complex",
                    ";".join(filters),
                    "-map",
                    "[outv]",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "2",
                    str(output),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                timeout=600,
            )
            if encoded.returncode != 0:
                ffmpeg_error = encoded.stderr.strip() or "ffmpeg montage failed"
        except Exception as error:
            ffmpeg_error = f"{type(error).__name__}: {error}"
    inspected = _inspect_video(
        output,
        task_id=task_id,
        layout_id=None,
        view="task_layouts_vertical",
        output_dir=destination,
    )
    inspected["layout_ids"] = list(layout_ids)
    passed = bool(not missing and ffmpeg_error is None and inspected["decode_ok"])
    return (
        {
            "task_id": task_id,
            "layout_ids": list(layout_ids),
            "source_videos": [str(path.relative_to(destination)) for path in sources],
            "path": str(output.relative_to(destination)),
            "missing_source_videos": missing,
            "ffmpeg_error": ffmpeg_error,
            "passed": passed,
        },
        inspected,
    )


def _config_snapshot(
    output_dir: Path,
    specs: Sequence[TaskSpec],
    layout_ids: Sequence[int],
    *,
    settle_steps: int,
    max_workers: int,
    actual_workers: int,
) -> dict[str, Any]:
    env = make_env(scene_for_layout(layout_ids[0]))
    try:
        arm_dynamics = arm_dynamics_snapshot(env.model)
    finally:
        env.close()
    return {
        "task": "toaster",
        "stage": "S2_real_covered_cases",
        "output_dir": str(output_dir),
        "settle_steps": settle_steps,
        "parallelism": {
            "requested_max_workers": max_workers,
            "actual_case_workers": actual_workers,
            "hard_limit": MAX_PARALLEL_CASES,
        },
        "arm_dynamics": arm_dynamics,
        "tasks": [spec.to_dict() for spec in specs],
        "layouts": {
            str(layout_id): {
                "scene": asdict(scene_for_layout(layout_id)),
                "real_clips": _clip_provenance(layout_id, specs),
            }
            for layout_id in layout_ids
        },
        "video_contract": {
            "camera_roles": list(THREE_VIEW_CAMERA_ROLES),
            "case_video": "videos/<task>/layout<id>_three_view.mp4",
            "task_montage": (
                "videos/<task>/layouts_<ids>_three_view_vertical.mp4"
            ),
        },
        "missing_clip_policy": {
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
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict[str, Any]:
    """Run the selected layout-task Cartesian product through the S2 gate."""

    if not isinstance(settle_steps, int) or isinstance(settle_steps, bool):
        raise TypeError("settle_steps must be an integer")
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    if not isinstance(max_workers, int) or isinstance(max_workers, bool):
        raise TypeError("max_workers must be an integer")
    if not 1 <= max_workers <= MAX_PARALLEL_CASES:
        raise ValueError(f"max_workers must be in [1, {MAX_PARALLEL_CASES}]")
    specs = _selected_specs(task_ids)
    layouts = _selected_layouts(layout_ids)
    if not specs or not layouts:
        raise ValueError("task and layout selections must be non-empty")
    total = len(layouts) * len(specs)
    actual_workers = min(max_workers, total)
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
            max_workers=max_workers,
            actual_workers=actual_workers,
        ),
    )
    results_path = destination / "results.jsonl"
    checksums_path = destination / "video_checksums.jsonl"
    results_path.touch()
    checksums_path.touch()

    started = perf_counter()
    rows: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    # Combinations the real dataset never recorded are out of scope: no case,
    # no video, no montage row.  See catalog.REAL_DATASET_LAYOUTS.
    cases = covered_cases(tuple(spec.task_id for spec in specs), tuple(layouts))
    if not cases:
        raise ValueError(
            "the selected tasks and layouts have no real-dataset coverage; "
            "see catalog.REAL_DATASET_LAYOUTS"
        )
    skipped = [
        {"task_id": spec.task_id, "layout_id": layout_id}
        for spec in specs
        for layout_id in layouts
        if (spec.task_id, layout_id) not in cases
    ]
    payloads = [
        (case_index, str(destination), task_id, layout_id, settle_steps)
        for case_index, (task_id, layout_id) in enumerate(cases, start=1)
    ]

    def record_case(
        completed: int,
        result: tuple[int, dict[str, Any], list[dict[str, Any]]],
    ) -> None:
        case_index, row, inspected = result
        for video in inspected:
            videos.append(video)
            _append_jsonl(checksums_path, video)
        rows.append(row)
        _append_jsonl(results_path, row)
        print(
            f"s2 completed={completed:02d}/{total:02d} case={case_index:02d} "
            f"task={row['task_id']} layout={row['layout_id']} "
            f"passed={row['passed']}",
            flush=True,
        )

    if actual_workers == 1:
        for completed, payload in enumerate(payloads, start=1):
            record_case(completed, _run_s2_case(payload))
    else:
        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            futures = {
                executor.submit(_run_s2_case, payload): payload for payload in payloads
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                payload = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = _case_worker_failure(payload, error)
                record_case(completed, result)

    rows.sort(key=lambda row: int(row["case_index"]))
    task_rank = {spec.task_id: index for index, spec in enumerate(specs)}
    layout_rank = {layout_id: index for index, layout_id in enumerate(layouts)}
    videos.sort(
        key=lambda video: (
            task_rank[str(video["task_id"])],
            layout_rank[int(video["layout_id"])],
        )
    )
    _write_jsonl(results_path, rows)
    _write_jsonl(checksums_path, videos)

    montage_payloads = [
        (str(destination), spec.task_id, covered)
        for spec in specs
        if (covered := tuple(
            layout_id
            for layout_id in layouts
            if layout_id in layouts_for_task(spec.task_id)
        ))
    ]
    task_montages: list[dict[str, Any]] = []
    if montage_payloads:
        montage_workers = min(max_workers, len(montage_payloads))
        if montage_workers == 1:
            montage_results = [
                _build_task_montage(payload) for payload in montage_payloads
            ]
        else:
            with ThreadPoolExecutor(max_workers=montage_workers) as executor:
                montage_results = list(
                    executor.map(_build_task_montage, montage_payloads)
                )
        for montage, inspected in montage_results:
            task_montages.append(montage)
            videos.append(inspected)
            _append_jsonl(checksums_path, inspected)
            print(
                f"s2 montage task={montage['task_id']} "
                f"passed={montage['passed']}",
                flush=True,
            )
    task_montages.sort(key=lambda row: task_rank[str(row["task_id"])])

    selected_checks_passed = (
        bool(rows)
        and all(row["passed"] for row in rows)
        and bool(task_montages)
        and all(montage["passed"] for montage in task_montages)
    )
    full_matrix_selected = layouts == LAYOUT_IDS and specs == TASKS
    automatic_checks_passed = bool(full_matrix_selected and selected_checks_passed)
    failed = [row for row in rows if not row["passed"]]
    report = {
        "task": "toaster",
        "stage": "S2_real_covered_cases",
        "selected_layout_ids": list(layouts),
        "selected_task_ids": [spec.task_id for spec in specs],
        "skipped_cases": skipped,
        "parallelism": {
            "requested_max_workers": max_workers,
            "actual_case_workers": actual_workers,
            "hard_limit": MAX_PARALLEL_CASES,
        },
        "elapsed_duration_s": perf_counter() - started,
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
            "case_videos_total": len(rows),
            "case_videos_decoded": sum(
                bool(video["decode_ok"])
                for video in videos
                if video["layout_id"] is not None
            ),
            "task_montages_total": len(task_montages),
            "task_montages_decoded": sum(
                bool(video["decode_ok"])
                for video in videos
                if video["layout_id"] is None
            ),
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
                "episode": row["probe"].get("replay", {}).get("episode"),
                "failure_reason": row["probe"].get("replay", {}).get(
                    "failure_reason"
                ),
            }
            for row in failed
        ],
        "task_montages": task_montages,
        "failed_montages": [
            montage for montage in task_montages if not montage["passed"]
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
    "DEFAULT_MAX_WORKERS",
    "MAX_PARALLEL_CASES",
    "VIDEO_VIEWS",
    "case_video_path",
    "default_s2_output_dir",
    "expected_video_paths",
    "run_s2_validation",
    "run_task_probe",
    "task_montage_path",
]
