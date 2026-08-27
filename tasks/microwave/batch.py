"""Reproducible Microwave diversity probes and S2 evidence aggregation."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from tasks.microwave.catalog import TASKS, get_task
from tasks.microwave.config import (
    EPISODE_PROFILES,
    PATH_TEMPLATES,
    TEMPO_PROFILES,
    EpisodeProfile,
    MicrowaveEpisodeConfig,
    sample_episode_config,
)

MAX_PARALLEL_TASKS = 7
DEFAULT_MAX_WORKERS = MAX_PARALLEL_TASKS
CAMERA_ROLES = ("wrist", "left_rear", "right_rear")
MINIMUM_SUCCESS_RATE = 0.80


@dataclass(frozen=True)
class _CasePayload:
    case_index: int
    output_dir: str
    task_id: str
    seed: int
    profile: EpisodeProfile
    video_path: str | None
    episode_config: dict[str, Any]
    case_label: str


def default_output_dir(now: datetime | None = None) -> Path:
    timestamp = (datetime.now() if now is None else now).strftime("%Y%m%d%H%M")
    workspace_root = Path(__file__).resolve().parents[3]
    return (
        workspace_root
        / "artifacts"
        / "tasks"
        / "microwave"
        / f"{timestamp}_diversity_s2"
    )


def task_video_path(output_dir: Path, task_id: str) -> Path:
    return output_dir / "videos" / f"{task_id}_three_view.mp4"


def _case_video_path(
    output_dir: Path,
    config: MicrowaveEpisodeConfig,
    *,
    single_case_per_task: bool,
) -> Path:
    if single_case_per_task:
        return task_video_path(output_dir, config.task_id)
    return (
        output_dir
        / "videos"
        / config.task_id
        / (
            f"seed_{config.seed}_{config.path_template}_"
            f"{config.tempo_profile}_three_view.mp4"
        )
    )


def run_task_probe(
    task_id: str,
    *,
    output_path: Path | None,
    save_individual_views: bool,
    profile: EpisodeProfile,
    seed: int,
    episode_config: MicrowaveEpisodeConfig,
) -> dict[str, Any]:
    """Lazy import keeps the parent process free of MuJoCo render state."""

    from tasks.microwave.probe import run_task_probe as implementation

    return implementation(
        task_id,
        output_path=output_path,
        save_individual_views=save_individual_views,
        profile=profile,
        seed=seed,
        episode_config=episode_config,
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
    return selected


def _inspect_video(path: Path, *, output_dir: Path) -> dict[str, Any]:
    inspection: dict[str, Any] = {
        "required": True,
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


def _optional_video() -> dict[str, Any]:
    return {
        "required": False,
        "path": None,
        "exists": False,
        "bytes": 0,
        "frame_count": 0,
        "duration_s": 0.0,
        "decode_ok": True,
        "decode_error": None,
    }


def _probe_safety_clean(probe: dict[str, Any]) -> bool:
    return probe.get("safety", {}).get("passed") is True


def _failure_category(probe: dict[str, Any], video: dict[str, Any]) -> str | None:
    if probe.get("execution_checks_passed") is True and video["decode_ok"] is True:
        return None
    if probe.get("success") is not True:
        return f"expert:{probe.get('error_stage', 'unknown')}"
    action_norms = probe.get("action_norms", {})
    failed_checks = sorted(
        name
        for name, passed in action_norms.get("checks", {}).items()
        if passed is not True
    )
    if failed_checks:
        return "action_norm:" + ",".join(failed_checks)
    if video["decode_ok"] is not True:
        return "video_decode"
    return "unknown"


def _run_case(payload: _CasePayload) -> tuple[int, dict[str, Any]]:
    spec = get_task(payload.task_id)
    destination = Path(payload.output_dir)
    video_path = None if payload.video_path is None else Path(payload.video_path)
    episode_config = MicrowaveEpisodeConfig.from_dict(payload.episode_config)
    try:
        probe = run_task_probe(
            payload.task_id,
            output_path=video_path,
            save_individual_views=False,
            profile=payload.profile,
            seed=payload.seed,
            episode_config=episode_config,
        )
    except Exception as error:
        probe = {
            "success": False,
            "execution_checks_passed": False,
            "error_stage": "case_worker",
            "error": f"{type(error).__name__}: {error}",
        }
    video = (
        _optional_video()
        if video_path is None
        else _inspect_video(video_path, output_dir=destination)
    )
    config = probe.get("episode_config") or payload.episode_config
    passed = bool(
        probe.get("execution_checks_passed") is True and video["decode_ok"] is True
    )
    return payload.case_index, {
        "case_index": payload.case_index,
        "task_id": payload.task_id,
        "task_index": spec.task_index,
        "instruction": spec.instruction,
        "seed": payload.seed,
        "profile": payload.profile,
        "case_label": payload.case_label,
        "episode_config": config,
        "probe": probe,
        "video": video,
        "safety_passed": _probe_safety_clean(probe),
        "failure_category": _failure_category(probe, video),
        "passed": passed,
    }


def _worker_failure(
    payload: _CasePayload, error: Exception
) -> tuple[int, dict[str, Any]]:
    spec = get_task(payload.task_id)
    failure = f"{type(error).__name__}: {error}"
    return payload.case_index, {
        "case_index": payload.case_index,
        "task_id": payload.task_id,
        "task_index": spec.task_index,
        "instruction": spec.instruction,
        "seed": payload.seed,
        "profile": payload.profile,
        "case_label": payload.case_label,
        "episode_config": payload.episode_config,
        "probe": {
            "success": False,
            "execution_checks_passed": False,
            "error_stage": "case_worker",
            "error": failure,
        },
        "video": _optional_video(),
        "safety_passed": False,
        "failure_category": "worker",
        "passed": False,
    }


def _group_summary(
    rows: Sequence[dict[str, Any]], key_names: tuple[str, ...]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        config = row["episode_config"]
        values = []
        for name in key_names:
            if name == "task_id":
                values.append(row["task_id"])
            elif name == "path_template":
                values.append(config["path_template"])
            elif name == "tiramisu_side":
                tiramisu = config.get("tiramisu")
                if tiramisu is None:
                    break
                values.append(tiramisu["requested_side"])
        else:
            groups[tuple(values)].append(row)
    summaries = []
    for key, members in sorted(groups.items()):
        passed = sum(bool(member["passed"]) for member in members)
        rate = passed / len(members)
        summaries.append(
            {
                **dict(zip(key_names, key, strict=True)),
                "attempts": len(members),
                "passed_attempts": passed,
                "success_rate": rate,
                "passed": rate >= MINIMUM_SUCCESS_RATE,
            }
        )
    return summaries


def _make_payloads(
    destination: Path,
    selected: tuple[str, ...],
    *,
    profile: EpisodeProfile,
    seed_start: int,
    cases_per_task: int,
    episode_configs: Sequence[MicrowaveEpisodeConfig] | None = None,
    case_labels: Sequence[str] | None = None,
    video_path_tempo_task_ids: Sequence[str] = (),
) -> tuple[list[_CasePayload], list[dict[str, Any]]]:
    configs = (
        [
            sample_episode_config(task_id, seed_start + offset, profile)
            for task_id in selected
            for offset in range(cases_per_task)
        ]
        if episode_configs is None
        else list(episode_configs)
    )
    labels = ["sampled" for _ in configs] if case_labels is None else list(case_labels)
    if len(labels) != len(configs):
        raise ValueError("case_labels must align with episode_configs")
    path_tempo_tasks = set(video_path_tempo_task_ids)
    representative_indices: set[int] = set()
    represented_paths: set[tuple[str, str, str | None]] = set()
    represented_sides: set[tuple[str, str]] = set()
    for index, config in enumerate(configs):
        path_key = (
            config.task_id,
            config.path_template,
            config.tempo_profile if config.task_id in path_tempo_tasks else None,
        )
        tiramisu_side = (
            None if config.tiramisu is None else config.tiramisu.requested_side
        )
        side_key = None if tiramisu_side is None else (config.task_id, tiramisu_side)
        if path_key not in represented_paths or (
            side_key is not None and side_key not in represented_sides
        ):
            representative_indices.add(index)
        represented_paths.add(path_key)
        if side_key is not None:
            represented_sides.add(side_key)
    task_counts = Counter(config.task_id for config in configs)
    single_case_per_task = all(count == 1 for count in task_counts.values())
    payloads = []
    snapshots = []
    for case_index, (config, case_label) in enumerate(
        zip(configs, labels, strict=True), start=1
    ):
        video_path = (
            _case_video_path(
                destination,
                config,
                single_case_per_task=single_case_per_task,
            )
            if case_index - 1 in representative_indices
            else None
        )
        payloads.append(
            _CasePayload(
                case_index=case_index,
                output_dir=str(destination),
                task_id=config.task_id,
                seed=config.seed,
                profile=config.profile,
                video_path=None if video_path is None else str(video_path),
                episode_config=config.to_dict(),
                case_label=case_label,
            )
        )
        snapshots.append(config.to_dict())
    return payloads, snapshots


def run_parallel_probes(
    output_dir: Path | None = None,
    *,
    task_ids: Sequence[str] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    profile: EpisodeProfile = "baseline",
    seed_start: int = 0,
    cases_per_task: int = 1,
    episode_configs: Sequence[MicrowaveEpisodeConfig] | None = None,
    case_labels: Sequence[str] | None = None,
    expected_path_templates: Sequence[str] | None = None,
    video_path_tempo_task_ids: Sequence[str] = (),
    stage: str = "diversity_s2",
) -> dict[str, Any]:
    """Run deterministic diversity cases in isolated worker processes."""

    if not isinstance(max_workers, int) or isinstance(max_workers, bool):
        raise TypeError("max_workers must be an integer")
    if not 1 <= max_workers <= MAX_PARALLEL_TASKS:
        raise ValueError(f"max_workers must be in [1, {MAX_PARALLEL_TASKS}]")
    if profile not in EPISODE_PROFILES:
        raise ValueError(f"unknown episode profile {profile!r}")
    if not isinstance(seed_start, int) or isinstance(seed_start, bool):
        raise TypeError("seed_start must be an integer")
    if not isinstance(cases_per_task, int) or isinstance(cases_per_task, bool):
        raise TypeError("cases_per_task must be an integer")
    if cases_per_task < 1:
        raise ValueError("cases_per_task must be positive")
    if not stage:
        raise ValueError("stage must be non-empty")
    if episode_configs is None:
        selected = _selected_task_ids(task_ids)
    else:
        if not episode_configs:
            raise ValueError("episode_configs must be non-empty")
        configured_tasks = tuple(
            dict.fromkeys(config.task_id for config in episode_configs)
        )
        selected = configured_tasks
        if task_ids is not None and _selected_task_ids(task_ids) != selected:
            raise ValueError("task_ids and episode_configs select different tasks")
    path_tempo_video_tasks = tuple(
        dict.fromkeys(
            get_task(task_id).task_id for task_id in video_path_tempo_task_ids
        )
    )
    if any(task_id not in selected for task_id in path_tempo_video_tasks):
        raise ValueError("video_path_tempo_task_ids must be selected tasks")
    destination = default_output_dir() if output_dir is None else Path(output_dir)
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise FileExistsError(f"batch output path is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "videos").mkdir()
    payloads, snapshots = _make_payloads(
        destination,
        selected,
        profile=profile,
        seed_start=seed_start,
        cases_per_task=cases_per_task,
        episode_configs=episode_configs,
        case_labels=case_labels,
        video_path_tempo_task_ids=path_tempo_video_tasks,
    )
    actual_workers = min(max_workers, len(payloads))
    expected_templates = (
        tuple(expected_path_templates)
        if expected_path_templates is not None
        else (("reference",) if profile == "baseline" else PATH_TEMPLATES)
    )
    _write_jsonl(destination / "episode_configs.jsonl", snapshots)
    _write_json(
        destination / "config_snapshot.json",
        {
            "task": "microwave",
            "stage": stage,
            "profile": profile,
            "seed_start": seed_start,
            "cases_per_task": cases_per_task,
            "minimum_success_rate": MINIMUM_SUCCESS_RATE,
            "selected_task_ids": list(selected),
            "expected_path_templates": list(expected_templates),
            "parallelism": {
                "requested_max_workers": max_workers,
                "actual_workers": actual_workers,
                "hard_limit": MAX_PARALLEL_TASKS,
            },
            "video_contract": {
                "camera_roles_left_to_right": list(CAMERA_ROLES),
                "selection": "first case per task/path and tiramisu side",
                "path_tempo_task_ids": list(path_tempo_video_tasks),
            },
        },
    )
    started = perf_counter()
    rows: list[dict[str, Any]] = []

    def record(result: tuple[int, dict[str, Any]]) -> None:
        _index, row = result
        rows.append(row)
        print(
            f"completed={len(rows):04d}/{len(payloads):04d} "
            f"task={row['task_id']} seed={row['seed']} passed={row['passed']}",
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
    task_groups = _group_summary(rows, ("task_id",))
    path_groups = _group_summary(rows, ("task_id", "path_template"))
    tiramisu_groups = _group_summary(rows, ("task_id", "tiramisu_side"))
    observed_templates = {
        (row["task_id"], row["episode_config"]["path_template"]) for row in rows
    }
    missing_path_coverage = [
        {"task_id": task_id, "path_template": template}
        for task_id in selected
        for template in expected_templates
        if (task_id, template) not in observed_templates
    ]
    failures = Counter(
        row["failure_category"] for row in rows if row["failure_category"] is not None
    )
    safety_passed = all(bool(row["safety_passed"]) for row in rows)
    rates_passed = all(
        group["passed"] for group in (*task_groups, *path_groups, *tiramisu_groups)
    )
    video_rows = [row for row in rows if row["video"]["required"]]
    observed_video_cells = {
        (
            row["task_id"],
            row["episode_config"]["path_template"],
            row["episode_config"]["tempo_profile"],
        )
        for row in video_rows
    }
    missing_video_path_tempo_coverage = [
        {
            "task_id": task_id,
            "path_template": template,
            "tempo_profile": tempo,
        }
        for task_id in path_tempo_video_tasks
        for template in expected_templates
        for tempo in TEMPO_PROFILES
        if (task_id, template, tempo) not in observed_video_cells
    ]
    videos_passed = all(row["video"]["decode_ok"] for row in video_rows)
    automatic_checks_passed = bool(
        rows
        and safety_passed
        and rates_passed
        and videos_passed
        and not missing_path_coverage
        and not missing_video_path_tempo_coverage
    )
    failure_summary = {
        "categories": dict(sorted(failures.items())),
        "failed_cases": [
            {
                "case_index": row["case_index"],
                "task_id": row["task_id"],
                "seed": row["seed"],
                "category": row["failure_category"],
                "error": row["probe"].get("error"),
            }
            for row in rows
            if not row["passed"]
        ],
    }
    _write_json(destination / "failure_summary.json", failure_summary)
    report = {
        "task": "microwave",
        "stage": stage,
        "profile": profile,
        "seed_start": seed_start,
        "cases_per_task": cases_per_task,
        "selected_task_ids": list(selected),
        "parallelism": {
            "requested_max_workers": max_workers,
            "actual_workers": actual_workers,
            "hard_limit": MAX_PARALLEL_TASKS,
        },
        "elapsed_duration_s": perf_counter() - started,
        "minimum_success_rate": MINIMUM_SUCCESS_RATE,
        "automatic_checks_passed": automatic_checks_passed,
        "execution_checks_passed": automatic_checks_passed,
        "safety_checks_passed": safety_passed,
        "success_rate_checks_passed": rates_passed,
        "video_checks_passed": videos_passed,
        "manual_review_status": "required",
        "next_stage_allowed": False,
        "counts": {
            "attempts_passed": sum(bool(row["passed"]) for row in rows),
            "attempts_total": len(rows),
            "videos_decoded": sum(
                bool(row["video"]["decode_ok"]) for row in video_rows
            ),
            "videos_total": len(video_rows),
        },
        "group_metrics": {
            "tasks": task_groups,
            "paths": path_groups,
            "tiramisu_sides": tiramisu_groups,
        },
        "missing_path_coverage": missing_path_coverage,
        "missing_video_path_tempo_coverage": missing_video_path_tempo_coverage,
        "videos": {str(row["case_index"]): row["video"]["path"] for row in video_rows},
        "failure_categories": failure_summary["categories"],
        "failed_cases": failure_summary["failed_cases"],
        "evidence": {
            "config_snapshot": "config_snapshot.json",
            "episode_configs": "episode_configs.jsonl",
            "results": "results.jsonl",
            "failure_summary": "failure_summary.json",
        },
    }
    _write_json(destination / "validation_report.json", report)
    return report


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "MAX_PARALLEL_TASKS",
    "MINIMUM_SUCCESS_RATE",
    "default_output_dir",
    "run_parallel_probes",
    "task_video_path",
]
