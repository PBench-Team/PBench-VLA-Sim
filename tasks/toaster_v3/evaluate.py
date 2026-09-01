"""Run a furniture-pose policy on a toaster_v2 alignment slice."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from tasks.toaster_v2.alignment.run import (
    ALIGN_SCOPES,
    describe_alignment_plan,
    iter_alignment_jobs,
)
from tasks.toaster_v2.ids import TRAJECTORY_SAMPLE_COUNT
from tasks.toaster_v3.bread import BreadShift
from tasks.toaster_v3.pose import PoseShift
from tasks.toaster_v3.probe import POLICIES, bread_for_policy, pose_for_policy

TASK_NAME = "toaster_v3"
DEFAULT_MAX_WORKERS = 32
MAX_PARALLEL_CASES = 48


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


def _init_egl_worker() -> None:
    """Pin each worker to one of TOASTER_V3_EGL_DEVICES (comma-separated)."""

    import os

    raw = os.environ.get("TOASTER_V3_EGL_DEVICES", "").strip()
    if not raw:
        return
    devices = [part.strip() for part in raw.split(",") if part.strip()]
    if not devices:
        return
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = devices[os.getpid() % len(devices)]


def _probe_case(
    layout_id: int,
    task_id: str,
    episode: int,
    policy: str,
    pose_payload: dict[str, Any] | None,
    bread_payload: dict[str, Any] | None,
    video_dir: str | None,
    grip_squeeze_rad: float = 0.0,
) -> dict[str, Any]:
    from tasks.toaster_v3.probe import run_task_probe

    pose = PoseShift.from_dict(pose_payload) if pose_payload is not None else None
    bread = BreadShift.from_dict(bread_payload) if bread_payload is not None else None
    output = None
    if video_dir is not None:
        output = (
            Path(video_dir)
            / f"layout{layout_id}_{task_id}_ep{episode:06d}_{policy}.mp4"
        )
    return run_task_probe(
        task_id,
        layout_id=layout_id,
        episode=episode,
        policy=policy,
        pose=pose,
        bread=bread,
        grip_squeeze_rad=grip_squeeze_rad,
        output_path=output,
        save_individual_views=False,
    )


def _poses_for_jobs(
    jobs: Sequence[tuple[int, str, int]],
    policy: str,
    pose: PoseShift | None,
    poses: Mapping[int, PoseShift] | None,
) -> dict[int, PoseShift]:
    resolved: dict[int, PoseShift] = {}
    for layout_id, _, _ in jobs:
        if layout_id in resolved:
            continue
        if poses is not None and layout_id in poses:
            resolved[layout_id] = poses[layout_id].clamped().rounded()
        else:
            resolved[layout_id] = pose_for_policy(layout_id, policy, pose)
    return resolved


def _breads_for_jobs(
    jobs: Sequence[tuple[int, str, int]],
    policy: str,
    bread: BreadShift | None,
    breads: Mapping[int, BreadShift] | None,
) -> dict[int, BreadShift]:
    resolved: dict[int, BreadShift] = {}
    for layout_id, _, _ in jobs:
        if layout_id in resolved:
            continue
        if breads is not None and layout_id in breads:
            resolved[layout_id] = breads[layout_id].clamped().rounded()
        else:
            resolved[layout_id] = bread_for_policy(layout_id, policy, bread)
    return resolved


def run_eval(
    output_dir: Path | None = None,
    *,
    policy: str = "frozen",
    scope: str = "covered",
    trajectories: int | None = None,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    pose: PoseShift | None = None,
    poses: Mapping[int, PoseShift] | None = None,
    bread: BreadShift | None = None,
    breads: Mapping[int, BreadShift] | None = None,
    grip_squeeze_rad: float = 0.0,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = True,
    suffix: str | None = None,
) -> dict[str, Any]:
    """Replay the selected cells under one policy and write a structured report."""

    if policy not in POLICIES:
        raise ValueError(f"unknown toaster_v3 policy {policy!r}")
    if trajectories is None:
        trajectories = TRAJECTORY_SAMPLE_COUNT if scope == "covered" else 1
    selected = iter_alignment_jobs(
        scope=scope,
        trajectories=trajectories,
        task_ids=task_ids,
        layout_ids=layout_ids,
    )
    if not selected:
        raise ValueError("no alignment jobs match the requested task/layout filters")
    plan = describe_alignment_plan(
        scope=scope,
        trajectories=trajectories,
        task_ids=task_ids,
        layout_ids=layout_ids,
    )
    layout_poses = _poses_for_jobs(selected, policy, pose, poses)
    layout_breads = _breads_for_jobs(selected, policy, bread, breads)
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        tag = suffix or f"{scope}_{policy}"
        output_dir = Path("artifacts/tasks/toaster_v3") / f"{stamp}_{tag}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = (output_dir / "videos") if record_video else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(int(max_workers), MAX_PARALLEL_CASES, len(selected)))
    video_arg = str(video_dir) if video_dir is not None else None
    results: dict[tuple[int, str, int], dict[str, Any]] = {}
    if workers == 1:
        for layout_id, task_id, episode in selected:
            results[(layout_id, task_id, episode)] = _probe_case(
                layout_id,
                task_id,
                episode,
                policy,
                layout_poses[layout_id].to_dict(),
                layout_breads[layout_id].to_dict(),
                video_arg,
                grip_squeeze_rad,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_egl_worker
        ) as pool:
            futures = {
                pool.submit(
                    _probe_case,
                    layout_id,
                    task_id,
                    episode,
                    policy,
                    layout_poses[layout_id].to_dict(),
                    layout_breads[layout_id].to_dict(),
                    video_arg,
                    grip_squeeze_rad,
                ): (layout_id, task_id, episode)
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
                "pose": layout_poses[layout_id].to_dict(),
                "bread": layout_breads[layout_id].to_dict(),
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
    report = {
        "task_name": TASK_NAME,
        "phase": "furniture_pose_eval",
        "policy": policy,
        "scope": scope,
        "trajectories": trajectories,
        "output_dir": str(output_dir),
        "case_count": len(selected),
        "cell_count": plan["cell_count"],
        "short_cells": plan["short_cells"],
        "passed": passed,
        "failed": len(selected) - passed,
        "automatic_checks_passed": passed == len(selected),
        "grip_squeeze_rad": float(grip_squeeze_rad),
        "poses": {
            str(layout_id): pose.to_dict() for layout_id, pose in layout_poses.items()
        },
        "breads": {
            str(layout_id): item.to_dict() for layout_id, item in layout_breads.items()
        },
        "cells": cell_rows,
        "cases": cases,
    }
    _write_json(output_dir / "summary.json", report)
    return report


def run_compare(
    output_dir: Path | None = None,
    *,
    policies: Sequence[str] | None = None,
    scope: str = "covered",
    trajectories: int | None = None,
    task_ids: Sequence[str] | None = None,
    layout_ids: Sequence[int] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    record_video: bool = False,
) -> dict[str, Any]:
    """Evaluate several policies on the same slice and tabulate pass counts."""

    selected_policies = tuple(policies) if policies is not None else (
        "open_loop",
        "frozen",
    )
    for policy in selected_policies:
        if policy not in POLICIES:
            raise ValueError(f"unknown toaster_v3 policy {policy!r}")
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/tasks/toaster_v3") / f"{stamp}_{scope}_compare"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for policy in selected_policies:
        report = run_eval(
            output_dir / policy,
            policy=policy,
            scope=scope,
            trajectories=trajectories,
            task_ids=task_ids,
            layout_ids=layout_ids,
            max_workers=max_workers,
            record_video=record_video,
        )
        rows.append(
            {
                "policy": policy,
                "passed": report["passed"],
                "failed": report["failed"],
                "case_count": report["case_count"],
                "automatic_checks_passed": report["automatic_checks_passed"],
                "output_dir": report["output_dir"],
                "poses": report["poses"],
            }
        )
    comparison = {
        "task_name": TASK_NAME,
        "phase": "furniture_pose_compare",
        "scope": scope,
        "trajectories": trajectories,
        "output_dir": str(output_dir),
        "policies": rows,
    }
    _write_json(output_dir / "summary.json", comparison)
    return comparison


def run_probe_jobs(
    specs: Sequence[tuple[int, int, str, int, dict[str, Any] | None, dict[str, Any] | None]],
    *,
    policy: str = "furniture",
    max_workers: int = DEFAULT_MAX_WORKERS,
    grip_squeeze_rad: float = 0.0,
) -> list[tuple[int, dict[str, Any]]]:
    """Run many (cell_id, layout, task, episode, pose, bread) probes in one pool."""

    if policy not in POLICIES:
        raise ValueError(f"unknown toaster_v3 policy {policy!r}")
    if not specs:
        return []
    workers = max(1, min(int(max_workers), MAX_PARALLEL_CASES, len(specs)))
    if workers == 1:
        return [
            (
                spec[0],
                _probe_case(
                    spec[1],
                    spec[2],
                    spec[3],
                    policy,
                    spec[4],
                    spec[5],
                    None,
                    grip_squeeze_rad,
                ),
            )
            for spec in specs
        ]
    rows: list[tuple[int, dict[str, Any]]] = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_egl_worker
    ) as pool:
        futures = [
            pool.submit(
                _probe_case,
                spec[1],
                spec[2],
                spec[3],
                policy,
                spec[4],
                spec[5],
                None,
                grip_squeeze_rad,
            )
            for spec in specs
        ]
        for spec, future in zip(specs, futures):
            rows.append((spec[0], future.result()))
    return rows


__all__ = [
    "ALIGN_SCOPES",
    "DEFAULT_MAX_WORKERS",
    "MAX_PARALLEL_CASES",
    "POLICIES",
    "run_compare",
    "run_eval",
    "run_probe_jobs",
]
