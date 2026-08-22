"""Unified command-line interface for DESK01 v2."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _collection_config(raw: dict[str, Any]):
    from tasks.desk01_v2.expert.config import CollectionConfig

    return CollectionConfig(
        **{
            **raw,
            "output_dir": Path(raw["output_dir"]),
            "scene_ids": tuple(raw.get("scene_ids", ())),
            "task_indices": tuple(raw.get("task_indices", ())),
        }
    )


def _config_payload(args: argparse.Namespace, **overrides: Any) -> dict[str, Any]:
    payload = {
        "output_dir": str(args.output_dir),
        "episodes": args.episodes,
        "max_attempts": args.max_attempts,
        "seed": args.seed,
        "sampling_mode": args.sampling_mode,
        "layout_id": args.layout_id,
        "object_order": args.object_order,
        "scene_ids": args.scene_ids or (),
        "task_indices": args.task_indices or (),
        "settle_steps": args.settle_steps,
        "max_grasp_attempts": args.max_grasp_attempts,
        "target_expert_success_rate": args.target_expert_success_rate,
        "minimum_reliability_samples": args.minimum_reliability_samples,
        "no_preview_videos": args.no_preview_videos,
        "overwrite": args.overwrite,
    }
    payload.update(overrides)
    return payload


def _split(total: int, workers: int) -> list[int]:
    base, remainder = divmod(total, workers)
    return [base + int(index < remainder) for index in range(workers)]


def _run_collect(args: argparse.Namespace) -> None:
    from tasks.desk01_v2.expert.collection import collect

    if args.workers == 1:
        manifest = collect(_collection_config(_config_payload(args)))
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    devices = [
        item.strip() for item in (args.egl_devices or "").split(",") if item.strip()
    ]
    if len(devices) != args.workers:
        raise ValueError("--egl-devices must provide one device per worker")
    if args.episodes < args.workers:
        raise ValueError("episodes must be at least workers")
    shard_root = args.output_dir.parent / f"{args.output_dir.name}_shards"
    if args.overwrite:
        if args.output_dir.exists():
            shutil.rmtree(args.output_dir)
        if shard_root.exists():
            shutil.rmtree(shard_root)
    if args.output_dir.exists() or shard_root.exists():
        raise FileExistsError("output or shard directory already exists")
    shard_root.mkdir(parents=True)
    episode_quotas = _split(args.episodes, args.workers)
    attempt_quotas = _split(args.max_attempts, args.workers)
    processes: list[tuple[subprocess.Popen, Any, Path]] = []
    for worker, device in enumerate(devices):
        shard = shard_root / f"shard_{worker:02d}_lerobot_v21"
        payload = _config_payload(
            args,
            output_dir=str(shard),
            episodes=episode_quotas[worker],
            max_attempts=attempt_quotas[worker],
            shard_index=worker,
            num_shards=args.workers,
            overwrite=False,
        )
        log_path = shard_root / f"worker_{worker:02d}.log"
        log = log_path.open("w")
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["MUJOCO_EGL_DEVICE_ID"] = device
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tasks.desk01_v2",
                "_worker",
                "--config-json",
                json.dumps(payload),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        processes.append((process, log, log_path))
    failures = []
    for process, log, log_path in processes:
        code = process.wait()
        log.close()
        if code:
            failures.append(f"{log_path} exited {code}")
    if failures:
        raise RuntimeError("; ".join(failures))
    from tasks.desk01_v2.expert.merge import merge_shards

    manifest = merge_shards(
        [
            shard_root / f"shard_{index:02d}_lerobot_v21"
            for index in range(args.workers)
        ],
        args.output_dir,
        expected_episodes=args.episodes,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.desk01_v2")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="validate and list the active catalog")

    probe = commands.add_parser("probe", help="run deterministic pipeline diagnostics")
    probe.add_argument("--scene", required=True)
    probe.add_argument("--task", type=int, default=0)
    probe.add_argument("--seed", type=int, default=0)
    probe.add_argument("--attempts", type=int, default=1)
    probe.add_argument("--settle-steps", type=int, default=250)
    probe.add_argument(
        "--sampling-mode",
        choices=("task_layout", "task_layout_restricted"),
        default="task_layout",
    )
    probe.add_argument("--layout-id")
    probe.add_argument(
        "--object-order",
        choices=("left_to_right",),
        default="left_to_right",
    )
    probe.add_argument("--plan-only", action="store_true")
    probe.add_argument("--max-grasp-attempts", type=int, default=2)
    probe.add_argument("--target-success-rate", type=float, default=0.80)
    probe.add_argument("--minimum-samples", type=int, default=20)
    probe.add_argument("--output", type=Path)

    collect = commands.add_parser(
        "collect", help="collect and optionally merge worker shards"
    )
    collect.add_argument("--output-dir", type=Path, required=True)
    collect.add_argument("--episodes", type=int, required=True)
    collect.add_argument("--max-attempts", type=int, required=True)
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument(
        "--sampling-mode",
        choices=("task_layout", "task_layout_restricted"),
        default="task_layout",
    )
    collect.add_argument("--layout-id")
    collect.add_argument(
        "--object-order",
        choices=("left_to_right",),
        default="left_to_right",
    )
    collect.add_argument("--scene", action="append", dest="scene_ids")
    collect.add_argument("--task", action="append", dest="task_indices", type=int)
    collect.add_argument("--settle-steps", type=int, default=250)
    collect.add_argument("--max-grasp-attempts", type=int, default=2)
    collect.add_argument("--target-expert-success-rate", type=float, default=0.80)
    collect.add_argument("--minimum-reliability-samples", type=int, default=20)
    collect.add_argument("--workers", type=int, default=1)
    collect.add_argument("--egl-devices")
    collect.add_argument("--no-preview-videos", action="store_true")
    collect.add_argument("--overwrite", action="store_true")

    collect_plan = commands.add_parser(
        "collect-plan",
        help="collect one D1-D5 task from the authoritative ordered plan",
    )
    collect_plan.add_argument("--scene", required=True)
    collect_plan.add_argument("--task", type=int, required=True)
    collect_plan.add_argument("--output-dir", type=Path, required=True)
    collect_plan.add_argument("--plan", type=Path)
    collect_plan.add_argument("--no-preview-videos", action="store_true")

    collect_all = commands.add_parser(
        "collect-all",
        help="collect all D1-D5 tasks from the authoritative plan",
    )
    collect_all.add_argument("--output-root", type=Path, required=True)
    collect_all.add_argument("--workers", type=int, default=1)
    collect_all.add_argument("--plan", type=Path)
    collect_all.add_argument("--no-preview-videos", action="store_true")

    merge = commands.add_parser("merge", help="merge completed worker shards")
    merge.add_argument("--shard", action="append", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    merge.add_argument("--expected-episodes", type=int)

    preview = commands.add_parser(
        "preview-layouts", help="render D1--D5 task-layout review sheets"
    )
    preview.add_argument("--output-dir", type=Path, required=True)
    preview.add_argument("--seed", action="append", type=int, dest="seeds")
    preview.add_argument("--settle-steps", type=int, default=250)

    return parser


def main() -> None:
    if sys.argv[1:2] == ["_worker"]:
        worker = argparse.ArgumentParser(prog="python -m tasks.desk01_v2 _worker")
        worker.add_argument("--config-json", required=True)
        args = worker.parse_args(sys.argv[2:])
        from tasks.desk01_v2.expert.collection import collect

        manifest = collect(_collection_config(json.loads(args.config_json)))
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    args = _build_parser().parse_args()
    if args.command == "catalog":
        from tasks.desk01_v2.catalog import (
            build_instruction,
            load_scenes,
            validate_catalog,
        )

        scenes = load_scenes()
        errors = validate_catalog(scenes)
        if errors:
            raise SystemExit("\n".join(errors))
        for scene in scenes:
            for index, task in enumerate(scene["tasks"]):
                print(
                    f"{scene['scene_id']}/{index}: {build_instruction(scene, task['targets'])}"
                )
    elif args.command == "probe":
        from tasks.desk01_v2.probe import run_probe

        summary = run_probe(
            scene_id=args.scene,
            task_index=args.task,
            seed=args.seed,
            attempts=args.attempts,
            settle_steps=args.settle_steps,
            sampling_mode=args.sampling_mode,
            layout_id=args.layout_id,
            object_order=args.object_order,
            plan_only=args.plan_only,
            max_grasp_attempts=args.max_grasp_attempts,
            target_success_rate=args.target_success_rate,
            minimum_samples=args.minimum_samples,
            output=args.output,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.command == "collect":
        if args.workers <= 0:
            raise ValueError("workers must be positive")
        _run_collect(args)
    elif args.command == "collect-plan":
        from tasks.desk01_v2.collection_plan import PLAN_PATH
        from tasks.desk01_v2.expert.plan_collection import collect_task_from_plan

        manifest = collect_task_from_plan(
            args.scene,
            args.task,
            args.output_dir,
            plan_path=args.plan or PLAN_PATH,
            no_preview_videos=args.no_preview_videos,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    elif args.command == "collect-all":
        from tasks.desk01_v2.collection_plan import PLAN_PATH
        from tasks.desk01_v2.expert.plan_collection import collect_all_from_plan

        summary = collect_all_from_plan(
            args.output_root,
            plan_path=args.plan or PLAN_PATH,
            workers=args.workers,
            no_preview_videos=args.no_preview_videos,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.command == "merge":
        from tasks.desk01_v2.expert.merge import merge_shards

        manifest = merge_shards(
            args.shard, args.output_dir, expected_episodes=args.expected_episodes
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    elif args.command == "preview-layouts":
        from tasks.desk01_v2.preview import render_layout_previews

        manifest = render_layout_previews(
            args.output_dir,
            seeds=tuple(args.seeds or (610000, 610001)),
            settle_steps=args.settle_steps,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))


__all__ = ["main"]
