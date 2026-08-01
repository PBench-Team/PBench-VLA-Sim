"""Launch independent desk01 collection shards and merge them on success."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk01.expert.merge_shards import merge_shards  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument(
        "--egl-devices",
        required=True,
        help="comma-separated EGL device ids; one explicitly allocated device per worker",
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--max-attempts", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", action="append", dest="scene_ids")
    parser.add_argument(
        "--task-index",
        action="append",
        dest="task_indices",
        type=int,
    )
    parser.add_argument("--settle-steps", type=int, default=250)
    parser.add_argument("--max-grasp-attempts", type=int, default=2)
    parser.add_argument(
        "--target-expert-success-rate",
        type=float,
        default=0.80,
    )
    parser.add_argument("--minimum-reliability-samples", type=int, default=20)
    parser.add_argument(
        "--sampling-mode",
        choices=("initial_clearance_guided", "full_table"),
        default="initial_clearance_guided",
    )
    parser.add_argument(
        "--inter-object-transition",
        choices=("return_to_transit", "continuous"),
        default="return_to_transit",
    )
    parser.add_argument("--balanced-difficulty", action="store_true")
    parser.add_argument("--no-preview-videos", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.workers < 2:
        parser.error("--workers must be at least 2; use collect.py for one worker")
    if args.episodes < args.workers:
        parser.error("--episodes must be at least --workers")
    if args.max_attempts < args.episodes:
        parser.error("--max-attempts must be >= --episodes")
    devices = (
        []
        if args.egl_devices is None
        else [item.strip() for item in args.egl_devices.split(",") if item.strip()]
    )
    if len(devices) != args.workers:
        parser.error("--egl-devices must contain exactly one id per worker")
    args.egl_devices = devices
    return args


def split_quota(total: int, workers: int) -> list[int]:
    base, remainder = divmod(total, workers)
    return [base + int(index < remainder) for index in range(workers)]


def _append_repeated(command: list[str], flag: str, values) -> None:
    if values is None:
        return
    for value in values:
        command.extend([flag, str(value)])


def main() -> None:
    args = parse_args()
    shard_root = args.output_dir.parent / f"{args.output_dir.name}_shards"
    if args.overwrite:
        if args.output_dir.exists():
            shutil.rmtree(args.output_dir)
        if shard_root.exists():
            shutil.rmtree(shard_root)
    if args.output_dir.exists():
        raise SystemExit(f"output already exists: {args.output_dir}")
    if shard_root.exists():
        raise SystemExit(f"shard directory already exists: {shard_root}")
    shard_root.mkdir(parents=True)

    episode_quotas = split_quota(args.episodes, args.workers)
    attempt_quotas = split_quota(args.max_attempts, args.workers)
    processes: list[tuple[subprocess.Popen, object, Path]] = []
    started = perf_counter()
    for worker in range(args.workers):
        shard = shard_root / f"shard_{worker:02d}_lerobot_v21"
        command = [
            sys.executable,
            str(HERE / "collect.py"),
            "--episodes",
            str(episode_quotas[worker]),
            "--max-attempts",
            str(attempt_quotas[worker]),
            "--seed",
            str(args.seed),
            "--settle-steps",
            str(args.settle_steps),
            "--max-grasp-attempts",
            str(args.max_grasp_attempts),
            "--target-expert-success-rate",
            str(args.target_expert_success_rate),
            "--minimum-reliability-samples",
            str(args.minimum_reliability_samples),
            "--sampling-mode",
            args.sampling_mode,
            "--inter-object-transition",
            args.inter_object_transition,
            "--shard-index",
            str(worker),
            "--num-shards",
            str(args.workers),
            "--output-dir",
            str(shard),
        ]
        _append_repeated(command, "--scene", args.scene_ids)
        _append_repeated(command, "--task-index", args.task_indices)
        if args.balanced_difficulty:
            command.append("--balanced-difficulty")
        if args.no_preview_videos:
            command.append("--no-preview-videos")
        environment = os.environ.copy()
        environment["MUJOCO_GL"] = "egl"
        environment["MUJOCO_EGL_DEVICE_ID"] = args.egl_devices[worker]
        log_path = shard_root / f"worker_{worker:02d}.log"
        log_handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        processes.append((process, log_handle, log_path))

    failures = []
    for worker, (process, log_handle, log_path) in enumerate(processes):
        return_code = process.wait()
        log_handle.close()
        if return_code != 0:
            failures.append((worker, return_code, log_path))
    if failures:
        details = ", ".join(
            f"worker {worker} exit={code} log={path}"
            for worker, code, path in failures
        )
        raise SystemExit(
            f"parallel collection incomplete; shards preserved; {details}"
        )

    shards = [
        shard_root / f"shard_{worker:02d}_lerobot_v21"
        for worker in range(args.workers)
    ]
    merge_shards(
        shards,
        args.output_dir,
        expected_episodes=args.episodes,
    )
    elapsed = perf_counter() - started
    manifest_path = args.output_dir / "meta" / "collection_manifest.json"
    manifest = json.loads(
        manifest_path.read_text()
    )
    manifest["shard_collection_wall_time_s"] = manifest[
        "collection_wall_time_s"
    ]
    manifest["collection_wall_time_s"] = elapsed
    manifest["seconds_per_saved_episode"] = elapsed / args.episodes
    manifest["episodes_per_hour"] = args.episodes * 3600.0 / elapsed
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    reliability_warning = manifest.get("reliability_warning")
    if reliability_warning is not None:
        print(f"WARNING: {reliability_warning}", file=sys.stderr)
    print(
        f"merged {args.episodes} episodes from {args.workers} workers in "
        f"{elapsed:.1f}s ({manifest['episodes_per_hour']:.2f}/hour); "
        f"shards={shard_root} output={args.output_dir}"
        + (
            ""
            if reliability_warning is None
            else f"; WARNING: {reliability_warning}"
        )
    )


if __name__ == "__main__":
    main()


__all__ = ["split_quota"]
