"""Command-line entrypoint for PBench evaluation."""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Sequence
from pathlib import Path

from .config import load_config
from .pbench.layouts import selected_trials
from .pbench.multiseed import parse_seeds
from .pbench.rules import ROUNDS, SUITE_ID, TASK_IDS

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
DEFAULT_HOME_TOLERANCE_RAD = 0.04


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SO101 PBench simulation evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)
    benchmark = subparsers.add_parser(
        "benchmark",
        help="run or resume explicit-layout PBench v1 trials",
        allow_abbrev=False,  # e.g. a stray --inference-seed must not match --inference-seeds
    )
    benchmark.add_argument(
        "--config",
        type=Path,
        default=Path("~/.config/so101-sim-robot/deployment.yaml"),
    )
    benchmark.add_argument("--suite", choices=(SUITE_ID,), required=True)
    benchmark.add_argument("--layout-file", type=Path, required=True)
    benchmark.add_argument("--provider", required=True)
    benchmark.add_argument("--checkpoint", type=Path, required=True)
    benchmark.add_argument("--model-gpu", type=int, action="append", default=[])
    benchmark.add_argument("--egl-device", type=int, action="append", required=True)
    benchmark.add_argument("--parallel-trials", type=int, default=1)
    benchmark.add_argument(
        "--inference-batch-size", type=int, choices=(1, 2, 4), default=1
    )
    benchmark.add_argument("--inference-batch-wait-ms", type=float, default=2.0)
    benchmark.add_argument(
        "--task-id", choices=TASK_IDS, action="append", dest="task_ids"
    )
    benchmark.add_argument(
        "--round", choices=ROUNDS, type=int, action="append", dest="rounds"
    )
    benchmark.add_argument("--home-tolerance", action="append", default=[])
    benchmark.add_argument("--max-duration-s", type=float)
    benchmark.add_argument("--control-hz", type=int, choices=(25, 30, 50))
    benchmark.add_argument("--execute-horizon", type=int, default=8)
    benchmark.add_argument(
        "--record-physics",
        action="store_true",
        help="Save per-step MuJoCo states, actions and contact diagnostics for replay",
    )
    benchmark.add_argument("--action-ema-alpha", type=float, default=1.0)
    benchmark.add_argument(
        "--inference-seeds",
        help="model inference seeds, e.g. 42-46, 42 or 1,7,13; one seed<N>/ run "
        "and one full score per seed (default 42-46; on --resume, omit to reuse "
        "the output's seeds)",
    )
    benchmark.add_argument("--response-timeout", type=float, default=300.0)
    destinations = benchmark.add_mutually_exclusive_group()
    destinations.add_argument("--output-dir", type=Path)
    destinations.add_argument("--resume", type=Path)
    aggregate = subparsers.add_parser(
        "aggregate",
        help="rebuild the multi-seed summary from seed<N>/ runs of an output directory",
        allow_abbrev=False,
    )
    aggregate.add_argument("output_dir", type=Path)
    aggregate.add_argument(
        "--inference-seeds",
        help="seeds to aggregate (default: multiseed.json, else all seed*/)",
    )
    return parser


def _home_tolerances(values: Sequence[str]) -> tuple[float, ...]:
    result = {name: DEFAULT_HOME_TOLERANCE_RAD for name in JOINT_NAMES}
    seen: set[str] = set()
    for raw in values:
        try:
            joint, text = raw.split("=", 1)
            name = joint
            tolerance = float(text)
        except (TypeError, ValueError) as error:
            raise argparse.ArgumentTypeError(
                "home tolerance must be JOINT=RADIANS"
            ) from error
        if name not in result:
            raise argparse.ArgumentTypeError(f"unknown home-tolerance joint {joint!r}")
        if name in seen:
            raise argparse.ArgumentTypeError(f"duplicate home tolerance for {name}")
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise argparse.ArgumentTypeError(
                "home tolerance must be finite and positive"
            )
        result[name] = tolerance
        seen.add(name)
    return tuple(result[name] for name in JOINT_NAMES)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.inference_seeds is not None:
        try:
            args.inference_seeds = parse_seeds(args.inference_seeds)
        except ValueError as error:
            parser.error(f"--inference-seeds: {error}")
    if args.command == "aggregate":
        return args
    if any(value < 0 for value in args.egl_device) or any(
        value < 0 for value in args.model_gpu
    ):
        parser.error("GPU device ids must be non-negative")
    if not args.model_gpu:
        args.model_gpu = [args.egl_device[0]]
    if args.parallel_trials <= 0:
        parser.error("--parallel-trials must be positive")
    if (
        not math.isfinite(args.inference_batch_wait_ms)
        or args.inference_batch_wait_ms < 0
    ):
        parser.error("--inference-batch-wait-ms must be finite and non-negative")
    if not math.isfinite(args.response_timeout) or args.response_timeout <= 0:
        parser.error("--response-timeout must be finite and positive")
    if args.max_duration_s is not None and (
        not math.isfinite(args.max_duration_s) or args.max_duration_s <= 0
    ):
        parser.error("--max-duration-s must be finite and positive")
    if args.execute_horizon <= 0:
        parser.error("--execute-horizon must be positive")
    if (
        not math.isfinite(args.action_ema_alpha)
        or not 0.0 < args.action_ema_alpha <= 1.0
    ):
        parser.error("--action-ema-alpha must be finite and in (0, 1]")
    if args.task_ids and len(args.task_ids) != len(set(args.task_ids)):
        parser.error("--task-id values must be unique")
    if args.rounds and len(args.rounds) != len(set(args.rounds)):
        parser.error("--round values must be unique")
    try:
        args.home_tolerances_rad = _home_tolerances(args.home_tolerance)
        args.selected_trials = selected_trials(args.task_ids, args.rounds)
    except (ValueError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    return args


def _aggregate(args: argparse.Namespace) -> None:
    from .evaluation.benchmark import write_multiseed_summary
    from .pbench.multiseed import read_manifest

    output_dir = args.output_dir.expanduser().resolve()
    seeds = args.inference_seeds or read_manifest(output_dir)
    if seeds is None:
        seeds = tuple(
            sorted(
                int(path.name[4:])
                for path in output_dir.glob("seed*")
                if path.is_dir() and path.name[4:].isdigit()
            )
        )
    if not seeds:
        raise SystemExit(f"no seed<N>/ runs under {output_dir}")
    summary = write_multiseed_summary(output_dir, tuple(seeds))
    score = summary["selected_score"]
    print(
        f"{output_dir}: seeds={list(seeds)} scores={score['scores']} "
        f"mean={score['mean']:.3f} sd={score['sd']} /{score['out_of']}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    from .evaluation.session import repository_paths

    repository_paths()
    if args.command == "aggregate":
        _aggregate(args)
        return
    os.environ["MUJOCO_GL"] = "egl"
    from .evaluation.benchmark import run_evaluation

    run_evaluation(args, load_config(args.config))


if __name__ == "__main__":
    main()
