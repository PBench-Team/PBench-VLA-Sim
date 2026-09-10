"""Command-line entrypoint for PBench evaluation."""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Sequence
from pathlib import Path

from .config import load_config
from .pbench.layouts import selected_trials
from .pbench.rules import ROUNDS, SUITE_ID, TASK_IDS
from .simulation.control import ACTION_INTERPOLATION_MODES, ARM_DYNAMICS_MODES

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
    benchmark.add_argument("--execute-horizon", type=int, default=8)
    benchmark.add_argument("--action-ema-alpha", type=float, default=1.0)
    benchmark.add_argument(
        "--action-interpolation",
        choices=ACTION_INTERPOLATION_MODES,
        default="hold",
        help="hold: 一个动作保持 40 ms（默认，历史语义）；"
        "linear: 前 20 ms 发本动作、后 20 ms 发与下一动作的中点，"
        "按线性斜坡假设去补采集端那个没进数据集的 50 Hz 控制值",
    )
    benchmark.add_argument(
        "--arm-dynamics",
        choices=ARM_DYNAMICS_MODES,
        default="eval",
        help="eval: 用评测场景资产里的机械臂参数（默认）；"
        "collect: 换成该任务采集时用的那一套。只有 desk01_v2（1-2 / 1-3）不同",
    )
    benchmark.add_argument("--inference-seed", type=int, default=42)
    benchmark.add_argument("--response-timeout", type=float, default=300.0)
    destinations = benchmark.add_mutually_exclusive_group()
    destinations.add_argument("--output-dir", type=Path)
    destinations.add_argument("--resume", type=Path)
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
    if args.inference_seed < 0:
        parser.error("--inference-seed must be non-negative")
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


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ["MUJOCO_GL"] = "egl"
    from .evaluation.benchmark import run_evaluation

    run_evaluation(args, load_config(args.config))


if __name__ == "__main__":
    main()
