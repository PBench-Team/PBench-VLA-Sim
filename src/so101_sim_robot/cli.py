"""Command-line entrypoint."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Sequence

from .benchmark import CONTROL_DEFAULTS, TIC_TAC_TOE_CONTROL_DEFAULTS
from .config import load_config


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("~/.config/so101-sim-robot/deployment.yaml"),
    )
    parser.add_argument("--task", choices=("desk01", "tic_tac_toe"), default="desk01")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-gpu", type=int, action="append", default=[])
    parser.add_argument("--response-timeout", type=float, default=300.0)
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument("--output-dir", type=Path)
    destinations.add_argument("--resume", type=Path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SO101 multi-Provider simulation evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run",
        help="run or resume an automatic checkpoint train/heldout control sweep",
    )
    _common(run)
    run.add_argument("--egl-device", type=int, action="append", required=True)
    run.add_argument("--control", action="append", required=True, dest="control_specs")
    run.add_argument("--parallel-runs", type=int, required=True)
    run.add_argument(
        "--split",
        choices=("train_seen", "heldout"),
        action="append",
        dest="split_specs",
        help="evaluate only the selected split; repeat to select both",
    )
    run.add_argument("--inference-batch-size", type=int, choices=(1, 2, 4), default=1)
    run.add_argument("--inference-batch-wait-ms", type=float, default=2.0)
    run.add_argument("--episodes-per-dataset", type=int, default=25)
    run.add_argument("--selection-seed", type=int, default=42)
    run.add_argument("--test-seed-offset", type=int, default=1_000_000)
    run.add_argument("--inference-seed", type=int, default=42)
    run.add_argument("--video-policy", choices=("all", "failures", "none"), default="all")
    run.add_argument("--max-policy-steps", type=int)
    run.add_argument("--final-settle-steps", type=int)

    benchmark = subparsers.add_parser(
        "benchmark",
        help="run or resume a fixed versioned benchmark suite",
    )
    _common(benchmark)
    benchmark.add_argument("--suite", required=True)
    benchmark.add_argument("--egl-device", type=int, required=True)
    benchmark.add_argument("--execute-horizon", type=int)
    benchmark.add_argument("--action-ema-alpha", type=float)
    benchmark.add_argument("--max-policy-steps", type=int)
    benchmark.add_argument("--final-settle-steps", type=int)
    benchmark.add_argument("--inference-seed", type=int)
    return parser


def _control(value: str) -> tuple[int, float]:
    try:
        raw_horizon, raw_alpha = value.split(":", 1)
        horizon = int(raw_horizon)
        alpha = float(raw_alpha)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("control must be HORIZON:EMA_ALPHA") from error
    if horizon <= 0 or not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise argparse.ArgumentTypeError(
            "control horizon must be positive and EMA alpha finite in (0, 1]"
        )
    return horizon, alpha


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    egl_devices = [args.egl_device] if isinstance(args.egl_device, int) else args.egl_device
    if any(value < 0 for value in egl_devices):
        parser.error("EGL device ids must be non-negative")
    if any(value < 0 for value in args.model_gpu):
        parser.error("model GPU device ids must be non-negative")
    if not math.isfinite(args.response_timeout) or args.response_timeout <= 0:
        parser.error("--response-timeout must be finite and positive")
    if args.command == "run":
        if args.task == "tic_tac_toe":
            args.max_policy_steps = (
                TIC_TAC_TOE_CONTROL_DEFAULTS["max_policy_steps"]
                if args.max_policy_steps is None
                else args.max_policy_steps
            )
            args.final_settle_steps = (
                TIC_TAC_TOE_CONTROL_DEFAULTS["final_settle_steps"]
                if args.final_settle_steps is None
                else args.final_settle_steps
            )
            if (
                args.max_policy_steps
                > TIC_TAC_TOE_CONTROL_DEFAULTS["max_policy_steps"]
                or args.final_settle_steps
                > TIC_TAC_TOE_CONTROL_DEFAULTS["final_settle_steps"]
            ):
                parser.error(
                    "tic-tac-toe allows at most 250 policy steps and 25 settle steps"
                )
        else:
            args.max_policy_steps = (
                CONTROL_DEFAULTS["max_policy_steps"]
                if args.max_policy_steps is None
                else args.max_policy_steps
            )
            args.final_settle_steps = (
                CONTROL_DEFAULTS["final_settle_steps"]
                if args.final_settle_steps is None
                else args.final_settle_steps
            )
        try:
            controls = tuple(_control(value) for value in args.control_specs)
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
        if len(controls) != len(set(controls)):
            parser.error("--control values must be unique")
        args.controls = controls
        splits = tuple(args.split_specs or ("train_seen", "heldout"))
        if len(splits) != len(set(splits)):
            parser.error("--split values must be unique")
        args.splits = splits
        if args.parallel_runs <= 0:
            parser.error("--parallel-runs must be positive")
        if (
            not math.isfinite(args.inference_batch_wait_ms)
            or args.inference_batch_wait_ms < 0
        ):
            parser.error("--inference-batch-wait-ms must be finite and non-negative")
        if args.episodes_per_dataset <= 0:
            parser.error("--episodes-per-dataset must be positive")
        if args.selection_seed < 0 or args.inference_seed < 0:
            parser.error("selection and inference seeds must be non-negative")
        if args.test_seed_offset <= 0:
            parser.error("--test-seed-offset must be positive")
        if args.max_policy_steps <= 0 or args.final_settle_steps <= 0:
            parser.error("policy and settle step counts must be positive")
    else:
        for name in ("execute_horizon", "max_policy_steps", "final_settle_steps"):
            value = getattr(args, name)
            if value is not None and value <= 0:
                parser.error(f"--{name.replace('_', '-')} must be positive")
        if args.inference_seed is not None and args.inference_seed < 0:
            parser.error("--inference-seed must be non-negative")
        if args.action_ema_alpha is not None and (
            not math.isfinite(args.action_ema_alpha)
            or not 0.0 < args.action_ema_alpha <= 1.0
        ):
            parser.error("--action-ema-alpha must be finite and in (0, 1]")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ["MUJOCO_GL"] = "egl"
    egl_device = args.egl_device[0] if isinstance(args.egl_device, list) else args.egl_device
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device)
    deployment = load_config(args.config)
    if args.command == "benchmark":
        from .runner import run_evaluation

        run_evaluation(args, deployment)
    else:
        from .sweep import run_sweep

        run_sweep(args, deployment)


if __name__ == "__main__":
    main()
