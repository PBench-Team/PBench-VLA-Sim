"""Command-line entry points for microwave S2 probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tasks.microwave.catalog import TASKS
from tasks.microwave.batch import DEFAULT_MAX_WORKERS, MAX_PARALLEL_TASKS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.microwave")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--all",
        action="store_true",
        help="run all microwave tasks in parallel",
    )
    selection.add_argument(
        "--task",
        choices=[
            alias for task in TASKS for alias in (task.task_id, task.benchmark_id)
        ],
        action="append",
        help="select a task; repeat to run a subset in parallel",
    )
    parser.add_argument("--output", type=Path, help="legacy single-task video path")
    parser.add_argument("--output-dir", type=Path, help="parallel review directory")
    parser.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_TASKS + 1),
        default=DEFAULT_MAX_WORKERS,
        help=f"maximum parallel tasks (default: {DEFAULT_MAX_WORKERS})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    task_ids = args.task or []
    if args.output is not None:
        if args.all or len(task_ids) != 1 or args.output_dir is not None:
            parser.error(
                "--output requires exactly one --task and cannot use --output-dir"
            )
        from tasks.microwave.probe import run_task_probe

        result = run_task_probe(task_ids[0], output_path=args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["execution_checks_passed"] is not True:
            raise SystemExit(1)
        return

    batch_requested = args.all or len(task_ids) > 1 or args.output_dir is not None
    if batch_requested:
        from tasks.microwave.batch import run_parallel_probes

        report = run_parallel_probes(
            args.output_dir,
            task_ids=None if args.all else task_ids,
            max_workers=args.max_workers,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["execution_checks_passed"] is not True:
            raise SystemExit(1)
        return

    from tasks.microwave.probe import run_task_probe

    result = run_task_probe(task_ids[0])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["execution_checks_passed"] is not True:
        raise SystemExit(1)


__all__ = ["_build_parser", "main"]
