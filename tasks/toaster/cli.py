"""Command-line entry points for the toaster subtask catalog and S2 gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tasks.toaster.catalog import TASKS
from tasks.toaster.layout import LAYOUT_IDS
from tasks.toaster.s2 import DEFAULT_MAX_WORKERS, MAX_PARALLEL_CASES


def _build_parser() -> argparse.ArgumentParser:
    task_ids = tuple(task.task_id for task in TASKS)
    parser = argparse.ArgumentParser(prog="python -m tasks.toaster")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="validate and print task0-task9")

    probe = commands.add_parser("probe", help="run one expert subtask probe")
    probe.add_argument("--task", choices=task_ids, required=True)
    probe.add_argument("--layout", type=int, choices=LAYOUT_IDS, required=True)
    probe.add_argument("--output", type=Path)

    s2 = commands.add_parser("s2", help="run static, expert, and video gates")
    s2.add_argument(
        "--task",
        choices=task_ids,
        action="append",
        help="select a task; repeat for multiple tasks (default: task0-task9)",
    )
    s2.add_argument(
        "--layout",
        type=int,
        choices=LAYOUT_IDS,
        action="append",
        help="select a layout; repeat for multiple layouts (default: every layout)",
    )
    s2.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_CASES + 1),
        default=DEFAULT_MAX_WORKERS,
        help="maximum parallel cases (default: 40)",
    )
    s2.add_argument("--output-dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "catalog":
        from tasks.toaster.catalog import catalog_payload, validate_catalog

        errors = validate_catalog()
        if errors:
            raise SystemExit("\n".join(errors))
        print(json.dumps(catalog_payload(), ensure_ascii=False, indent=2))
    elif args.command == "probe":
        from tasks.toaster.expert.probe import run_task_probe

        try:
            result = run_task_probe(
                args.task,
                layout_id=args.layout,
                output_path=args.output,
                save_individual_views=args.output is not None,
            )
        except KeyError as error:
            raise SystemExit(str(error).strip('"')) from error
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        if result.get("success") is not True:
            raise SystemExit(1)
    elif args.command == "s2":
        from tasks.toaster.s2 import run_s2_validation

        report = run_s2_validation(
            args.output_dir,
            task_ids=args.task,
            layout_ids=args.layout,
            max_workers=args.max_workers,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        passed = (
            report["selected_checks_passed"]
            if args.task is not None or args.layout is not None
            else report["automatic_checks_passed"]
        )
        if not passed:
            raise SystemExit(1)


__all__ = ["main"]
