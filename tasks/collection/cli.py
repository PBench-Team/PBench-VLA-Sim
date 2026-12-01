"""Command-line interface for unified production data collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tasks.collection.runner import (
    TASK_NAMES,
    CollectionRunError,
    collect_datasets,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.collection")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "collect",
        help="collect or export selected simulation datasets through one entry point",
    )
    collect.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="root directory containing desk01, tic_tac_toe, microwave, toaster_v2",
    )
    collect.add_argument(
        "--work-dir",
        type=Path,
        help="temporary shard directory (defaults to <output-dir>/.work)",
    )
    collect.add_argument(
        "--task",
        action="append",
        choices=TASK_NAMES,
        help="task family to generate; repeat as needed (default: all four)",
    )
    collect.add_argument(
        "--workers",
        type=int,
        default=8,
        help="per-task worker count (default: 8); desk01 caps at 9, tic_tac_toe at 4",
    )
    collect.add_argument("--egl-device", type=int, help="EGL device index")
    collect.add_argument(
        "--no-preview",
        action="store_true",
        help="skip preview videos where supported (desk01, microwave, toaster_v2)",
    )
    collect.add_argument("--keep-work", action="store_true")
    collect.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved collection plan without creating files",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    try:
        report = collect_datasets(
            args.output_dir,
            tasks=args.task,
            work_dir=args.work_dir,
            workers=args.workers,
            egl_device=args.egl_device,
            save_preview=not args.no_preview,
            keep_work=args.keep_work,
            dry_run=args.dry_run,
        )
    except CollectionRunError as error:
        print(json.dumps(error.report, indent=2, ensure_ascii=False))
        raise SystemExit(1) from error
    print(json.dumps(report, indent=2, ensure_ascii=False))


__all__ = ["main"]
