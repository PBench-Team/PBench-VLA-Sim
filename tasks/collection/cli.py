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
        help="collect selected production datasets through one entry point",
    )
    collect.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="root containing desk01, microwave, tic_tac_toe, and toaster",
    )
    collect.add_argument(
        "--work-root",
        type=Path,
        help="temporary shard/evidence root (defaults beside output-root)",
    )
    collect.add_argument(
        "--task",
        action="append",
        choices=TASK_NAMES,
        help="task family to collect; repeat as needed (default: all four)",
    )
    collect.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help=(
            "per-task worker cap (default: 10); microwave caps at 7; "
            "desk01 caps at 9, tic_tac_toe at 4, toaster at 24"
        ),
    )
    collect.add_argument("--expert-hz", type=int, choices=(25, 50), default=50)
    collect.add_argument("--dataset-fps", type=int, choices=(25, 50), default=50)
    collect.add_argument("--no-preview-videos", action="store_true")
    collect.add_argument(
        "--microwave-evidence-root",
        type=Path,
        help="optional validate-v2 directory for checking a changed strategy",
    )
    collect.add_argument(
        "--allow-failed-microwave-validation",
        action="store_true",
        help="use complete microwave evidence with explicitly accepted failures",
    )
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
            args.output_root,
            tasks=args.task,
            work_root=args.work_root,
            max_workers=args.max_workers,
            expert_hz=args.expert_hz,
            dataset_fps=args.dataset_fps,
            save_preview=not args.no_preview_videos,
            microwave_evidence_root=args.microwave_evidence_root,
            allow_failed_microwave_validation=(
                args.allow_failed_microwave_validation
            ),
            dry_run=args.dry_run,
        )
    except CollectionRunError as error:
        print(json.dumps(error.report, indent=2, ensure_ascii=False))
        raise SystemExit(1) from error
    print(json.dumps(report, indent=2, ensure_ascii=False))


__all__ = ["main"]
