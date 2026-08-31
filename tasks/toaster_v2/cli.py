"""Command-line entry points for toaster_v2 catalog, fit, probe, and alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tasks.toaster_v2.alignment.run import (
    ALIGN_SCOPES,
    DEFAULT_MAX_WORKERS,
    MAX_PARALLEL_CASES,
)
from tasks.toaster_v2.ids import LAYOUT_IDS, TASK_IDS, TRAJECTORY_SAMPLE_COUNT


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.toaster_v2")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="validate and print dataset-aligned task0-task9")
    commands.add_parser("baseline", help="print the ten first-alignment cells")
    commands.add_parser(
        "covered",
        help="print every real-dataset cell and the sampled trajectories",
    )
    commands.add_parser(
        "fit",
        help="analytic layout-shift guess from baseline-clip anchors (no physics)",
    )

    probe = commands.add_parser("probe", help="replay one real clip onto a frozen layout")
    probe.add_argument("--task", choices=TASK_IDS, required=True)
    probe.add_argument("--layout", type=int, choices=LAYOUT_IDS, required=True)
    probe.add_argument(
        "--episode",
        type=int,
        help="real-clip episode; default is the cell's reference clip",
    )
    probe.add_argument("--output", type=Path)

    align = commands.add_parser(
        "align",
        help="replay selected cells; skip S2, this is the sim-real gate",
    )
    align.add_argument(
        "--scope",
        choices=ALIGN_SCOPES,
        default="baseline",
        help="baseline: ten first-alignment cells; covered: every real-dataset cell",
    )
    align.add_argument(
        "--task",
        choices=TASK_IDS,
        action="append",
        help="restrict to these dataset task ids (default: the chosen scope)",
    )
    align.add_argument(
        "--layout",
        type=int,
        choices=LAYOUT_IDS,
        action="append",
        help="restrict to these layouts (default: every layout)",
    )
    align.add_argument(
        "--trajectories",
        type=int,
        metavar="N",
        help=(
            "distinct real clips per cell "
            f"(default: 1 for baseline, {TRAJECTORY_SAMPLE_COUNT} for covered)"
        ),
    )
    align.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_CASES + 1),
        default=DEFAULT_MAX_WORKERS,
        help=f"maximum parallel cases (default: {DEFAULT_MAX_WORKERS})",
    )
    align.add_argument("--output-dir", type=Path)
    align.add_argument(
        "--no-video",
        action="store_true",
        help="skip three-view recording",
    )
    align.add_argument(
        "--variant-dir",
        type=Path,
        help=(
            "extra-clip directory (default: baked clean variants). "
            "Pass a full export to measure completeness, not cleanliness."
        ),
    )
    screen = commands.add_parser(
        "screen",
        help="filter completeness-passers in the baked clean pool by 3.7 diagnostics",
    )
    screen.add_argument(
        "--summary",
        type=Path,
        required=True,
        help="alignment summary.json (completeness run)",
    )
    screen.add_argument("--output-dir", type=Path)
    segments = commands.add_parser(
        "segments",
        help="cut clean-pool clips into primitive segments and index them",
    )
    segments.add_argument(
        "--summary",
        type=Path,
        required=True,
        help="alignment summary.json (completeness run)",
    )
    segments.add_argument("--output-dir", type=Path)
    stitch = commands.add_parser(
        "stitch",
        help="same-task task3/task4 segment swap: contact replay, joint-space bridge",
    )
    stitch.add_argument(
        "--segments",
        type=Path,
        required=True,
        help="segments.jsonl from the inventory command",
    )
    stitch.add_argument("--output-dir", type=Path)
    stitch.add_argument(
        "--task",
        choices=("task3", "task4"),
        action="append",
        help="restrict to these tasks (default: task3 and task4)",
    )
    stitch.add_argument(
        "--layout",
        type=int,
        choices=LAYOUT_IDS,
        action="append",
        help="restrict to these layouts (default: every layout)",
    )
    stitch.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_CASES + 1),
        default=DEFAULT_MAX_WORKERS,
        help=f"maximum parallel cases (default: {DEFAULT_MAX_WORKERS})",
    )
    stitch.add_argument("--limit", type=int, metavar="N", help="cap total stitched jobs")
    stitch.add_argument(
        "--per-cell",
        type=int,
        metavar="N",
        help="cap stitched jobs per layout/task cell",
    )
    stitch.add_argument(
        "--dry-run",
        action="store_true",
        help="write the plan without running physics",
    )
    stitch.add_argument(
        "--video",
        action="store_true",
        help="record three-view previews (off by default)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "catalog":
        from tasks.toaster_v2.catalog import catalog_payload, validate_catalog

        errors = validate_catalog()
        if errors:
            raise SystemExit("\n".join(errors))
        print(json.dumps(catalog_payload(), ensure_ascii=False, indent=2))
    elif args.command == "baseline":
        from tasks.toaster_v2.catalog import baseline_cases
        from tasks.toaster_v2.ids import REAL_DATASET_QUOTA, quota_total

        payload = {
            "quota_total": quota_total(),
            "baseline_cases": [
                {
                    "layout_id": layout_id,
                    "task_id": task_id,
                    "quota": int(REAL_DATASET_QUOTA[layout_id][task_id]),
                }
                for layout_id, task_id in baseline_cases()
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.command == "covered":
        from tasks.toaster_v2.alignment.run import describe_alignment_plan

        print(
            json.dumps(
                describe_alignment_plan(
                    scope="covered",
                    trajectories=TRAJECTORY_SAMPLE_COUNT,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "fit":
        from tasks.toaster_v2.alignment.fit import fit_payload

        print(json.dumps(fit_payload(), ensure_ascii=False, indent=2))
    elif args.command == "probe":
        from tasks.toaster_v2.expert.probe import run_task_probe

        try:
            result = run_task_probe(
                args.task,
                layout_id=args.layout,
                episode=args.episode,
                output_path=args.output,
                save_individual_views=args.output is not None,
            )
        except KeyError as error:
            raise SystemExit(str(error).strip('"')) from error
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        if result.get("success") is not True:
            raise SystemExit(1)
    elif args.command == "align":
        from tasks.toaster_v2.alignment.run import run_alignment

        if args.trajectories is not None and args.trajectories < 1:
            raise SystemExit("trajectories must be positive")
        report = run_alignment(
            args.output_dir,
            scope=args.scope,
            trajectories=args.trajectories,
            task_ids=args.task,
            layout_ids=args.layout,
            max_workers=args.max_workers,
            record_video=not args.no_video,
            variant_dir=args.variant_dir,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if not report["automatic_checks_passed"]:
            raise SystemExit(1)
    elif args.command == "screen":
        from tasks.toaster_v2.alignment.screen import run_screen

        report = run_screen(args.summary, output_dir=args.output_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    elif args.command == "segments":
        from tasks.toaster_v2.alignment.inventory import run_inventory

        report = run_inventory(args.summary, output_dir=args.output_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    elif args.command == "stitch":
        from tasks.toaster_v2.alignment.stitch import run_stitch

        if args.limit is not None and args.limit < 1:
            raise SystemExit("limit must be positive")
        if args.per_cell is not None and args.per_cell < 1:
            raise SystemExit("per-cell must be positive")
        report = run_stitch(
            args.segments,
            output_dir=args.output_dir,
            task_ids=args.task,
            layout_ids=args.layout,
            max_workers=args.max_workers,
            record_video=args.video,
            per_cell=args.per_cell,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if report["planned"] == 0:
            raise SystemExit("no same-task stitch plans")


__all__ = ["main"]
