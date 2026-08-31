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


__all__ = ["main"]
