"""Command-line entry points for toaster_v2 catalog, fit, probe, and alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tasks.toaster_v2.ids import LAYOUT_IDS, TASK_IDS
from tasks.toaster_v2.alignment.run import DEFAULT_MAX_WORKERS, MAX_PARALLEL_CASES


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.toaster_v2")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="validate and print dataset-aligned task0-task9")
    commands.add_parser("baseline", help="print the ten first-alignment cells")
    commands.add_parser(
        "fit",
        help="analytic layout-shift guess from baseline-clip anchors (no physics)",
    )

    probe = commands.add_parser("probe", help="replay one real clip onto a frozen layout")
    probe.add_argument("--task", choices=TASK_IDS, required=True)
    probe.add_argument("--layout", type=int, choices=LAYOUT_IDS, required=True)
    probe.add_argument("--output", type=Path)

    align = commands.add_parser(
        "align",
        help="replay the baseline cells; skip S2, this is the sim-real gate",
    )
    align.add_argument(
        "--task",
        choices=TASK_IDS,
        action="append",
        help="restrict to these dataset task ids (default: baseline tasks)",
    )
    align.add_argument(
        "--layout",
        type=int,
        choices=LAYOUT_IDS,
        action="append",
        help="restrict to these layouts (default: every layout)",
    )
    align.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_CASES + 1),
        default=DEFAULT_MAX_WORKERS,
        help="maximum parallel cases (default: 10)",
    )
    align.add_argument("--output-dir", type=Path)
    align.add_argument(
        "--no-video",
        action="store_true",
        help="skip three-view recording",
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
    elif args.command == "fit":
        from tasks.toaster_v2.alignment.fit import fit_payload

        print(json.dumps(fit_payload(), ensure_ascii=False, indent=2))
    elif args.command == "probe":
        from tasks.toaster_v2.expert.probe import run_task_probe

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
    elif args.command == "align":
        from tasks.toaster_v2.alignment.run import run_alignment

        report = run_alignment(
            args.output_dir,
            task_ids=args.task,
            layout_ids=args.layout,
            max_workers=args.max_workers,
            record_video=not args.no_video,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if not report["automatic_checks_passed"]:
            raise SystemExit(1)


__all__ = ["main"]
