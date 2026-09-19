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
from tasks.toaster_v2.replay.compose import BRIDGE_MODES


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
        help="score completeness-passers with 3.7 diagnostics; flags do not block collection",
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
        help="cut completeness clips into primitive segments and index them",
    )
    segments.add_argument(
        "--summary",
        type=Path,
        required=True,
        help="alignment summary.json (completeness run)",
    )
    segments.add_argument("--output-dir", type=Path)
    segments.add_argument(
        "--variant-dir",
        type=Path,
        help="extra-clip directory (default: baked variants / TOASTER_V2_VARIANT_DIR)",
    )
    stitch = commands.add_parser(
        "stitch",
        help="stitch usable segments (cross-task, task5/task6, one-step promote)",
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
        choices=TASK_IDS,
        action="append",
        help="restrict to these tasks (default: task3-task6 plus one-step promote)",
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
    stitch.add_argument(
        "--variant-dir",
        type=Path,
        help="extra-clip directory (default: baked variants / TOASTER_V2_VARIANT_DIR)",
    )
    stitch.add_argument(
        "--same-task",
        action="store_true",
        help="only use segments whose mother clip is the target task",
    )
    stitch.add_argument(
        "--foreign-only",
        action="store_true",
        help="drop combos whose every segment comes from the target task",
    )
    stitch.add_argument(
        "--bridge",
        choices=BRIDGE_MODES,
        default="direct",
        help="transition strategy; native preserves the mother clip's approach",
    )
    stitch.add_argument(
        "--linked-only",
        action="store_true",
        help="only keep combinations with consecutive steps from one mother clip",
    )
    stitch.add_argument(
        "--relax-pre",
        action="store_true",
        help="match only the pre-state mechanisms each primitive touches",
    )
    stitch.add_argument(
        "--no-promote",
        action="store_true",
        help="do not promote foreign one-step segments into single-step tasks",
    )
    perturb = commands.add_parser(
        "perturb",
        help="replay millimetre-scale task-space variants of successful real clips",
    )
    perturb.add_argument("--screen", type=Path, required=True)
    perturb.add_argument("--output-dir", type=Path)
    perturb.add_argument(
        "--task", choices=TASK_IDS, action="append", help="restrict task ids"
    )
    perturb.add_argument(
        "--layout", type=int, choices=LAYOUT_IDS, action="append"
    )
    perturb.add_argument("--magnitude-mm", type=float, default=2.0)
    perturb.add_argument("--sources-per-cell", type=int, default=1)
    perturb.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_CASES + 1),
        default=DEFAULT_MAX_WORKERS,
    )
    perturb.add_argument("--video", action="store_true")
    perturb.add_argument("--variant-dir", type=Path)
    collect = commands.add_parser(
        "collect",
        help="replay successful whole and validated synthetic clips into LeRobot v2.1",
    )
    collect.add_argument(
        "--screen",
        type=Path,
        help="screen.json (default: the frozen candidate library in tasks/toaster_v2/data/candidates)",
    )
    collect.add_argument(
        "--stitch",
        type=Path,
        action="append",
        help="stitch or perturb summary.json; repeat to merge synthetic runs "
        "(default: the frozen candidate library)",
    )
    collect.add_argument("--output-dir", type=Path)
    collect.add_argument(
        "--task",
        choices=TASK_IDS,
        action="append",
        help="restrict to these dataset task ids",
    )
    collect.add_argument(
        "--layout",
        type=int,
        choices=LAYOUT_IDS,
        action="append",
        help="restrict to these layouts",
    )
    collect.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_CASES + 1),
        default=DEFAULT_MAX_WORKERS,
        help=f"maximum parallel episodes (default: {DEFAULT_MAX_WORKERS})",
    )
    collect.add_argument("--limit", type=int, metavar="N", help="cap planned episodes")
    collect.add_argument(
        "--dry-run",
        action="store_true",
        help="write the plan without running physics",
    )
    collect.add_argument(
        "--no-preview",
        action="store_true",
        help="skip the tiled preview mp4",
    )
    collect.add_argument(
        "--clean-only",
        action="store_true",
        help="only collect clips that pass every 3.7 quality gate",
    )
    collect.add_argument(
        "--verify-actions",
        action="store_true",
        help="reject clips whose recorded pos_action cannot complete the task",
    )
    collect.add_argument(
        "--tiered",
        action="store_true",
        help=(
            "keep every clip that completes the task and rank it: clean+replayable, "
            "replayable, clean, complete; spreads mother trajectories inside a tier"
        ),
    )
    collect.add_argument(
        "--variant-dir",
        type=Path,
        help="extra-clip directory (default: the frozen 430 条母轨迹 full_export)",
    )
    collect.add_argument(
        "--survey",
        action="store_true",
        help=(
            "judge and rank every candidate but write no dataset: no camera "
            "render, no video, only trials.jsonl and the tier histogram"
        ),
    )
    collect.add_argument("--expert-hz", type=int, choices=(25, 50), default=50)
    collect.add_argument("--dataset-fps", type=int, choices=(25, 50), default=50)
    pack = commands.add_parser(
        "pack-staging",
        help="merge already-written staging episodes into one LeRobot v2.1 dataset",
    )
    pack.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="collection_plan.json from a collect run",
    )
    pack.add_argument(
        "--staging",
        type=Path,
        action="append",
        required=True,
        help="staging root containing per-candidate episode dirs; repeat to merge",
    )
    pack.add_argument("--output-dir", type=Path, required=True)
    pack.add_argument(
        "--no-preview",
        action="store_true",
        help="skip copying tiled preview mp4s",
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

        report = run_inventory(
            args.summary,
            output_dir=args.output_dir,
            variant_dir=args.variant_dir,
        )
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
            variant_dir=args.variant_dir,
            same_task=args.same_task,
            relaxed=args.relax_pre,
            promote=not args.no_promote,
            require_foreign=args.foreign_only,
            bridge=args.bridge,
            linked_only=args.linked_only,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if report["planned"] == 0:
            raise SystemExit("no stitch plans")
    elif args.command == "perturb":
        from tasks.toaster_v2.alignment.perturb import run_perturb

        if args.magnitude_mm <= 0.0:
            raise SystemExit("magnitude-mm must be positive")
        if args.sources_per_cell < 1:
            raise SystemExit("sources-per-cell must be positive")
        report = run_perturb(
            args.screen,
            output_dir=args.output_dir,
            task_ids=args.task,
            layout_ids=args.layout,
            magnitude_mm=args.magnitude_mm,
            sources_per_cell=args.sources_per_cell,
            max_workers=args.max_workers,
            record_video=args.video,
            variant_dir=args.variant_dir,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if report["planned"] == 0:
            raise SystemExit("no perturbation jobs")
    elif args.command == "collect":
        from tasks.toaster_v2.collection.plan import (
            FROZEN_SCREEN,
            frozen_stitch_paths,
        )
        from tasks.toaster_v2.collection.runner import run_collect
        from tasks.toaster_v2.replay.clips import FULL_EXPORT_DIR

        if args.limit is not None and args.limit < 1:
            raise SystemExit("limit must be positive")
        screen_path = args.screen or FROZEN_SCREEN
        stitch_path = args.stitch or list(frozen_stitch_paths())
        variant_dir = args.variant_dir or FULL_EXPORT_DIR
        report = run_collect(
            screen_path,
            output_dir=args.output_dir,
            stitch_path=stitch_path,
            layout_ids=args.layout,
            task_ids=args.task,
            max_workers=args.max_workers,
            limit=args.limit,
            dry_run=args.dry_run,
            save_preview=not args.no_preview,
            variant_dir=variant_dir,
            survey=args.survey,
            expert_hz=args.expert_hz,
            dataset_fps=args.dataset_fps,
            clean_only=args.clean_only,
            verify_actions=args.verify_actions,
            tiered=args.tiered,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if args.dry_run:
            return
        if report["planned"] == 0:
            raise SystemExit("no collectable clips")
        if not report["automatic_checks_passed"]:
            raise SystemExit(1)
    elif args.command == "pack-staging":
        from tasks.toaster_v2.collection.plan import load_plan
        from tasks.toaster_v2.collection.runner import pack_from_staging

        payload = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        stitch = payload.get("stitch_path")
        if isinstance(stitch, str):
            stitch_paths = [Path(stitch)]
        elif stitch:
            stitch_paths = [Path(path) for path in stitch]
        else:
            stitch_paths = None
        plan = load_plan(
            Path(payload["screen_path"]),
            stitch_paths,
            clean_only=bool(payload.get("clean_only", False)),
        )
        report = pack_from_staging(
            plan,
            output_dir=args.output_dir,
            staging_roots=args.staging,
            save_preview=not args.no_preview,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if report["successful_episodes"] == 0:
            raise SystemExit("no staged episodes")
        if not report["automatic_checks_passed"]:
            raise SystemExit(1)


__all__ = ["main"]
