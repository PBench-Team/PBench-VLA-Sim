"""Command-line entry points for toaster_v3 furniture-pose alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tasks.toaster_v2.ids import LAYOUT_IDS, TASK_IDS, TRAJECTORY_SAMPLE_COUNT
from tasks.toaster_v3.evaluate import (
    ALIGN_SCOPES,
    DEFAULT_MAX_WORKERS,
    MAX_PARALLEL_CASES,
    POLICIES,
)



def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.toaster_v3")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "catalog", help="print dataset-aligned task0-task9 (same cells as v2)"
    )
    commands.add_parser(
        "propose",
        help="print residual-baked and fit-baked furniture / table shifts",
    )

    probe = commands.add_parser(
        "probe", help="replay one real clip under a furniture-pose policy"
    )
    probe.add_argument("--task", choices=TASK_IDS, required=True)
    probe.add_argument("--layout", type=int, choices=LAYOUT_IDS, required=True)
    probe.add_argument("--episode", type=int)
    probe.add_argument(
        "--policy",
        choices=POLICIES,
        default="frozen",
    )
    probe.add_argument("--output", type=Path)

    eval_cmd = commands.add_parser(
        "eval", help="replay a slice under one policy (no v2 source changes)"
    )
    _add_slice_flags(eval_cmd)
    eval_cmd.add_argument(
        "--policy",
        choices=POLICIES,
        default="frozen",
    )
    eval_cmd.add_argument("--output-dir", type=Path)
    eval_cmd.add_argument("--no-video", action="store_true")
    eval_cmd.add_argument(
        "--grip-squeeze-rad",
        type=float,
        default=0.0,
        help="uniform extra jaw close (rad); 0.06 is v2's documented carry squeeze",
    )

    compare = commands.add_parser(
        "compare",
        help="run v2_control, open_loop, furniture_from_residual, furniture_from_fit",
    )
    _add_slice_flags(compare)
    compare.add_argument(
        "--policy",
        choices=POLICIES,
        action="append",
        dest="policies",
        help="subset of policies (default: the four detection policies)",
    )
    compare.add_argument("--output-dir", type=Path)
    compare.add_argument("--video", action="store_true")

    search = commands.add_parser(
        "search",
        help="joint (x, y, z) combinations in one worker pool; table may only stay or drop",
    )
    _add_slice_flags(search)
    search.add_argument("--output-dir", type=Path)
    search.add_argument("--video", action="store_true")
    search.add_argument(
        "--skip-table-z",
        action="store_true",
        help="keep SHARED_TABLE_Z_M (must be <= 0) and frozen XY; only search XY",
    )
    search.add_argument(
        "--no-bread",
        action="store_true",
        help="do not move seated slices; only toaster/container XY",
    )
    return parser


def _add_slice_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scope", choices=ALIGN_SCOPES, default="covered")
    parser.add_argument("--task", choices=TASK_IDS, action="append")
    parser.add_argument("--layout", type=int, choices=LAYOUT_IDS, action="append")
    parser.add_argument(
        "--trajectories",
        type=int,
        metavar="N",
        help=(
            "distinct real clips per cell "
            f"(default: 1 for baseline, {TRAJECTORY_SAMPLE_COUNT} for covered)"
        ),
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_CASES + 1),
        default=DEFAULT_MAX_WORKERS,
        help=f"maximum parallel cases (default: {DEFAULT_MAX_WORKERS})",
    )


def propose_payload() -> dict:
    from tasks.toaster_v2.layout import LAYOUT_RESIDUAL_M, scene_for_layout
    from tasks.toaster_v3.layout import (
        SHARED_TABLE_Z_M,
        layout_bread,
        layout_shift,
        table_z_is_shared,
    )
    from tasks.toaster_v3.pose import (
        MAX_TABLE_LOWER_M,
        MAX_TABLE_RAISE_M,
        MAX_XY_SHIFT_M,
        shift_from_fit,
        shift_from_residual,
    )

    layouts = []
    for layout_id in LAYOUT_IDS:
        scene = scene_for_layout(layout_id)
        residual = LAYOUT_RESIDUAL_M[layout_id]
        layouts.append(
            {
                "layout_id": layout_id,
                "registered_toaster_xy_m": list(scene.toaster_center_xy_m),
                "registered_container_xyz_m": list(scene.bread_box_center_m),
                "v2_tool_residual_mm": {
                    owner: [round(float(value) * 1000.0, 2) for value in residual[owner]]
                    for owner in ("toaster", "container")
                },
                "frozen": layout_shift(layout_id).to_dict(),
                "bread": layout_bread(layout_id).to_dict(),
                "furniture_from_residual": shift_from_residual(layout_id).to_dict(),
                "furniture_from_fit": shift_from_fit(layout_id).to_dict(),
            }
        )
    shared_mm = None if SHARED_TABLE_Z_M is None else round(SHARED_TABLE_Z_M * 1000.0, 2)
    return {
        "task_name": "toaster_v3",
        "policy": "shared_table_then_layout_xy",
        "note": (
            "v3 does not touch dataset actions.  One table height is shared by "
            "all five layouts and may only stay or drop.  Toaster XY and "
            "container XY are scored on button, slider, and place; a missed "
            "grasp moves the seated slice."
        ),
        "shared_table_z_mm": shared_mm,
        "table_z_is_shared": table_z_is_shared(),
        "limits_mm": {
            "xy": MAX_XY_SHIFT_M * 1000.0,
            "table_z_min": -MAX_TABLE_LOWER_M * 1000.0,
            "table_z_max": MAX_TABLE_RAISE_M * 1000.0,
        },
        "layouts": layouts,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "catalog":
        from tasks.toaster_v2.catalog import catalog_payload, validate_catalog

        errors = validate_catalog()
        if errors:
            raise SystemExit("\n".join(errors))
        payload = catalog_payload()
        payload["task_name"] = "toaster_v3"
        payload["alignment_method"] = "furniture_and_table_pose"
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.command == "propose":
        print(json.dumps(propose_payload(), ensure_ascii=False, indent=2))
    elif args.command == "probe":
        from tasks.toaster_v3.probe import run_task_probe

        try:
            result = run_task_probe(
                args.task,
                layout_id=args.layout,
                episode=args.episode,
                policy=args.policy,
                output_path=args.output,
                save_individual_views=args.output is not None,
            )
        except KeyError as error:
            raise SystemExit(str(error).strip('"')) from error
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        if result.get("success") is not True:
            raise SystemExit(1)
    elif args.command == "eval":
        from tasks.toaster_v3.evaluate import run_eval

        if args.trajectories is not None and args.trajectories < 1:
            raise SystemExit("trajectories must be positive")
        report = run_eval(
            args.output_dir,
            policy=args.policy,
            scope=args.scope,
            trajectories=args.trajectories,
            task_ids=args.task,
            layout_ids=args.layout,
            grip_squeeze_rad=args.grip_squeeze_rad,
            max_workers=args.max_workers,
            record_video=not args.no_video,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if not report["automatic_checks_passed"]:
            raise SystemExit(1)
    elif args.command == "compare":
        from tasks.toaster_v3.evaluate import run_compare

        if args.trajectories is not None and args.trajectories < 1:
            raise SystemExit("trajectories must be positive")
        report = run_compare(
            args.output_dir,
            policies=args.policies,
            scope=args.scope,
            trajectories=args.trajectories,
            task_ids=args.task,
            layout_ids=args.layout,
            max_workers=args.max_workers,
            record_video=args.video,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    elif args.command == "search":
        from tasks.toaster_v3.search import search_all_layouts, search_layout

        if args.trajectories is not None and args.trajectories < 1:
            raise SystemExit("trajectories must be positive")
        if args.layout is not None and len(args.layout) == 1:
            from tasks.toaster_v3.layout import SHARED_TABLE_Z_M

            table_z_m = SHARED_TABLE_Z_M if args.skip_table_z else None
            report = search_layout(
                args.layout[0],
                table_z_m=table_z_m,
                search_bread=not args.no_bread,
                scope=args.scope,
                trajectories=args.trajectories,
                max_workers=args.max_workers,
                record_video=args.video,
                output_dir=args.output_dir,
            )
        else:
            report = search_all_layouts(
                scope=args.scope,
                trajectories=args.trajectories,
                layout_ids=args.layout,
                max_workers=args.max_workers,
                record_video=args.video,
                output_dir=args.output_dir,
                skip_table_z=args.skip_table_z,
                search_bread=not args.no_bread,
            )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


__all__ = ["main", "propose_payload"]
