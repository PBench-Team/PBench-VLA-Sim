"""Command-line entry points for the tic-tac-toe task catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.tic_tac_toe")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="validate and print unique-best state counts")
    split = commands.add_parser("split", help="write the frozen D4-orbit split")
    split.add_argument("--output", type=Path, required=True)
    web = commands.add_parser("web", help="serve the read-only state browser")
    web.add_argument("--port", type=int, default=8000)
    s2 = commands.add_parser("s2", help="run canonical scene validation")
    s2.add_argument("--output-dir", type=Path, required=True)
    s2.add_argument("--settle-steps", type=int, default=250)
    s2.add_argument("--workers", type=int, default=4)
    s2.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("tasks/tic_tac_toe/data/v1_split_seed42.json"),
    )
    collect = commands.add_parser("collect", help="collect the expert dataset")
    collect.add_argument("--output-dir", type=Path, required=True)
    collect.add_argument("--split-manifest", type=Path, required=True)
    collect.add_argument("--selection", choices=("pilot", "production"), required=True)
    collect.add_argument("--max-grasp-attempts", type=int, default=2)
    collect.add_argument("--shard-index", type=int, default=0)
    collect.add_argument("--num-shards", type=int, default=1)
    collect.add_argument("--overwrite", action="store_true")
    merge = commands.add_parser("merge", help="merge completed production shards")
    merge.add_argument("--shard", type=Path, action="append", required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    merge.add_argument("--expected-episodes", type=int, default=300)
    preflight = commands.add_parser(
        "preflight", help="run the physics-only exhaustive production expert gate"
    )
    preflight.add_argument("--output-dir", type=Path, required=True)
    preflight.add_argument("--split-manifest", type=Path, required=True)
    preflight.add_argument("--shard-index", type=int, default=0)
    preflight.add_argument("--num-shards", type=int, default=1)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "catalog":
        from tasks.tic_tac_toe.catalog import build_stats, validate_catalog

        errors = validate_catalog()
        if errors:
            raise SystemExit("\n".join(errors))
        print(json.dumps(build_stats(), ensure_ascii=False, indent=2))
    elif args.command == "split":
        from tasks.tic_tac_toe.split import write_split_manifest

        manifest = write_split_manifest(args.output)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "manifest_sha256": manifest["manifest_sha256"],
                    "train_orbits": manifest["orbit_split"]["train_count"],
                    "heldout_orbits": manifest["orbit_split"]["heldout_count"],
                    "production_states": len(manifest["collection"]["production_300"]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "web":
        from tasks.tic_tac_toe.web.server import serve

        serve(port=args.port)
    elif args.command == "s2":
        from tasks.tic_tac_toe.s2 import run_s2_validation

        report = run_s2_validation(
            args.output_dir,
            split_manifest_path=args.split_manifest,
            settle_steps=args.settle_steps,
            workers=args.workers,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["automatic_checks_passed"]:
            raise SystemExit(1)
    elif args.command == "collect":
        from tasks.tic_tac_toe.expert.collection import collect
        from tasks.tic_tac_toe.expert.config import CollectionConfig

        manifest = collect(
            CollectionConfig(
                output_dir=args.output_dir,
                split_manifest=args.split_manifest,
                selection=args.selection,
                max_grasp_attempts=args.max_grasp_attempts,
                preview_every=1,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
                overwrite=args.overwrite,
            )
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.command == "merge":
        from tasks.tic_tac_toe.expert.merge import merge_shards

        manifest = merge_shards(
            args.shard,
            args.output_dir,
            expected_episodes=args.expected_episodes,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.command == "preflight":
        from tasks.tic_tac_toe.expert.preflight import run_production_preflight

        report = run_production_preflight(
            args.output_dir,
            split_manifest_path=args.split_manifest,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))


__all__ = ["main"]
