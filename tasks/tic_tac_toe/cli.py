"""Command-line entry points for the tic-tac-toe task catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.tic_tac_toe")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="validate and print unique-best state counts")
    collect = commands.add_parser("collect", help="collect the expert dataset")
    collect.add_argument("--output-dir", type=Path, required=True)
    collect.add_argument(
        "--split-manifest",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "v1_split_seed42.json",
    )
    collect.add_argument("--max-grasp-attempts", type=int, default=6)
    collect.add_argument("--shard-index", type=int, default=0)
    collect.add_argument("--num-shards", type=int, default=1)
    collect.add_argument("--limit", type=int)
    collect.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "catalog":
        from tasks.tic_tac_toe.catalog import build_stats, validate_catalog

        errors = validate_catalog()
        if errors:
            raise SystemExit("\n".join(errors))
        print(json.dumps(build_stats(), ensure_ascii=False, indent=2))
    elif args.command == "collect":
        from tasks.tic_tac_toe.expert.collection import collect
        from tasks.tic_tac_toe.expert.config import CollectionConfig

        manifest = collect(
            CollectionConfig(
                output_dir=args.output_dir,
                split_manifest=args.split_manifest,
                max_grasp_attempts=args.max_grasp_attempts,
                preview_every=1,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
                limit=args.limit,
                overwrite=args.overwrite,
            )
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))


__all__ = ["main"]
