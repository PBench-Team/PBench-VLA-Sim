"""Production command-line entry point for DESK01 v2 collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.desk01_v2")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="collect the frozen D1-D5 plan")
    collect.add_argument("--output-root", type=Path, required=True)
    collect.add_argument("--scene")
    collect.add_argument("--task", type=int)
    collect.add_argument("--workers", type=int, default=1)
    collect.add_argument("--no-preview-videos", action="store_true")
    collect.add_argument("--expert-hz", type=int, choices=(25, 50), default=50)
    collect.add_argument("--dataset-fps", type=int, choices=(25, 50), default=50)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if (args.scene is None) != (args.task is None):
        parser.error("--scene and --task must be provided together")
    if args.workers <= 0:
        parser.error("--workers must be positive")

    if args.scene is None:
        from tasks.desk01_v2.collection.runner import collect_all

        result = collect_all(
            args.output_root,
            workers=args.workers,
            no_preview_videos=args.no_preview_videos,
            expert_hz=args.expert_hz,
            dataset_fps=args.dataset_fps,
        )
    else:
        if args.workers != 1:
            parser.error("--workers is only supported for full collection")
        from tasks.desk01_v2.collection.runner import collect_task

        result = collect_task(
            args.output_root,
            args.scene,
            args.task,
            no_preview_videos=args.no_preview_videos,
            expert_hz=args.expert_hz,
            dataset_fps=args.dataset_fps,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


__all__ = ["main"]
