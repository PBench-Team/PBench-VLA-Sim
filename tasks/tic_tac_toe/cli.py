"""Command-line entry points for the tic-tac-toe task catalog."""

from __future__ import annotations

import argparse
import json


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.tic_tac_toe")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="validate and print unique-best state counts")
    web = commands.add_parser("web", help="serve the read-only state browser")
    web.add_argument("--port", type=int, default=8000)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "catalog":
        from tasks.tic_tac_toe.catalog import build_stats, validate_catalog

        errors = validate_catalog()
        if errors:
            raise SystemExit("\n".join(errors))
        print(json.dumps(build_stats(), ensure_ascii=False, indent=2))
    elif args.command == "web":
        from tasks.tic_tac_toe.web.server import serve

        serve(port=args.port)


__all__ = ["main"]
