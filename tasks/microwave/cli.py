"""Command-line entry points for microwave S2 probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tasks.microwave.catalog import TASKS


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tasks.microwave")
    parser.add_argument("--task", choices=[task.task_id for task in TASKS], required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    from tasks.microwave.probe import run_task_probe

    result = run_task_probe(args.task, output_path=args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["success"] is not True:
        raise SystemExit(1)


__all__ = ["main"]
