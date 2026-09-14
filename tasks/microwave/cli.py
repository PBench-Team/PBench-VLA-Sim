"""Command-line entry points for Microwave validation and collection."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tasks.microwave.batch import DEFAULT_MAX_WORKERS, MAX_PARALLEL_TASKS
from tasks.microwave.catalog import TASKS
from tasks.microwave.config import EPISODE_PROFILES

FORMAL_COLLECTION_WORKERS = 7


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.microwave")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--all",
        action="store_true",
        help="run all microwave tasks in parallel",
    )
    selection.add_argument(
        "--s2",
        action="store_true",
        help="run the frozen Microwave diversity S2 matrix",
    )
    selection.add_argument(
        "--task",
        choices=[
            alias for task in TASKS for alias in (task.task_id, task.benchmark_id)
        ],
        action="append",
        help="select a task; repeat to run a subset in parallel",
    )
    parser.add_argument("--output", type=Path, help="legacy single-task video path")
    parser.add_argument("--output-dir", type=Path, help="parallel review directory")
    parser.add_argument(
        "--profile",
        choices=EPISODE_PROFILES,
        default="baseline",
        help="episode diversity profile (default: baseline)",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="first deterministic episode seed (default: 0)",
    )
    parser.add_argument(
        "--cases-per-task",
        type=int,
        default=1,
        help="number of consecutive seeds per selected task (default: 1)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, MAX_PARALLEL_TASKS + 1),
        default=DEFAULT_MAX_WORKERS,
        help=f"maximum parallel tasks (default: {DEFAULT_MAX_WORKERS})",
    )
    return parser


def _build_collect_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.microwave collect")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--max-workers",
        type=int,
        choices=(FORMAL_COLLECTION_WORKERS,),
        required=True,
        help="formal collection requires seven parallel workers",
    )
    parser.add_argument(
        "--allow-failed-strategy-validation",
        action="store_true",
        help=(
            "start collection from complete validate-v2 evidence even when its "
            "strategy checks failed; episode and dataset gates remain unchanged"
        ),
    )
    parser.add_argument("--expert-hz", type=int, choices=(25, 50), default=50)
    parser.add_argument("--dataset-fps", type=int, choices=(25, 50), default=25)
    return parser


def _build_preflight_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.microwave preflight")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-workers",
        type=int,
        choices=(FORMAL_COLLECTION_WORKERS,),
        required=True,
        help="collection preflight requires seven parallel workers",
    )
    parser.add_argument("--expert-hz", type=int, choices=(25, 50), default=50)
    parser.add_argument("--dataset-fps", type=int, choices=(25, 50), default=25)
    return parser


def _build_validate_v2_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tasks.microwave validate-v2")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-workers",
        type=int,
        choices=(FORMAL_COLLECTION_WORKERS,),
        required=True,
        help="S3 v2 validation requires seven parallel workers",
    )
    return parser


def _run_formal_collection(
    dataset_root: Path,
    *,
    max_workers: int,
    allow_failed_strategy_validation: bool = False,
    expert_hz: int = 50,
    dataset_fps: int = 25,
) -> dict[str, Any]:
    from tasks.microwave.collection.runner import collect_all_tasks

    kwargs: dict[str, Any] = {
        "max_workers": max_workers,
        "allow_failed_strategy_validation": allow_failed_strategy_validation,
    }
    if (expert_hz, dataset_fps) != (50, 25):
        kwargs.update(expert_hz=expert_hz, dataset_fps=dataset_fps)
    return collect_all_tasks(dataset_root, **kwargs)


def _run_collection_preflight(
    output_dir: Path,
    *,
    max_workers: int,
    expert_hz: int = 50,
    dataset_fps: int = 25,
) -> dict[str, Any]:
    from tasks.microwave.collection.runner import run_collection_preflight

    kwargs: dict[str, Any] = {"max_workers": max_workers}
    if (expert_hz, dataset_fps) != (50, 25):
        kwargs.update(expert_hz=expert_hz, dataset_fps=dataset_fps)
    return run_collection_preflight(output_dir, **kwargs)


def _run_s3_v2_validation(
    output_dir: Path,
    *,
    max_workers: int,
) -> dict[str, Any]:
    from tasks.microwave.s3_v2 import run_s3_v2_validation

    return run_s3_v2_validation(output_dir, max_workers=max_workers)


def main(argv: Sequence[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["collect"]:
        collect_parser = _build_collect_parser()
        collect_args = collect_parser.parse_args(arguments[1:])
        kwargs: dict[str, Any] = {
            "max_workers": collect_args.max_workers,
            "allow_failed_strategy_validation": (
                collect_args.allow_failed_strategy_validation
            ),
        }
        if (collect_args.expert_hz, collect_args.dataset_fps) != (50, 25):
            kwargs.update(
                expert_hz=collect_args.expert_hz,
                dataset_fps=collect_args.dataset_fps,
            )
        report = _run_formal_collection(collect_args.dataset_root, **kwargs)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["automatic_checks_passed"] is not True:
            raise SystemExit(1)
        return
    if arguments[:1] == ["preflight"]:
        preflight_parser = _build_preflight_parser()
        preflight_args = preflight_parser.parse_args(arguments[1:])
        kwargs = {"max_workers": preflight_args.max_workers}
        if (preflight_args.expert_hz, preflight_args.dataset_fps) != (50, 25):
            kwargs.update(
                expert_hz=preflight_args.expert_hz,
                dataset_fps=preflight_args.dataset_fps,
            )
        report = _run_collection_preflight(preflight_args.output_dir, **kwargs)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["automatic_checks_passed"] is not True:
            raise SystemExit(1)
        return
    if arguments[:1] == ["validate-v2"]:
        validate_parser = _build_validate_v2_parser()
        validate_args = validate_parser.parse_args(arguments[1:])
        report = _run_s3_v2_validation(
            validate_args.output_dir,
            max_workers=validate_args.max_workers,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["automatic_checks_passed"] is not True:
            raise SystemExit(1)
        return
    parser = _build_parser()
    args = parser.parse_args(arguments)
    task_ids = args.task or []
    if args.cases_per_task < 1:
        parser.error("--cases-per-task must be positive")
    if args.s2:
        if args.output is not None:
            parser.error("--s2 uses --output-dir, not --output")
        from tasks.microwave.s2 import run_s2_validation

        report = run_s2_validation(
            args.output_dir,
            max_workers=args.max_workers,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["automatic_checks_passed"] is not True:
            raise SystemExit(1)
        return
    if args.output is not None:
        if (
            args.all
            or len(task_ids) != 1
            or args.output_dir is not None
            or args.cases_per_task != 1
        ):
            parser.error("--output requires one task, one case, and no --output-dir")
        from tasks.microwave.probe import run_task_probe

        result = run_task_probe(
            task_ids[0],
            output_path=args.output,
            profile=args.profile,
            seed=args.seed_start,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["execution_checks_passed"] is not True:
            raise SystemExit(1)
        return

    batch_requested = (
        args.all
        or len(task_ids) > 1
        or args.output_dir is not None
        or args.cases_per_task > 1
    )
    if batch_requested:
        from tasks.microwave.batch import run_parallel_probes

        report = run_parallel_probes(
            args.output_dir,
            task_ids=None if args.all else task_ids,
            max_workers=args.max_workers,
            profile=args.profile,
            seed_start=args.seed_start,
            cases_per_task=args.cases_per_task,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["execution_checks_passed"] is not True:
            raise SystemExit(1)
        return

    from tasks.microwave.probe import run_task_probe

    result = run_task_probe(
        task_ids[0],
        profile=args.profile,
        seed=args.seed_start,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["execution_checks_passed"] is not True:
        raise SystemExit(1)


__all__ = [
    "FORMAL_COLLECTION_WORKERS",
    "_build_collect_parser",
    "_build_parser",
    "_build_preflight_parser",
    "_build_validate_v2_parser",
    "_run_s3_v2_validation",
    "main",
]
