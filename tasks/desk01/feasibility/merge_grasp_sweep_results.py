"""Merge per-shape desk01 grasp sweeps and optionally write a v2 calibration."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk01.feasibility.probe_single_grasp_sweep import (  # noqa: E402
    SHAPES,
    _admission_report,
    reliability_calibration_payload,
)


def _read_result(path: Path) -> tuple[list[str], dict[str, Any]]:
    rollout_lines: list[str] = []
    summary = None
    for line in path.read_text().splitlines():
        payload = json.loads(line)
        if set(payload) == {"summary"}:
            summary = payload["summary"]
        else:
            rollout_lines.append(line)
    if summary is None:
        raise ValueError(f"{path} has no final summary")
    return rollout_lines, summary


def _failure_stage_counts(
    rollout_lines: list[str],
    shape: str,
) -> tuple[dict[str, int], dict[str, int]]:
    top1: Counter[str] = Counter()
    candidate_attempts: Counter[str] = Counter()
    for line in rollout_lines:
        row = json.loads(line)
        if row.get("shape") != shape or "failure_stage" not in row:
            continue
        if row["failure_stage"] is not None:
            top1[row["failure_stage"]] += 1
        for attempt in row.get("candidate_attempts", []):
            if attempt["failure_stage"] is not None:
                candidate_attempts[attempt["failure_stage"]] += 1
    return dict(top1), dict(candidate_attempts)


def merge_results(paths: list[Path]) -> tuple[list[str], dict[str, Any]]:
    if not paths:
        raise ValueError("at least one input is required")
    all_rollouts: list[str] = []
    summaries = []
    rollouts_by_shape: dict[str, list[str]] = {}
    for path in paths:
        rollout_lines, summary = _read_result(path)
        all_rollouts.extend(rollout_lines)
        summaries.append(summary)
        for shape in summary["by_shape"]:
            rollouts_by_shape[shape] = rollout_lines
    reference = summaries[0]
    for summary in summaries[1:]:
        for key in (
            "schema",
            "phase",
            "seed",
            "poses_per_cell",
            "candidate_profile",
            "cell_sampling",
            "physics",
            "motion",
            "thresholds",
        ):
            if summary.get(key) != reference.get(key):
                raise ValueError(
                    f"incompatible {key}: {summary.get(key)!r} "
                    f"!= {reference.get(key)!r}"
                )
    merged = deepcopy(reference)
    merged["by_shape"] = {}
    for summary in summaries:
        overlap = set(merged["by_shape"]) & set(summary["by_shape"])
        if overlap:
            raise ValueError(f"duplicate shapes: {sorted(overlap)}")
        merged["by_shape"].update(summary["by_shape"])
    for shape, shape_summary in merged["by_shape"].items():
        top1, candidate_attempts = _failure_stage_counts(
            rollouts_by_shape[shape],
            shape,
        )
        shape_summary["top1_failure_stage_counts"] = top1
        shape_summary[
            "candidate_attempt_failure_stage_counts"
        ] = candidate_attempts
    merged["shapes"] = [
        shape for shape in SHAPES if shape in merged["by_shape"]
    ]
    if merged["phase"] == "c":
        merged["admission"] = _admission_report(merged)
        merged["all_shapes_passed"] = bool(
            len(merged["by_shape"]) == len(SHAPES)
            and all(
                item["passed"]
                for item in merged["admission"].values()
            )
        )
    return all_rollouts, merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        required=True,
        dest="inputs",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reliability-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rollouts, summary = merge_results(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(
            [
                *rollouts,
                json.dumps({"summary": summary}, ensure_ascii=False),
            ]
        )
        + "\n"
    )
    if args.reliability_output is not None:
        if summary["phase"] != "b":
            raise SystemExit(
                "--reliability-output requires phase B inputs"
            )
        calibration = reliability_calibration_payload(summary)
        args.reliability_output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.reliability_output.write_text(
            json.dumps(calibration, indent=2, ensure_ascii=False) + "\n"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
