"""Audit or evaluate grasp candidates on exact poses from a prior sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk01.expert.executor import ExecutionConfig  # noqa: E402
from tasks.desk01.feasibility.probe_single_grasp_sweep import (  # noqa: E402
    _execute_pick_cycle,
    _load_calibration,
    _plan_pick_cycle_candidates,
    _reset_and_settle,
    make_single_block_env,
)


def recorded_poses(
    path: Path,
    shape: str,
    cell: str,
    failure_stage: str | None = None,
) -> list[dict[str, Any]]:
    poses = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (
            row.get("shape") == shape
            and row.get("cell") == cell
            and "retention_success" in row
            and (
                failure_stage is None
                or row.get("failure_stage") == failure_stage
            )
        ):
            poses.append(
                {
                    "proposal_index": row["proposal_index"],
                    "center_xy_m": row["center_xy_m"],
                    "yaw_rad": row["yaw_rad"],
                }
            )
    if not poses:
        raise ValueError(f"{path} has no scored {shape}/{cell} poses")
    return poses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-rollouts", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--failure-stage")
    parser.add_argument(
        "--planning-only",
        action="store_true",
        help="compare promoted/full planning coverage without rollouts",
    )
    parser.add_argument(
        "--close-squeeze-pct",
        type=float,
        default=ExecutionConfig.close_squeeze_pct,
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    calibration = _load_calibration(args.calibration)
    source_bytes = args.source_rollouts.read_bytes()
    poses = recorded_poses(
        args.source_rollouts,
        args.shape,
        args.cell,
        args.failure_stage,
    )
    poses = poses[args.start_index :]
    if args.limit is not None:
        poses = poses[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("")
    candidate_counts: dict[str, Counter[str]] = defaultdict(Counter)
    oracle_successes = 0
    plannable = 0
    promoted_plannable = 0
    promoted_ids = set(
        calibration["by_shape"][args.shape]["promoted_candidate_ids"]
    )

    for pose_number, pose in enumerate(poses, start=1):
        center_xy = tuple(pose["center_xy_m"])
        yaw = float(pose["yaw_rad"])
        planning_env = make_single_block_env(args.shape, center_xy, yaw)
        try:
            _reset_and_settle(planning_env, settle_frames=25)
            plans, planning_failures = _plan_pick_cycle_candidates(
                planning_env,
                profile="expanded_v2",
                cell=args.cell,
                calibration=calibration,
                allowed_candidate_ids=None,
                max_feasible_plans=None,
                include_ik_diagnostics=True,
            )
        finally:
            planning_env.close()

        promoted_plans = tuple(
            plan
            for plan in plans
            if plan.grasp.candidate_id in promoted_ids
        )
        attempts = []
        for rank, plan in enumerate(
            () if args.planning_only else plans,
            start=1,
        ):
            rollout_env = make_single_block_env(args.shape, center_xy, yaw)
            try:
                result = _execute_pick_cycle(
                    rollout_env,
                    plan,
                    settle_frames=25,
                    close_squeeze_pct=args.close_squeeze_pct,
                )
            finally:
                rollout_env.close()
            attempts.append({"rank": rank, **result})
            counts = candidate_counts[result["candidate_id"]]
            counts["attempts"] += 1
            counts["acquisition_successes"] += int(
                result["acquisition_success"]
            )
            counts["retention_successes"] += int(
                result["retention_success"]
            )

        oracle_success = (
            None
            if args.planning_only
            else any(attempt["retention_success"] for attempt in attempts)
        )
        plannable += int(bool(plans))
        promoted_plannable += int(bool(promoted_plans))
        oracle_successes += int(bool(oracle_success))
        row = {
            "shape": args.shape,
            "cell": args.cell,
            **pose,
            "planning_failures": planning_failures,
            "feasible_candidate_count": len(plans),
            "full_feasible_candidate_ids": [
                plan.grasp.candidate_id for plan in plans
            ],
            "promoted_feasible_candidate_ids": [
                plan.grasp.candidate_id for plan in promoted_plans
            ],
            "oracle_retention_success": oracle_success,
            "candidate_attempts": attempts,
        }
        with args.output.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"shape={args.shape} cell={args.cell} "
            f"pose={pose_number}/{len(poses)} "
            f"plans={len(plans)} promoted={len(promoted_plans)} "
            f"oracle_retention={oracle_success}",
            flush=True,
        )

    summary = {
        "schema": "desk01_recorded_grasp_candidate_probe_v1",
        "shape": args.shape,
        "cell": args.cell,
        "source_rollouts": str(args.source_rollouts.resolve()),
        "source_rollouts_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "calibration": str(args.calibration.resolve()),
        "close_squeeze_pct": args.close_squeeze_pct,
        "start_index": args.start_index,
        "failure_stage": args.failure_stage,
        "planning_only": args.planning_only,
        "poses": len(poses),
        "plannable": plannable,
        "promoted_plannable": promoted_plannable,
        "oracle_retention_successes": (
            None if args.planning_only else oracle_successes
        ),
        "candidate_reliability": {
            candidate_id: dict(counts)
            for candidate_id, counts in sorted(candidate_counts.items())
        },
    }
    with args.output.open("a") as stream:
        stream.write(
            json.dumps({"summary": summary}, ensure_ascii=False) + "\n"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
