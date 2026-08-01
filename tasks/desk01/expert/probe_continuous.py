"""Paired desk01 probe for home-transit versus continuous object transitions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk01.expert.retry import execute_with_grasp_fallback  # noqa: E402
from tasks.desk01.pipeline import prepare_episode  # noqa: E402
from tasks.desk01.planning import (  # noqa: E402
    EpisodePlan,
    PlanningFailure,
    plan_continuous_episode,
)
from tasks.desk01.scene import get_scene, make_env  # noqa: E402
from tasks.desk01.timing import (  # noqa: E402
    reliability_status,
    summarize_timings,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="C")
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--settle-steps", type=int, default=250)
    parser.add_argument("--max-grasp-attempts", type=int, default=2)
    parser.add_argument("--minimum-paired-rollouts", type=int, default=20)
    parser.add_argument(
        "--target-continuous-success-rate",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("initial_clearance_guided", "full_table"),
        default="initial_clearance_guided",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.attempts <= 0:
        parser.error("--attempts must be positive")
    if args.max_grasp_attempts <= 0:
        parser.error("--max-grasp-attempts must be positive")
    if not 1 <= args.minimum_paired_rollouts <= args.attempts:
        parser.error("--minimum-paired-rollouts must be in [1, --attempts]")
    if not 0.0 <= args.target_continuous_success_rate <= 1.0:
        parser.error("--target-continuous-success-rate must be in [0, 1]")
    return args


def _execution_counts(execution) -> dict[str, Any]:
    return {
        "top1": int(execution.top1_success),
        "success_at_2": int(execution.success_at(2)),
        "success_at_k": int(execution.success),
        "dynamic_rollouts": execution.dynamic_rollouts,
    }


def _attempt_failure_reasons(execution) -> list[str]:
    reasons = []
    for attempt in execution.attempts:
        if attempt.planning_failure is not None:
            reasons.append(f"planning:{attempt.planning_failure.reason}")
        elif attempt.execution is not None and not attempt.execution.success:
            reasons.append(attempt.execution.reject_reason or "execution_failed")
    return reasons


def main() -> None:
    args = parse_args()
    scene = get_scene(args.scene)
    targets = scene["tasks"][args.task_index]["targets"]
    rows: list[dict[str, Any]] = []
    prepared_count = 0
    paired_planned = 0
    candidate_sequence_changes = 0
    planning_failures: Counter[str] = Counter()
    failure_reasons = {
        "return_to_transit": Counter(),
        "continuous": Counter(),
    }
    totals = {
        "return_to_transit": Counter(),
        "continuous": Counter(),
    }
    path_length_delta = []

    for offset in range(args.attempts):
        seed = args.seed + offset
        prepared = prepare_episode(
            scene,
            args.task_index,
            seed,
            settle_steps=args.settle_steps,
            sampling_mode=args.sampling_mode,
        )
        row = prepared.to_dict()
        row["return_to_transit_execution"] = None
        row["continuous_plan"] = None
        row["continuous_execution"] = None
        if not prepared.success:
            rows.append(row)
            print(
                f"seed={seed} prepared=false "
                f"reason={prepared.reject_reason or '-'}"
            )
            continue

        prepared_count += 1
        assert prepared.instance is not None
        assert isinstance(prepared.plan, EpisodePlan)
        continuous_started = perf_counter()
        env = make_env(scene, instance=prepared.instance)
        try:
            continuous_plan = plan_continuous_episode(
                env,
                targets,
                prepared.plan,
            )
        finally:
            env.close()
        row["timings_s"]["continuous_planning_total"] = (
            perf_counter() - continuous_started
        )
        row["continuous_plan"] = continuous_plan.to_dict()
        if isinstance(continuous_plan, PlanningFailure):
            planning_failures[continuous_plan.reason] += 1
            rows.append(row)
            print(
                f"seed={seed} prepared=true continuous_plan=false "
                f"reason={continuous_plan.reason}"
            )
            continue

        paired_planned += 1
        baseline_candidates = tuple(
            item.grasp.candidate_id for item in prepared.plan.object_plans
        )
        continuous_candidates = tuple(
            item.grasp.candidate_id for item in continuous_plan.object_plans
        )
        candidate_sequence_changes += int(
            baseline_candidates != continuous_candidates
        )
        path_length_delta.append(
            continuous_plan.total_joint_path_length
            - prepared.plan.total_joint_path_length
        )

        baseline = execute_with_grasp_fallback(
            prepared.instance,
            targets,
            prepared.plan,
            max_grasp_attempts=args.max_grasp_attempts,
        )
        continuous = execute_with_grasp_fallback(
            prepared.instance,
            targets,
            continuous_plan,
            max_grasp_attempts=args.max_grasp_attempts,
        )
        row["return_to_transit_execution"] = baseline.to_dict()
        row["continuous_execution"] = continuous.to_dict()
        row["timings_s"].update(
            {
                f"return_to_transit_{key}": value
                for key, value in baseline.timings_s.items()
            }
        )
        row["timings_s"].update(
            {
                f"continuous_{key}": value
                for key, value in continuous.timings_s.items()
            }
        )
        totals["return_to_transit"].update(_execution_counts(baseline))
        totals["continuous"].update(_execution_counts(continuous))
        failure_reasons["return_to_transit"].update(
            _attempt_failure_reasons(baseline)
        )
        failure_reasons["continuous"].update(
            _attempt_failure_reasons(continuous)
        )
        rows.append(row)
        print(
            f"seed={seed} prepared=true continuous_plan=true "
            f"home={baseline.success_at(2)} continuous={continuous.success_at(2)}"
        )

    continuous_success_at_2 = totals["continuous"]["success_at_2"]
    reliability_target_met, reliability_warning = reliability_status(
        continuous_success_at_2,
        paired_planned,
        target=args.target_continuous_success_rate,
        minimum_samples=args.minimum_paired_rollouts,
    )
    if reliability_warning is not None:
        print(f"WARNING: {reliability_warning}", file=sys.stderr)

    def rate(mode: str, key: str) -> float:
        return totals[mode][key] / paired_planned if paired_planned else 0.0

    summary = {
        "scene_id": scene["scene_id"],
        "task_index": args.task_index,
        "seed_start": args.seed,
        "attempts": args.attempts,
        "prepared_layouts": prepared_count,
        "continuous_planned": paired_planned,
        "continuous_planning_rate": (
            paired_planned / prepared_count if prepared_count else 0.0
        ),
        "continuous_planning_failures": dict(planning_failures),
        "paired_dynamic_instances": paired_planned,
        "max_grasp_attempts": args.max_grasp_attempts,
        "return_to_transit": {
            **dict(totals["return_to_transit"]),
            "top1_rate": rate("return_to_transit", "top1"),
            "success_at_2_rate": rate(
                "return_to_transit", "success_at_2"
            ),
            "failure_reasons": dict(failure_reasons["return_to_transit"]),
        },
        "continuous": {
            **dict(totals["continuous"]),
            "top1_rate": rate("continuous", "top1"),
            "success_at_2_rate": rate("continuous", "success_at_2"),
            "failure_reasons": dict(failure_reasons["continuous"]),
        },
        "success_at_2_delta_percentage_points": 100.0
        * (
            rate("continuous", "success_at_2")
            - rate("return_to_transit", "success_at_2")
        ),
        "candidate_sequence_changes": candidate_sequence_changes,
        "mean_joint_path_length_delta": (
            sum(path_length_delta) / len(path_length_delta)
            if path_length_delta
            else None
        ),
        "target_continuous_success_rate": (
            args.target_continuous_success_rate
        ),
        "minimum_paired_rollouts": args.minimum_paired_rollouts,
        "reliability_target_met": reliability_target_met,
        "reliability_warning": reliability_warning,
        "sampling_mode": args.sampling_mode,
        "timing_summary": summarize_timings(
            row["timings_s"] for row in rows
        ),
        "gate_passed": paired_planned >= args.minimum_paired_rollouts,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            + "\n"
            + json.dumps({"summary": summary}, ensure_ascii=False)
            + "\n"
        )
    if not summary["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
