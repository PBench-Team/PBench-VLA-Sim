"""Measure randomized desk01 layout acceptance and expert rollout success."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import tasks.desk01.planning as planning_module  # noqa: E402
from tasks.desk01.expert.retry import execute_with_grasp_fallback  # noqa: E402
from tasks.desk01.pipeline import prepare_episode  # noqa: E402
from tasks.desk01.planning import EpisodePlan  # noqa: E402
from tasks.desk01.scene import get_scene  # noqa: E402
from tasks.desk01.timing import (  # noqa: E402
    reliability_status,
    summarize_timings,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="C")
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--settle-steps", type=int, default=250)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--max-grasp-attempts", type=int, default=2)
    parser.add_argument("--max-placement-plan-attempts", type=int)
    parser.add_argument("--min-prepared-rollouts", type=int, default=20)
    parser.add_argument(
        "--target-rollout-success-rate",
        type=float,
        default=0.80,
        help="warning-only Success@2 target",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("initial_clearance_guided", "full_table"),
        default="initial_clearance_guided",
    )
    parser.add_argument(
        "--inter-object-transition",
        choices=("return_to_transit", "continuous"),
        default="return_to_transit",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.attempts <= 0:
        parser.error("--attempts must be positive")
    if args.max_grasp_attempts <= 0:
        parser.error("--max-grasp-attempts must be positive")
    if (
        args.max_placement_plan_attempts is not None
        and args.max_placement_plan_attempts <= 0
    ):
        parser.error("--max-placement-plan-attempts must be positive")
    if not 0.0 <= args.target_rollout_success_rate <= 1.0:
        parser.error("--target-rollout-success-rate must be in [0, 1]")
    if not 1 <= args.min_prepared_rollouts <= args.attempts:
        parser.error("--min-prepared-rollouts must be in [1, --attempts]")
    return args


def main() -> None:
    args = parse_args()
    if args.max_placement_plan_attempts is not None:
        planning_module.MAX_PLACEMENT_PLAN_ATTEMPTS = (
            args.max_placement_plan_attempts
        )
    scene = get_scene(args.scene)
    targets = scene["tasks"][args.task_index]["targets"]
    rows = []
    prepared_count = 0
    rollout_successes = 0
    top1_successes = 0
    success_at_2 = 0
    dynamic_rollouts = 0
    for offset in range(args.attempts):
        seed = args.seed + offset
        prepared = prepare_episode(
            scene,
            args.task_index,
            seed,
            settle_steps=args.settle_steps,
            sampling_mode=args.sampling_mode,
            transition_mode=args.inter_object_transition,
        )
        row = prepared.to_dict()
        if prepared.success:
            prepared_count += 1
            if args.plan_only:
                row["execution"] = None
            else:
                assert isinstance(prepared.plan, EpisodePlan)
                execution = execute_with_grasp_fallback(
                    prepared.instance,
                    targets,
                    prepared.plan,
                    max_grasp_attempts=args.max_grasp_attempts,
                )
                row["execution"] = execution.to_dict()
                row["timings_s"].update(execution.timings_s)
                top1_successes += int(execution.top1_success)
                success_at_2 += int(execution.success_at(2))
                rollout_successes += int(execution.success)
                dynamic_rollouts += execution.dynamic_rollouts
        else:
            row["execution"] = None
        rows.append(row)
        print(
            f"seed={seed} prepared={prepared.success} "
            f"reason={prepared.reject_reason or '-'} "
            f"rollout={row['execution']['success'] if row['execution'] else '-'}"
        )

    layout_acceptance_rate = prepared_count / args.attempts
    rollout_success_rate = (
        None
        if args.plan_only
        else (
            success_at_2 / prepared_count
            if prepared_count
            else 0.0
        )
    )
    reliability_target_met, reliability_warning = (
        (None, None)
        if args.plan_only
        else reliability_status(
            success_at_2,
            prepared_count,
            target=args.target_rollout_success_rate,
            minimum_samples=args.min_prepared_rollouts,
        )
    )
    if reliability_warning is not None:
        print(f"WARNING: {reliability_warning}", file=sys.stderr)
    summary = {
        "scene_id": scene["scene_id"],
        "task_index": args.task_index,
        "attempts": args.attempts,
        "prepared_layouts": prepared_count,
        "layout_acceptance_rate": layout_acceptance_rate,
        "rollout_successes": None if args.plan_only else rollout_successes,
        "success_at_k": None if args.plan_only else rollout_successes,
        "top1_rollout_successes": (
            None if args.plan_only else top1_successes
        ),
        "top1_rollout_success_rate": (
            None
            if args.plan_only
            else (
                top1_successes / prepared_count
                if prepared_count
                else 0.0
            )
        ),
        "success_at_2": None if args.plan_only else success_at_2,
        "success_at_2_rate": (
            None
            if args.plan_only
            else (
                success_at_2 / prepared_count
                if prepared_count
                else 0.0
            )
        ),
        "rollout_success_rate": rollout_success_rate,
        "success_at_k_rate": rollout_success_rate,
        "dynamic_rollouts": dynamic_rollouts,
        "max_grasp_attempts": args.max_grasp_attempts,
        "max_placement_plan_attempts": (
            planning_module.MAX_PLACEMENT_PLAN_ATTEMPTS
        ),
        "minimum_prepared_rollouts": args.min_prepared_rollouts,
        "target_rollout_success_rate": args.target_rollout_success_rate,
        "reliability_successes": None if args.plan_only else success_at_2,
        "reliability_attempts": None if args.plan_only else prepared_count,
        "reliability_rate": rollout_success_rate,
        "reliability_target_met": reliability_target_met,
        "reliability_warning": reliability_warning,
        "sampling_mode": args.sampling_mode,
        "inter_object_transition": args.inter_object_transition,
        "timing_summary": summarize_timings(
            row["timings_s"] for row in rows
        ),
        "gate_passed": prepared_count >= args.min_prepared_rollouts,
        "plan_only": args.plan_only,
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
