"""Benchmark production pick-and-place on isolated block/box pairs.

Each randomized proposal contains exactly one block and one box.  The probe
uses the production layout sampler, physics gate, planner, dynamic executor,
formal grasp criterion, and clean same-instance grasp fallback.  Removing
distractors separates release/placement failures from multi-object routing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk01.expert.executor import ExecutionConfig  # noqa: E402
from tasks.desk01.expert.retry import execute_with_grasp_fallback  # noqa: E402
from tasks.desk01.layout import instantiate_scene  # noqa: E402
from tasks.desk01.planning import EpisodePlan, PlanningFailure, plan_episode  # noqa: E402
from tasks.desk01.scene import make_env  # noqa: E402
from tasks.desk01.validation import validate_instance_physics  # noqa: E402

SHAPES = ("cube", "cuboid", "l_block")
BOX_SIZES = ("small", "medium", "large")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", choices=SHAPES)
    parser.add_argument("--box-size", action="append", choices=BOX_SIZES)
    parser.add_argument("--planned-per-pair", type=int, default=3)
    parser.add_argument("--max-proposals-per-pair", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-steps", type=int, default=250)
    parser.add_argument("--max-grasp-attempts", type=int, default=2)
    parser.add_argument(
        "--close-squeeze-pct",
        type=float,
        default=ExecutionConfig.close_squeeze_pct,
    )
    parser.add_argument(
        "--l-block-close-squeeze-pct",
        type=float,
        default=ExecutionConfig.l_block_close_squeeze_pct,
    )
    parser.add_argument(
        "--max-joint-delta-per-frame-rad",
        type=float,
        default=0.020,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.planned_per_pair <= 0:
        parser.error("--planned-per-pair must be positive")
    if args.max_proposals_per_pair < args.planned_per_pair:
        parser.error(
            "--max-proposals-per-pair must be >= --planned-per-pair"
        )
    if args.max_grasp_attempts <= 0:
        parser.error("--max-grasp-attempts must be positive")
    if args.close_squeeze_pct < 0.0:
        parser.error("--close-squeeze-pct must be non-negative")
    if args.l_block_close_squeeze_pct < 0.0:
        parser.error("--l-block-close-squeeze-pct must be non-negative")
    if args.max_joint_delta_per_frame_rad <= 0.0:
        parser.error("--max-joint-delta-per-frame-rad must be positive")
    return args


def _probe_scene(shape: str, box_size: str) -> dict[str, Any]:
    block_id = f"{shape}_blue"
    box_id = f"{box_size}_red"
    return {
        "scene_id": f"place_probe_{shape}_{box_size}",
        "boxes": [{"id": box_id, "size": box_size, "color": "red"}],
        "blocks": [{"id": block_id, "shape": shape, "color": "blue"}],
        "tasks": [{"targets": {block_id: box_id}}],
    }


def _execution_counts(execution) -> Counter[str]:
    counts: Counter[str] = Counter()
    for attempt in execution.attempts:
        result = attempt.execution
        if result is None:
            counts[f"planning:{attempt.planning_failure.reason}"] += 1
            continue
        counts["dynamic_rollouts"] += 1
        object_result = result.object_results[0]
        grasp_success = bool(object_result["grasp_success"])
        counts["dynamic_grasp_successes"] += int(grasp_success)
        if grasp_success:
            counts["dynamic_grasp_opportunities_for_transport"] += 1
            transport_success = bool(object_result["transport_success"])
            counts["dynamic_transports_given_grasp"] += int(transport_success)
            if transport_success:
                counts["dynamic_transport_opportunities_for_placement"] += 1
                counts["dynamic_placements_given_transport"] += int(
                    object_result["placed"]
                )
    counts["top1_episode_successes"] += int(execution.top1_success)
    counts["success_at_2"] += int(execution.success_at(2))
    counts["success_at_k"] += int(execution.success)
    return counts


def _rates(counts: Counter[str]) -> dict[str, float]:
    proposals = counts["proposals"]
    physics = counts["physics_passes"]
    planned = counts["planning_successes"]
    dynamic = counts["dynamic_rollouts"]
    grasped = counts["dynamic_grasp_opportunities_for_transport"]
    transported = counts["dynamic_transport_opportunities_for_placement"]
    return {
        "physics_pass_rate": physics / proposals if proposals else 0.0,
        "planning_success_rate_given_physics": (
            planned / physics if physics else 0.0
        ),
        "top1_episode_success_rate": (
            counts["top1_episode_successes"] / planned if planned else 0.0
        ),
        "success_at_2_rate": (
            counts["success_at_2"] / planned if planned else 0.0
        ),
        "success_at_k_rate": (
            counts["success_at_k"] / planned if planned else 0.0
        ),
        "formal_grasp_success_rate": (
            counts["dynamic_grasp_successes"] / dynamic if dynamic else 0.0
        ),
        "transport_success_rate_given_grasp": (
            counts["dynamic_transports_given_grasp"] / grasped
            if grasped
            else 0.0
        ),
        "placement_success_rate_given_transport": (
            counts["dynamic_placements_given_transport"] / transported
            if transported
            else 0.0
        ),
    }


def main() -> None:
    args = parse_args()
    shapes = tuple(dict.fromkeys(args.shape or SHAPES))
    box_sizes = tuple(dict.fromkeys(args.box_size or BOX_SIZES))
    rows: list[dict[str, Any]] = []
    summaries = []
    total_counts: Counter[str] = Counter()
    execution_config = ExecutionConfig(
        close_squeeze_pct=args.close_squeeze_pct,
        l_block_close_squeeze_pct=args.l_block_close_squeeze_pct,
        max_joint_delta_per_frame_rad=args.max_joint_delta_per_frame_rad,
    )

    for pair_index, (shape, box_size) in enumerate(
        (pair for shape in shapes for pair in ((shape, size) for size in box_sizes))
    ):
        scene = _probe_scene(shape, box_size)
        targets = scene["tasks"][0]["targets"]
        counts: Counter[str] = Counter()
        outcomes: Counter[str] = Counter()

        for proposal_index in range(args.max_proposals_per_pair):
            if counts["planning_successes"] >= args.planned_per_pair:
                break
            seed = (
                args.seed
                + pair_index * args.max_proposals_per_pair
                + proposal_index
            )
            counts["proposals"] += 1
            instance = instantiate_scene(scene, seed, task_index=0)
            physics = validate_instance_physics(
                instance,
                scene=scene,
                settle_steps=args.settle_steps,
            )
            row: dict[str, Any] = {
                "shape": shape,
                "box_size": box_size,
                "layout_seed": seed,
                "instance": instance.to_dict(),
                "physics": physics.to_dict(),
            }
            if not physics.passed:
                row["plan"] = None
                row["execution"] = None
                row["outcome"] = "physics_validation_failed"
                outcomes[row["outcome"]] += 1
                rows.append(row)
                print(
                    f"{shape}/{box_size} seed={seed} "
                    "physics=fail plan=- rollout=-"
                )
                continue

            counts["physics_passes"] += 1
            env = make_env(scene, instance=instance)
            try:
                plan = plan_episode(env, targets)
            finally:
                env.close()
            row["plan"] = plan.to_dict()
            if isinstance(plan, PlanningFailure):
                row["execution"] = None
                row["outcome"] = f"planning:{plan.reason}"
                outcomes[row["outcome"]] += 1
                rows.append(row)
                print(
                    f"{shape}/{box_size} seed={seed} physics=pass "
                    f"plan={plan.reason} rollout=-"
                )
                continue

            assert isinstance(plan, EpisodePlan)
            counts["planning_successes"] += 1
            execution = execute_with_grasp_fallback(
                instance,
                targets,
                plan,
                max_grasp_attempts=args.max_grasp_attempts,
                config=execution_config,
                env_factory=lambda exact, scene=scene: make_env(
                    scene,
                    instance=exact,
                ),
            )
            counts.update(_execution_counts(execution))
            final = execution.final_execution
            outcome = (
                "success"
                if execution.success
                else (
                    "grasp_fallback_exhausted"
                    if final is None
                    else str(final.reject_reason)
                )
            )
            outcomes[outcome] += 1
            row["execution"] = execution.to_dict()
            row["outcome"] = outcome
            rows.append(row)
            print(
                f"{shape}/{box_size} seed={seed} physics=pass plan=pass "
                f"top1={execution.top1_success} "
                f"success@{args.max_grasp_attempts}={execution.success} "
                f"outcome={outcome}"
            )

        total_counts.update(counts)
        summary = {
            "shape": shape,
            "box_size": box_size,
            "requested_planned_executions": args.planned_per_pair,
            **dict(counts),
            **_rates(counts),
            "outcome_counts": dict(sorted(outcomes.items())),
            "complete": (
                counts["planning_successes"] == args.planned_per_pair
            ),
        }
        summaries.append(summary)

    total = {
        "pairs": len(summaries),
        "requested_planned_executions": (
            len(summaries) * args.planned_per_pair
        ),
        **dict(total_counts),
        **_rates(total_counts),
        "execution_config": {
            "close_squeeze_pct": args.close_squeeze_pct,
            "l_block_close_squeeze_pct": (
                args.l_block_close_squeeze_pct
            ),
            "max_joint_delta_per_frame_rad": (
                args.max_joint_delta_per_frame_rad
            ),
        },
        "complete": all(summary["complete"] for summary in summaries),
    }
    footer = {"summaries": summaries, "total": total}
    print(json.dumps(footer, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            + "\n"
            + json.dumps({"summary": footer}, ensure_ascii=False)
            + "\n"
        )
    if not total["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
