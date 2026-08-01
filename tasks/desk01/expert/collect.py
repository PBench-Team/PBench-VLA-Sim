"""Collect automatic desk01 demonstrations from randomized task-aware layouts."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.recorder import LeRobotV21Writer, StepRecord, VIDEO_KEYS  # noqa: E402
from tasks.desk01.expert.retry import execute_with_grasp_fallback  # noqa: E402
from tasks.desk01.expert.recording import (  # noqa: E402
    DATASET_FPS,
    DatasetSnapshotRecorder,
    materialize_step_records,
)
from tasks.desk01.pipeline import (  # noqa: E402
    PreparedEpisode,
    build_difficulty_quotas,
    prepare_episode,
)
from tasks.desk01.planning import EpisodePlan  # noqa: E402
from tasks.desk01.scene import build_instruction, load_scenes, make_env  # noqa: E402
from tasks.desk01.timing import (  # noqa: E402
    reliability_status,
    summarize_timings,
)


@dataclass
class DeskTrial:
    prepared: PreparedEpisode
    instruction: str
    execution: dict[str, Any] | None = None
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prepared": self.prepared.to_dict(),
            "instruction": self.instruction,
            "execution": self.execution,
            "joint_unit": "radian",
            "path_family": "reliability_ranked_grasp_collision_checked",
            "timings_s": dict(self.timings_s),
        }


def _recorded_transport_contact_audit(
    records: list[StepRecord],
) -> dict[str, Any]:
    """Reject only a 50 Hz pre-release detach, not transient pad jitter."""
    checked = [
        record
        for record in records
        if record.stage.rsplit("/", 1)[-1].startswith(
            ("lift", "carry", "lower")
        )
    ]
    failed = next(
        (
            record
            for record in checked
            if record.metrics.get("pre_release_loss", 0.0) == 1.0
        ),
        None,
    )
    return {
        "passed": failed is None and bool(checked),
        "checked_frames": len(checked),
        "first_failure_stage": None if failed is None else failed.stage,
        "max_contact_gap_frames": int(
            max(
                (
                    record.metrics.get("contact_gap_frames", 0.0)
                    for record in checked
                ),
                default=0.0,
            )
        ),
    }


PLANNING_COUNTER_KEYS = (
    "ik_solve_calls",
    "placement_entry_checks",
    "object_plan_calls",
    "candidate_full_plans",
    "placement_options_tried",
    "explored_order_states",
    "fallback_replans",
)


def _update_planning_work(
    totals: Counter[str],
    plan: Any,
) -> None:
    metrics = getattr(plan, "planning_metrics", {})
    totals.update(
        {
            key: int(metrics.get(key, 0))
            for key in PLANNING_COUNTER_KEYS
        }
    )


def attempt_schedule(
    local_attempt_index: int,
    *,
    shard_index: int,
    num_shards: int,
    scene_task_count: int,
    base_seed: int,
) -> tuple[int, int, int]:
    """Return global slot, scene/task index, and seed for one shard attempt."""
    if local_attempt_index < 0:
        raise ValueError("local_attempt_index must be non-negative")
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid shard configuration")
    if scene_task_count <= 0:
        raise ValueError("scene_task_count must be positive")
    global_slot = shard_index + num_shards * local_attempt_index
    return (
        global_slot,
        global_slot % scene_task_count,
        base_seed + global_slot // scene_task_count,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scene",
        action="append",
        dest="scene_ids",
        help="scene id to include; repeatable, default is every catalog scene",
    )
    parser.add_argument(
        "--task-index",
        action="append",
        dest="task_indices",
        type=int,
        help="task index to include; repeatable and requires exactly one --scene",
    )
    parser.add_argument("--settle-steps", type=int, default=250)
    parser.add_argument("--max-grasp-attempts", type=int, default=2)
    parser.add_argument(
        "--target-expert-success-rate",
        type=float,
        default=0.80,
        help="warning-only Success@2 target over prepared executions",
    )
    parser.add_argument(
        "--minimum-reliability-samples",
        type=int,
        default=20,
        help="prepared executions required before evaluating the target",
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
        help="continuous is experimental; production default remains return_to_transit",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--balanced-difficulty",
        action="store_true",
        help=(
            "enforce equal simple/interleaved/crowded quotas; by default "
            "retain the natural randomized-layout distribution"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../artifacts/datasets/desk01_lerobot_v21"),
    )
    parser.add_argument("--no-preview-videos", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_attempts < args.episodes:
        parser.error("--max-attempts must be >= --episodes")
    if args.max_grasp_attempts <= 0:
        parser.error("--max-grasp-attempts must be positive")
    if not 0.0 <= args.target_expert_success_rate <= 1.0:
        parser.error("--target-expert-success-rate must be in [0, 1]")
    if args.minimum_reliability_samples <= 0:
        parser.error("--minimum-reliability-samples must be positive")
    if args.num_shards <= 0:
        parser.error("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    return args


def main() -> None:
    args = parse_args()
    scenes = load_scenes()
    if args.scene_ids:
        requested = set(args.scene_ids)
        scenes = [scene for scene in scenes if scene["scene_id"] in requested]
        missing = requested - {scene["scene_id"] for scene in scenes}
        if missing:
            raise SystemExit(f"unknown scene ids: {sorted(missing)}")
    if args.task_indices and len(scenes) != 1:
        raise SystemExit("--task-index requires exactly one selected --scene")
    requested_task_indices = (
        None
        if not args.task_indices
        else tuple(sorted(set(args.task_indices)))
    )
    if requested_task_indices is not None:
        invalid = [
            task_index
            for task_index in requested_task_indices
            if not 0 <= task_index < len(scenes[0]["tasks"])
        ]
        if invalid:
            raise SystemExit(
                f"invalid task indices for scene {scenes[0]['scene_id']}: "
                f"{invalid}"
            )
    scene_tasks = [
        (scene, task_index)
        for scene in scenes
        for task_index in range(len(scene["tasks"]))
        if requested_task_indices is None
        or task_index in requested_task_indices
    ]
    if not scene_tasks:
        raise SystemExit("no scene tasks selected")

    writer = LeRobotV21Writer(
        args.output_dir,
        fps=DATASET_FPS,
        overwrite=args.overwrite,
    )
    requested_quotas = (
        build_difficulty_quotas(args.episodes)
        if args.balanced_difficulty
        else None
    )
    remaining_quotas = (
        None if requested_quotas is None else dict(requested_quotas)
    )
    selected = []
    successes = 0
    executed_rollouts = 0
    rollout_successes = 0
    top1_successes = 0
    success_at_2 = 0
    prepared_executions = 0
    attempts_run = 0
    physics_passes = 0
    planning_successes = 0
    outcome_counts: Counter[str] = Counter()
    planned_difficulty_counts: Counter[str] = Counter()
    selected_difficulty_counts: Counter[str] = Counter()
    sampling_mode_counts: Counter[str] = Counter()
    planned_sampling_mode_counts: Counter[str] = Counter()
    selected_sampling_mode_counts: Counter[str] = Counter()
    first_success_rank_counts: Counter[int] = Counter()
    sampling_pose_proposals = 0
    sampling_rejection_counts: Counter[str] = Counter()
    recording_materializations = 0
    recording_materialization_failures = 0
    planning_work_totals: Counter[str] = Counter()
    timing_rows: list[dict[str, float]] = []
    collection_started = perf_counter()

    for attempt_index in range(1, args.max_attempts + 1):
        if successes >= args.episodes:
            break
        attempt_started = perf_counter()
        attempts_run = attempt_index
        global_attempt_slot, scene_task_index, layout_seed = attempt_schedule(
            attempt_index - 1,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            scene_task_count=len(scene_tasks),
            base_seed=args.seed,
        )
        scene, task_index = scene_tasks[scene_task_index]
        prepared = prepare_episode(
            scene,
            task_index,
            layout_seed,
            settle_steps=args.settle_steps,
            sampling_mode=args.sampling_mode,
            transition_mode=args.inter_object_transition,
        )
        if prepared.plan is not None:
            _update_planning_work(planning_work_totals, prepared.plan)
        sampling_pose_proposals += prepared.instance.sampling_proposals
        sampling_mode_counts[prepared.instance.sampling_mode] += 1
        sampling_rejection_counts.update(
            dict(prepared.instance.sampling_rejections)
        )
        physics_passes += int(prepared.physics.passed)
        planning_successes += int(prepared.success)
        targets = scene["tasks"][task_index]["targets"]
        trial = DeskTrial(
            prepared=prepared,
            instruction=build_instruction(scene, targets),
            timings_s=dict(prepared.timings_s),
        )
        records: list[StepRecord] = []
        reject_reason = prepared.reject_reason
        execution_success = False
        fatal_write_error: Exception | None = None

        if prepared.success:
            assert prepared.difficulty is not None
            label = prepared.difficulty.label
            planned_difficulty_counts[label] += 1
            planned_sampling_mode_counts[
                prepared.instance.sampling_mode
            ] += 1
            if (
                remaining_quotas is not None
                and remaining_quotas[label] <= 0
            ):
                reject_reason = "difficulty_quota_full"
            else:
                assert isinstance(prepared.plan, EpisodePlan)
                try:
                    execution = execute_with_grasp_fallback(
                        prepared.instance,
                        targets,
                        prepared.plan,
                        max_grasp_attempts=args.max_grasp_attempts,
                        recorder_factory=lambda env: DatasetSnapshotRecorder(
                            env,
                            targets,
                        ),
                    )
                    execution_dict = execution.to_dict()
                    execution_dict["recording_mode"] = (
                        "state_snapshot_offline_render"
                    )
                    trial.execution = execution_dict
                    trial.timings_s.update(execution.timings_s)
                    prepared_executions += 1
                    executed_rollouts += execution.dynamic_rollouts
                    top1_successes += int(execution.top1_success)
                    success_at_2 += int(execution.success_at(2))
                    rollout_successes += int(execution.success)
                    if execution.first_success_rank is not None:
                        first_success_rank_counts[
                            execution.first_success_rank
                        ] += 1
                    for fallback_attempt in execution.attempts[1:]:
                        fallback_plan = (
                            fallback_attempt.plan
                            if fallback_attempt.plan is not None
                            else fallback_attempt.planning_failure
                        )
                        if fallback_plan is not None:
                            _update_planning_work(
                                planning_work_totals,
                                fallback_plan,
                            )
                    final_execution = execution.final_execution
                    if execution.success:
                        materialize_started = perf_counter()
                        try:
                            render_env = make_env(prepared.instance)
                            try:
                                records = materialize_step_records(
                                    render_env,
                                    execution.records,
                                )
                            finally:
                                render_env.close()
                        finally:
                            trial.timings_s["offline_render"] = (
                                perf_counter() - materialize_started
                            )
                        recording_materializations += 1
                        transport_audit = _recorded_transport_contact_audit(
                            records
                        )
                        execution_dict["recording_transport_audit"] = (
                            transport_audit
                        )
                        if transport_audit["passed"]:
                            execution_success = True
                            reject_reason = None
                        else:
                            recording_materialization_failures += 1
                            reject_reason = (
                                "recording_materialization_failed:"
                                "lost_before_release_frame"
                            )
                    else:
                        reject_reason = (
                            "grasp_fallback_exhausted"
                            if final_execution is None
                            else final_execution.reject_reason
                        )
                except Exception as exc:
                    if trial.execution is None:
                        trial.execution = {"exception": repr(exc)}
                        prepared_executions += 1
                    else:
                        trial.execution["materialization_exception"] = repr(
                            exc
                        )
                        recording_materialization_failures += 1
                    reject_reason = f"exception:{type(exc).__name__}"

        if execution_success:
            assert prepared.difficulty is not None
            label = prepared.difficulty.label
            write_started = perf_counter()
            try:
                writer.write_episode(
                    episode_index=successes,
                    records=records,
                    save_preview=not args.no_preview_videos,
                    task=trial.instruction,
                )
            except Exception as exc:
                execution_success = False
                reject_reason = (
                    f"data_integrity:episode_write:{type(exc).__name__}"
                )
                assert trial.execution is not None
                trial.execution["episode_write_exception"] = repr(exc)
                fatal_write_error = exc
            finally:
                trial.timings_s["video_parquet_write"] = (
                    perf_counter() - write_started
                )
        if execution_success:
            assert prepared.difficulty is not None
            label = prepared.difficulty.label
            if remaining_quotas is not None:
                remaining_quotas[label] -= 1
            selected_difficulty_counts[label] += 1
            selected_sampling_mode_counts[
                prepared.instance.sampling_mode
            ] += 1
            selected.append(
                {
                    "episode_index": successes,
                    "attempt_index": attempt_index,
                    "global_attempt_slot": global_attempt_slot,
                    "scene_id": scene["scene_id"],
                    "task_index": task_index,
                    "layout_seed": layout_seed,
                    "difficulty": label,
                    "sampling_mode": prepared.instance.sampling_mode,
                }
            )
            print(
                f"saved episode={successes:06d} attempt={attempt_index} "
                f"scene={scene['scene_id']} task={task_index} seed={layout_seed} "
                f"difficulty={label} frames={len(records)}"
            )
            successes += 1
        else:
            print(
                f"retained rejection attempt={attempt_index} "
                f"scene={scene['scene_id']} task={task_index} seed={layout_seed} "
                f"reason={reject_reason}"
            )
        trial.timings_s["attempt_total"] = perf_counter() - attempt_started
        timing_rows.append(dict(trial.timings_s))
        writer.write_trial_result(
            attempt_index=attempt_index,
            episode_index=(successes - 1) if execution_success else None,
            trial=trial,
            success=execution_success,
            frame_count=len(records),
            reject_reason=reject_reason,
            records=records,
        )
        outcome_counts["success" if execution_success else str(reject_reason)] += 1
        del records
        gc.collect()
        if fatal_write_error is not None:
            raise RuntimeError(
                "episode video/Parquet write failed; incomplete dataset and "
                "structured trial were preserved"
            ) from fatal_write_error

    if successes:
        writer.write_metadata(total_episodes=successes)
    expert_success_rate = (
        success_at_2 / prepared_executions
        if prepared_executions
        else 0.0
    )
    collection_wall_time_s = perf_counter() - collection_started
    reliability_target_met, reliability_warning = reliability_status(
        success_at_2,
        prepared_executions,
        target=args.target_expert_success_rate,
        minimum_samples=args.minimum_reliability_samples,
    )
    if reliability_warning is not None:
        print(f"WARNING: {reliability_warning}", file=sys.stderr)
    manifest = {
        "schema": "lerobot_v2.1_tricam",
        "video_keys": list(VIDEO_KEYS),
        "requested_episodes": args.episodes,
        "successful_episodes": successes,
        "attempts": attempts_run,
        "initialization_candidates": attempts_run,
        "sampling_pose_proposals": sampling_pose_proposals,
        "sampling_rejection_counts": dict(
            sorted(sampling_rejection_counts.items())
        ),
        "requested_scene_tasks": [
            {
                "scene_id": scene["scene_id"],
                "task_index": task_index,
            }
            for scene, task_index in scene_tasks
        ],
        "physics_passes": physics_passes,
        "physics_pass_rate": (
            physics_passes / attempts_run if attempts_run else 0.0
        ),
        "planning_successes": planning_successes,
        "task_aware_initialization_passes": planning_successes,
        "task_aware_initialization_pass_rate": (
            planning_successes / attempts_run if attempts_run else 0.0
        ),
        "planning_success_rate_given_physics": (
            planning_successes / physics_passes if physics_passes else 0.0
        ),
        "executed_rollouts": executed_rollouts,
        "successful_dynamic_rollouts": rollout_successes,
        "dynamic_rollout_success_rate": (
            rollout_successes / executed_rollouts
            if executed_rollouts
            else 0.0
        ),
        "prepared_executions": prepared_executions,
        "top1_successes": top1_successes,
        "top1_success_rate": (
            top1_successes / prepared_executions
            if prepared_executions
            else 0.0
        ),
        "success_at_2": success_at_2,
        "success_at_2_rate": (
            success_at_2 / prepared_executions
            if prepared_executions
            else 0.0
        ),
        "rollout_successes": rollout_successes,
        "success_at_k": rollout_successes,
        "success_at_k_rate": (
            rollout_successes / prepared_executions
            if prepared_executions
            else 0.0
        ),
        "expert_success_rate": expert_success_rate,
        "reliability_successes": success_at_2,
        "reliability_attempts": prepared_executions,
        "reliability_rate": expert_success_rate,
        "end_to_end_success_rate": (
            successes / attempts_run if attempts_run else 0.0
        ),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "planned_difficulty_counts": dict(
            sorted(planned_difficulty_counts.items())
        ),
        "selected_difficulty_counts": dict(
            sorted(selected_difficulty_counts.items())
        ),
        "sampling_mode_counts": dict(sorted(sampling_mode_counts.items())),
        "planned_sampling_mode_counts": dict(
            sorted(planned_sampling_mode_counts.items())
        ),
        "selected_sampling_mode_counts": dict(
            sorted(selected_sampling_mode_counts.items())
        ),
        "first_success_rank_counts": {
            str(rank): count
            for rank, count in sorted(first_success_rank_counts.items())
        },
        "recording_mode": "state_snapshot_offline_render",
        "recording_materializations": recording_materializations,
        "recording_materialization_failures": (
            recording_materialization_failures
        ),
        "max_grasp_attempts": args.max_grasp_attempts,
        "target_expert_success_rate": args.target_expert_success_rate,
        "minimum_reliability_samples": args.minimum_reliability_samples,
        "reliability_target_met": reliability_target_met,
        "reliability_warning": reliability_warning,
        "sampling_mode": args.sampling_mode,
        "inter_object_transition": args.inter_object_transition,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "planning_work_totals": dict(sorted(planning_work_totals.items())),
        "timing_summary": summarize_timings(timing_rows),
        "collection_wall_time_s": collection_wall_time_s,
        "seconds_per_saved_episode": (
            collection_wall_time_s / successes if successes else None
        ),
        "episodes_per_hour": (
            successes * 3600.0 / collection_wall_time_s
            if collection_wall_time_s > 0.0
            else 0.0
        ),
        "funnel": {
            "initialization_candidates": attempts_run,
            "physics_passes": physics_passes,
            "planning_successes": planning_successes,
            "prepared_executions": prepared_executions,
            "success_at_2": success_at_2,
            "saved_episodes": successes,
        },
        "difficulty_policy": (
            "balanced" if args.balanced_difficulty else "observed"
        ),
        "requested_difficulty_quotas": requested_quotas,
        "remaining_difficulty_quotas": remaining_quotas,
        "selected_episodes": selected,
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    if successes < args.episodes:
        quota_message = (
            ""
            if remaining_quotas is None
            else f"; remaining quotas={remaining_quotas}"
        )
        raise SystemExit(
            f"collected only {successes}/{args.episodes} episodes"
            f"{quota_message}"
        )
    print(
        f"done: {successes} episodes, Success@2 rate "
        f"{expert_success_rate:.3f}, throughput="
        f"{manifest['episodes_per_hour']:.2f}/hour, output={args.output_dir}"
        + (
            ""
            if reliability_warning is None
            else f"; WARNING: {reliability_warning}"
        )
    )


if __name__ == "__main__":
    main()
