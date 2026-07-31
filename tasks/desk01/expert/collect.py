"""Collect automatic desk01 demonstrations from randomized task-aware layouts."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.recorder import LeRobotV21Writer, StepRecord, VIDEO_KEYS  # noqa: E402
from tasks.desk01.expert.executor import execute_episode_plan  # noqa: E402
from tasks.desk01.expert.retry import execute_with_grasp_fallback  # noqa: E402
from tasks.desk01.expert.recording import (  # noqa: E402
    DATASET_FPS,
    DatasetStepRecorder,
)
from tasks.desk01.pipeline import (  # noqa: E402
    PreparedEpisode,
    build_difficulty_quotas,
    prepare_episode,
)
from tasks.desk01.planning import EpisodePlan  # noqa: E402
from tasks.desk01.scene import build_instruction, load_scenes, make_env  # noqa: E402


@dataclass
class DeskTrial:
    prepared: PreparedEpisode
    instruction: str
    execution: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prepared": self.prepared.to_dict(),
            "instruction": self.instruction,
            "execution": self.execution,
            "joint_unit": "radian",
            "path_family": "reliability_ranked_grasp_collision_checked",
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
    parser.add_argument("--min-expert-success-rate", type=float, default=0.95)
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
    if not 0.0 <= args.min_expert_success_rate <= 1.0:
        parser.error("--min-expert-success-rate must be in [0, 1]")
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
    recording_replays = 0
    recording_replay_failures = 0

    for attempt_index in range(1, args.max_attempts + 1):
        if successes >= args.episodes:
            break
        attempts_run = attempt_index
        scene, task_index = scene_tasks[(attempt_index - 1) % len(scene_tasks)]
        layout_seed = args.seed + (attempt_index - 1) // len(scene_tasks)
        prepared = prepare_episode(
            scene,
            task_index,
            layout_seed,
            settle_steps=args.settle_steps,
        )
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
        )
        records: list[StepRecord] = []
        reject_reason = prepared.reject_reason
        execution_success = False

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
                    )
                    execution_dict = execution.to_dict()
                    trial.execution = execution_dict
                    prepared_executions += 1
                    executed_rollouts += execution.dynamic_rollouts
                    top1_successes += int(execution.top1_success)
                    success_at_2 += int(execution.success_at(2))
                    rollout_successes += int(execution.success)
                    if execution.first_success_rank is not None:
                        first_success_rank_counts[
                            execution.first_success_rank
                        ] += 1
                    final_execution = execution.final_execution
                    if execution.success:
                        successful_attempt = next(
                            attempt
                            for attempt in execution.attempts
                            if (
                                attempt.execution is not None
                                and attempt.execution.success
                            )
                        )
                        assert successful_attempt.plan is not None
                        replay_env = make_env(prepared.instance)
                        try:
                            replay_recorder = DatasetStepRecorder(
                                replay_env,
                                targets,
                            )
                            replay = execute_episode_plan(
                                replay_env,
                                targets,
                                successful_attempt.plan,
                                recorder=replay_recorder,
                            )
                        finally:
                            replay_env.close()
                        recording_replays += 1
                        execution_dict["recording_replay"] = replay.to_dict()
                        if replay.success:
                            records = list(replay_recorder.records)
                            transport_audit = (
                                _recorded_transport_contact_audit(records)
                            )
                            execution_dict["recording_transport_audit"] = (
                                transport_audit
                            )
                            if transport_audit["passed"]:
                                execution_success = True
                                reject_reason = None
                            else:
                                recording_replay_failures += 1
                                reject_reason = (
                                    "recording_replay_failed:"
                                    "lost_before_release_frame"
                                )
                        else:
                            recording_replay_failures += 1
                            reject_reason = (
                                "recording_replay_failed:"
                                f"{replay.reject_reason}"
                            )
                    else:
                        reject_reason = (
                            "grasp_fallback_exhausted"
                            if final_execution is None
                            else final_execution.reject_reason
                        )
                except Exception as exc:
                    trial.execution = {"exception": repr(exc)}
                    prepared_executions += 1
                    reject_reason = f"exception:{type(exc).__name__}"

        writer.write_trial_result(
            attempt_index=attempt_index,
            episode_index=successes if execution_success else None,
            trial=trial,
            success=execution_success,
            frame_count=len(records),
            reject_reason=reject_reason,
            records=records,
        )
        if execution_success:
            assert prepared.difficulty is not None
            label = prepared.difficulty.label
            writer.write_episode(
                episode_index=successes,
                records=records,
                save_preview=not args.no_preview_videos,
                task=trial.instruction,
            )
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
        outcome_counts["success" if execution_success else str(reject_reason)] += 1
        del records
        gc.collect()

    if successes:
        writer.write_metadata(total_episodes=successes)
    expert_success_rate = (
        rollout_successes / prepared_executions
        if prepared_executions
        else 0.0
    )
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
        "success_at_k_rate": expert_success_rate,
        "expert_success_rate": expert_success_rate,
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
        "recording_replays": recording_replays,
        "recording_replay_failures": recording_replay_failures,
        "max_grasp_attempts": args.max_grasp_attempts,
        "minimum_expert_success_rate": args.min_expert_success_rate,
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
    if expert_success_rate < args.min_expert_success_rate:
        raise SystemExit(
            f"expert success rate {expert_success_rate:.3f} is below "
            f"{args.min_expert_success_rate:.3f}"
        )
    print(
        f"done: {successes} episodes, expert success rate "
        f"{expert_success_rate:.3f}, output={args.output_dir}"
    )


if __name__ == "__main__":
    main()
