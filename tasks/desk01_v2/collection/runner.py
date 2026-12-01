"""Collect DESK01 v2 demonstrations from randomized task-aware layouts."""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from tasks.common.cadence import DEFAULT_CADENCE
from tasks.common.motion_style import MOTION_STYLE_VERSION
from tasks.common.recorder import (
    VIDEO_KEYS,
    LeRobotV21Writer,
    StepRecord,
)
from tasks.desk01_v2.catalog import (
    SCENES_PATH,
    TASK_NAME,
    build_instruction,
    get_scene,
)
from tasks.desk01_v2.collection.config import CollectionConfig
from tasks.desk01_v2.collection.merge import merge_shards
from tasks.desk01_v2.collection.metrics import (
    reliability_status,
    summarize_timings,
)
from tasks.desk01_v2.collection.prepare import PreparedEpisode, prepare_episode
from tasks.desk01_v2.collection.recording import (
    EEF_ROTATION_CONTINUITY,
    OBSERVATION_ACTION_ALIGNMENT,
    RECORDING_MODE,
    DatasetSnapshotRecorder,
    materialize_step_records,
)
from tasks.desk01_v2.collection_plan import (
    PLAN_PATH,
    get_task_plan,
    load_collection_plan,
    planned_tasks,
)
from tasks.desk01_v2.environment import make_env
from tasks.desk01_v2.expert.fallback import execute_with_grasp_fallback
from tasks.desk01_v2.expert.models import EpisodePlan
from tasks.desk01_v2.expert.style import desk_motion_style
from tasks.desk01_v2.layout import CUBOID_UPRIGHT_PROBABILITY, LAYOUT_VERSION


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
            "path_family": "left_to_right_grasp_collision_checked",
            "timings_s": dict(self.timings_s),
        }


def _recorded_transport_contact_audit(
    records: list[StepRecord],
) -> dict[str, Any]:
    """Reject only a per-tick pre-release detach, not transient pad jitter."""
    checked = [
        record
        for record in records
        if record.stage.rsplit("/", 1)[-1].startswith(("lift", "carry", "lower"))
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
                (record.metrics.get("contact_gap_frames", 0.0) for record in checked),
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
    "planned_objects",
    "fallback_replans",
)


def _update_planning_work(
    totals: Counter[str],
    plan: Any,
) -> None:
    metrics = getattr(plan, "planning_metrics", {})
    totals.update({key: int(metrics.get(key, 0)) for key in PLANNING_COUNTER_KEYS})


def collect(args: CollectionConfig) -> dict[str, Any]:
    scene = get_scene(args.scene_id)
    if not 0 <= args.task_index < len(scene["tasks"]):
        raise ValueError(f"invalid task index for {args.scene_id}: {args.task_index}")
    task_index = args.task_index

    cadence = args.cadence
    writer = LeRobotV21Writer(args.output_dir, fps=cadence.dataset_fps)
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
        global_attempt_slot = attempt_index - 1
        layout_seed = args.seed + global_attempt_slot
        style = desk_motion_style(layout_seed)
        prepared = prepare_episode(
            scene,
            task_index,
            layout_seed,
            settle_steps=args.settle_steps,
            sampling_mode=args.sampling_mode,
            layout_id=args.layout_id,
            style=style,
        )
        if prepared.plan is not None:
            _update_planning_work(planning_work_totals, prepared.plan)
        sampling_pose_proposals += prepared.instance.sampling_proposals
        sampling_mode_counts[prepared.instance.sampling_mode] += 1
        sampling_rejection_counts.update(dict(prepared.instance.sampling_rejections))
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
            planned_sampling_mode_counts[prepared.instance.sampling_mode] += 1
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
                        every=cadence.control_ticks_per_sample,
                    ),
                    action_hold_frames=cadence.action_hold_control_ticks,
                    style=style,
                )
                execution_dict = execution.to_dict()
                execution_dict["recording_mode"] = RECORDING_MODE
                trial.execution = execution_dict
                trial.timings_s.update(execution.timings_s)
                prepared_executions += 1
                executed_rollouts += execution.dynamic_rollouts
                top1_successes += int(execution.top1_success)
                success_at_2 += int(execution.success_at(2))
                rollout_successes += int(execution.success)
                if execution.first_success_rank is not None:
                    first_success_rank_counts[execution.first_success_rank] += 1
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
                    transport_audit = _recorded_transport_contact_audit(records)
                    execution_dict["recording_transport_audit"] = transport_audit
                    if transport_audit["passed"]:
                        execution_success = True
                        reject_reason = None
                    else:
                        recording_materialization_failures += 1
                        reject_reason = (
                            "recording_materialization_failed:lost_before_release_frame"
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
                    trial.execution["materialization_exception"] = repr(exc)
                    recording_materialization_failures += 1
                reject_reason = f"exception:{type(exc).__name__}"

        if execution_success:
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
                reject_reason = f"data_integrity:episode_write:{type(exc).__name__}"
                assert trial.execution is not None
                trial.execution["episode_write_exception"] = repr(exc)
                fatal_write_error = exc
            finally:
                trial.timings_s["video_parquet_write"] = perf_counter() - write_started
        if execution_success:
            selected_sampling_mode_counts[prepared.instance.sampling_mode] += 1
            selected.append(
                {
                    "episode_index": successes,
                    "attempt_index": attempt_index,
                    "global_attempt_slot": global_attempt_slot,
                    "scene_id": scene["scene_id"],
                    "task_index": task_index,
                    "layout_seed": layout_seed,
                    "sampling_mode": prepared.instance.sampling_mode,
                    "layout_id": prepared.instance.layout_id,
                    "block_orientations": {
                        block.asset_id: block.orientation
                        for block in prepared.instance.blocks
                    },
                    "motion_style": style.to_dict(),
                }
            )
            print(
                f"saved episode={successes:06d} attempt={attempt_index} "
                f"scene={scene['scene_id']} task={task_index} seed={layout_seed} "
                f"frames={len(records)}"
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
        success_at_2 / prepared_executions if prepared_executions else 0.0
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
        "task": TASK_NAME,
        "scene_catalog_sha256": hashlib.sha256(SCENES_PATH.read_bytes()).hexdigest(),
        "video_keys": list(VIDEO_KEYS),
        "requested_episodes": args.episodes,
        "successful_episodes": successes,
        "attempts": attempts_run,
        "initialization_candidates": attempts_run,
        "sampling_pose_proposals": sampling_pose_proposals,
        "sampling_rejection_counts": dict(sorted(sampling_rejection_counts.items())),
        "requested_scene_tasks": [
            {"scene_id": scene["scene_id"], "task_index": task_index}
        ],
        "physics_passes": physics_passes,
        "physics_pass_rate": (physics_passes / attempts_run if attempts_run else 0.0),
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
            rollout_successes / executed_rollouts if executed_rollouts else 0.0
        ),
        "prepared_executions": prepared_executions,
        "top1_successes": top1_successes,
        "top1_success_rate": (
            top1_successes / prepared_executions if prepared_executions else 0.0
        ),
        "success_at_2": success_at_2,
        "success_at_2_rate": (
            success_at_2 / prepared_executions if prepared_executions else 0.0
        ),
        "rollout_successes": rollout_successes,
        "success_at_k": rollout_successes,
        "success_at_k_rate": (
            rollout_successes / prepared_executions if prepared_executions else 0.0
        ),
        "expert_success_rate": expert_success_rate,
        "reliability_successes": success_at_2,
        "reliability_attempts": prepared_executions,
        "reliability_rate": expert_success_rate,
        "end_to_end_success_rate": (successes / attempts_run if attempts_run else 0.0),
        "outcome_counts": dict(sorted(outcome_counts.items())),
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
        "recording_mode": RECORDING_MODE,
        "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
        **cadence.to_dict(),
        "eef_rotation_continuity": EEF_ROTATION_CONTINUITY,
        "recording_materializations": recording_materializations,
        "recording_materialization_failures": (recording_materialization_failures),
        "max_grasp_attempts": args.max_grasp_attempts,
        "target_expert_success_rate": args.target_expert_success_rate,
        "minimum_reliability_samples": args.minimum_reliability_samples,
        "reliability_target_met": reliability_target_met,
        "reliability_warning": reliability_warning,
        "sampling_mode": args.sampling_mode,
        "cuboid_upright_probability": CUBOID_UPRIGHT_PROBABILITY,
        "layout_version": LAYOUT_VERSION,
        "motion_style_version": MOTION_STYLE_VERSION,
        "object_order": "left_to_right",
        "layout_id": args.layout_id,
        "layout_ids": sorted(
            {str(row["layout_id"]) for row in selected if row["layout_id"] is not None}
        ),
        "layout_id_counts": dict(
            sorted(Counter(str(row["layout_id"]) for row in selected).items())
        ),
        "inter_object_transition": "continuous",
        "shard_index": 0,
        "num_shards": 1,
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
        "selected_episodes": selected,
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    if successes < args.episodes:
        raise RuntimeError(f"collected only {successes}/{args.episodes} episodes")
    print(
        f"done: {successes} episodes, Success@2 rate "
        f"{expert_success_rate:.3f}, throughput="
        f"{manifest['episodes_per_hour']:.2f}/hour, output={args.output_dir}"
        + ("" if reliability_warning is None else f"; WARNING: {reliability_warning}")
    )
    return manifest


def _collect_task_to_dir(
    scene_id: str,
    task_index: int,
    output_dir: Path,
    no_preview_videos: bool,
) -> dict[str, Any]:
    task = get_task_plan(scene_id, task_index)

    def config(segment: dict[str, Any], target: Path) -> CollectionConfig:
        return CollectionConfig(
            output_dir=target,
            scene_id=scene_id,
            task_index=task_index,
            episodes=int(segment["episodes"]),
            max_attempts=int(segment["max_attempts"]),
            seed=int(segment["seed"]),
            sampling_mode=str(segment["sampling_mode"]),
            layout_id=str(segment["layout_id"]),
            no_preview_videos=no_preview_videos,
        )

    segments = task["segments"]
    if len(segments) == 1:
        return collect(config(segments[0], output_dir))

    staging_root = output_dir.parent / f".{output_dir.name}_segments"
    if output_dir.exists() or staging_root.exists():
        raise FileExistsError("output or segment staging directory already exists")
    staging_root.mkdir(parents=True)
    segment_dirs = []
    for sequence, segment in enumerate(segments):
        segment_dir = staging_root / (
            f"segment_{sequence:02d}_{segment['layout_id']}_lerobot_v21"
        )
        collect(config(segment, segment_dir))
        segment_dirs.append(segment_dir)
    manifest = merge_shards(
        segment_dirs,
        output_dir,
        expected_episodes=sum(int(segment["episodes"]) for segment in segments),
    )
    shutil.rmtree(staging_root)
    return manifest


def collect_task(
    output_root: Path,
    scene_id: str,
    task_index: int,
    *,
    no_preview_videos: bool = False,
) -> dict[str, Any]:
    """Collect one planned task into its canonical dataset path."""
    output_root = output_root.resolve()
    output_dir = output_root / scene_id / f"task{task_index}_lerobot_v21"
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    return _collect_task_to_dir(
        scene_id,
        task_index,
        output_dir,
        no_preview_videos,
    )


def _collect_task_job(
    scene_id: str,
    task_index: int,
    output_dir: Path,
    no_preview_videos: bool,
) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "task_index": task_index,
        "output_dir": str(output_dir),
        "manifest": _collect_task_to_dir(
            scene_id,
            task_index,
            output_dir,
            no_preview_videos,
        ),
    }


def collect_all(
    output_root: Path,
    *,
    staging_root: Path | None = None,
    workers: int = 1,
    no_preview_videos: bool = False,
    keep_work: bool = False,
) -> dict[str, Any]:
    """Collect all nine D1-D5 tasks and merge them into one dataset."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    output_root = output_root.resolve()
    used_default_staging = staging_root is None
    staging_root = (
        output_root.parent / ".work" / output_root.name
        if used_default_staging
        else Path(staging_root).resolve()
    )
    if (
        output_root == staging_root
        or output_root in staging_root.parents
        or staging_root in output_root.parents
    ):
        raise ValueError("output_dir and work_dir must not overlap")
    if output_root.exists() or staging_root.exists():
        raise FileExistsError(
            f"output or task staging directory already exists: {output_root}"
        )
    tasks = planned_tasks(load_collection_plan())
    staging_root.mkdir(parents=True)
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    def record(
        scene_id: str,
        task_index: int,
        result: dict[str, Any] | None,
        error: Exception | None,
    ) -> None:
        tag = f"{scene_id}/task{task_index}"
        if error is None:
            assert result is not None
            completed.append(result)
            print(f"completed collection task: {tag}", file=sys.stderr, flush=True)
        else:
            failures.append(
                {
                    "scene_id": scene_id,
                    "task_index": task_index,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            print(
                f"failed collection task: {tag}: {error}",
                file=sys.stderr,
                flush=True,
            )

    jobs = [
        (
            scene_id,
            task_index,
            staging_root / scene_id / f"task{task_index}_lerobot_v21",
        )
        for scene_id, task_index, _ in tasks
    ]
    if workers == 1:
        for scene_id, task_index, output_dir in jobs:
            try:
                result = _collect_task_job(
                    scene_id,
                    task_index,
                    output_dir,
                    no_preview_videos,
                )
            except Exception as error:
                record(scene_id, task_index, None, error)
            else:
                record(scene_id, task_index, result, None)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            futures = {
                pool.submit(
                    _collect_task_job,
                    scene_id,
                    task_index,
                    output_dir,
                    no_preview_videos,
                ): (scene_id, task_index)
                for scene_id, task_index, output_dir in jobs
            }
            for future in as_completed(futures):
                scene_id, task_index = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    record(scene_id, task_index, None, error)
                else:
                    record(scene_id, task_index, result, None)

    completed.sort(key=lambda row: (row["scene_id"], row["task_index"]))
    failures.sort(key=lambda row: (row["scene_id"], row["task_index"]))
    expected_episodes = sum(
        sum(int(segment["episodes"]) for segment in task["segments"])
        for _, _, task in tasks
    )
    summary: dict[str, Any] = {
        "schema": "desk01_v2_full_collection_v2",
        "task": "desk01_v2",
        "plan": str(PLAN_PATH),
        "output_root": str(output_root),
        "staging_root": str(staging_root),
        "workers": min(workers, len(tasks)),
        "cadence": {
            "expert_hz": DEFAULT_CADENCE.expert_hz,
            "dataset_fps": DEFAULT_CADENCE.dataset_fps,
        },
        "requested_tasks": len(tasks),
        "requested_episodes": expected_episodes,
        "completed_tasks": len(completed),
        "successful_episodes": sum(
            int(row["manifest"].get("successful_episodes", 0))
            for row in completed
        ),
        "complete": False,
        "automatic_checks_passed": False,
        "tasks": completed,
        "failures": failures,
    }
    if failures:
        (staging_root / "collection_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        )
        failed = ", ".join(
            f"{row['scene_id']}/task{row['task_index']}" for row in failures
        )
        raise RuntimeError(f"collection failed for: {failed}")

    ordered_shards = [output_dir for _, _, output_dir in jobs]
    try:
        merged_manifest = merge_shards(
            ordered_shards,
            output_root,
            expected_episodes=expected_episodes,
        )
    except Exception as error:
        summary["merge_error"] = f"{type(error).__name__}: {error}"
        (staging_root / "collection_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        )
        raise

    summary["merge"] = {
        "successful_episodes": merged_manifest["successful_episodes"],
        "num_shards": merged_manifest["num_shards"],
        "total_tasks": len(
            [
                line
                for line in (output_root / "meta" / "tasks.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
        ),
    }
    summary["complete"] = True
    summary["automatic_checks_passed"] = True
    (output_root / "meta" / "collection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    if not keep_work:
        shutil.rmtree(staging_root)
        if (
            used_default_staging
            and staging_root.parent.exists()
            and not any(staging_root.parent.iterdir())
        ):
            staging_root.parent.rmdir()
    return summary


__all__ = [
    "CollectionConfig",
    "DeskTrial",
    "collect",
    "collect_all",
    "collect_task",
]
