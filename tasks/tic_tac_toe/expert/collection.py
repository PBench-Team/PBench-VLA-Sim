"""Collect the canonical randomized-active tic-tac-toe dataset."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import imageio_ffmpeg
import pyarrow as pa
import pyarrow.parquet as pq

from tasks.common.cadence import CadenceConfig
from tasks.common.motion_style import MOTION_STYLE_VERSION
from tasks.common.recorder import (
    ACTION_KEY,
    EEF_ACTION_KEY,
    EEF_STATE_KEY,
    STATE_KEY,
    VIDEO_KEYS,
    LeRobotV21Writer,
    StepRecord,
    validate_episode_files,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.tic_tac_toe.environment import make_env
from tasks.tic_tac_toe.expert.config import (
    COLLECTION_SCHEMA,
    CollectionConfig,
    shard_schedule,
)
from tasks.tic_tac_toe.expert.planning import resolve_expert_plan
from tasks.tic_tac_toe.expert.probe import (
    ExpertCandidate,
    TicTacToePickPlaceProbe,
)
from tasks.tic_tac_toe.expert.quality import (
    MAXIMUM_GRIPPER_PENETRATION_M,
    is_recoverable_candidate_failure,
)
from tasks.tic_tac_toe.expert.recording import (
    DATASET_FPS,
    EEF_ROTATION_CONTINUITY,
    OBSERVATION_ACTION_ALIGNMENT,
    RECORDING_MODE,
    DatasetSnapshotRecorder,
    materialize_step_records,
)
from tasks.tic_tac_toe.expert.style import ttt_motion_style
from tasks.tic_tac_toe.layout import (
    SAMPLING_MODE,
    scene_config,
    scene_config_sha256,
    state_by_id,
)
from tasks.tic_tac_toe.split import load_split_manifest, production_rows


def _selection_distribution(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    fields = (
        "side_to_move",
        "bucket_id",
        "tactic",
        "occupied_count",
        "optimal_cell",
        "board_position",
        "active_zone",
        "yaw_mode",
    )
    return {
        field: dict(sorted(Counter(str(row[field]) for row in rows).items()))
        for field in fields
    }


def _active_pose_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    centers = [row["initial_state"]["active_piece"]["center_m"] for row in rows]
    yaws = [float(row["active_yaw_rad"]) for row in rows]
    return {
        "count": len(rows),
        "zone_counts": dict(
            sorted(Counter(row["active_zone"] for row in rows).items())
        ),
        "board_position_counts": dict(
            sorted(Counter(row["board_position"] for row in rows).items())
        ),
        "yaw_mode_counts": dict(
            sorted(Counter(row["yaw_mode"] for row in rows).items())
        ),
        "active_x_range_m": [
            min(center[0] for center in centers),
            max(center[0] for center in centers),
        ],
        "active_y_range_m": [
            min(center[1] for center in centers),
            max(center[1] for center in centers),
        ],
        "active_yaw_range_rad": [min(yaws), max(yaws)],
        "maximum_sampling_attempt": max(int(row["sampling_attempt"]) for row in rows),
    }


@dataclass
class TicTacToeTrial:
    selection_index: int
    state: dict[str, Any]
    instance: dict[str, Any]
    grasp_axis: str
    expert_candidate: dict[str, Any] | None = None
    planning_report: dict[str, Any] | None = None
    execution: dict[str, Any] | None = None
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selection": "production",
            "selection_index": self.selection_index,
            "state": self.state,
            "instance": self.instance,
            "grasp_axis": self.grasp_axis,
            "sampling_mode": SAMPLING_MODE,
            "expert_candidate": self.expert_candidate,
            "planning_report": self.planning_report,
            "execution": self.execution,
            "joint_unit": "radian",
            "path_family": "tic_tac_toe_position_adaptive_angle_candidates",
            "timings_s": dict(self.timings_s),
        }


def _reject_reason(result: dict[str, Any]) -> str:
    if "error" in result:
        return f"exception:{result['error'].split(':', 1)[0]}"
    if result.get("acquisition_failure"):
        return str(result["acquisition_failure"])
    diagnostics = result.get("diagnostics", {})
    if diagnostics.get("unexpected_contacts"):
        return "unexpected_robot_contact"
    if diagnostics.get("pre_release_loss") or result.get("pre_release_loss"):
        return "pre_release_loss"
    evaluation = result.get("final_evaluation", {})
    if not evaluation.get("task_success", False):
        return str(evaluation.get("failure_reason") or "task_success_false")
    if result.get("home_qpos_error_rad", 1.0) > 0.020:
        return "home_qpos_error"
    return "expert_failed"


def _hard_failures(result: dict[str, Any]) -> list[str]:
    failures = []
    diagnostics = result.get("diagnostics", {})
    if diagnostics.get("unexpected_contacts"):
        failures.append("unexpected_robot_contact")
    if float(diagnostics.get("maximum_penetration_m", 0.0)) > (
        MAXIMUM_GRIPPER_PENETRATION_M
    ):
        failures.append("excessive_penetration")
    if diagnostics.get("pre_release_loss"):
        failures.append("pre_release_loss")
    if "error" in result:
        failures.append("execution_exception")
    return failures


def _execute_candidate(
    row: dict[str, Any],
    *,
    selection_index: int,
    instance: Any,
    candidate: ExpertCandidate,
    planning_report: dict[str, Any],
    cadence: CadenceConfig,
) -> tuple[TicTacToeTrial, dict[str, Any], list[StepRecord], int, list[str]]:
    state = state_by_id(row["state_id"])
    trial = TicTacToeTrial(
        selection_index=selection_index,
        state=dict(state),
        instance=instance.to_dict(),
        grasp_axis=candidate.name,
        expert_candidate=candidate.to_dict(),
        planning_report=planning_report,
    )
    env = make_env(instance)
    recorder = DatasetSnapshotRecorder(
        env,
        every=cadence.control_ticks_per_sample,
    )
    probe = TicTacToePickPlaceProbe(
        env,
        recorder,
        action_hold_frames=cadence.action_hold_control_ticks,
    )
    recorder.bind_arm(probe.arm)
    result: dict[str, Any]
    records: list[StepRecord] = []
    started = perf_counter()
    try:
        probe.initialize(candidate)
        result = probe.execute(candidate)
    except Exception as error:
        result = {
            "success": False,
            "grasp_axis": candidate.name,
            "error": f"{type(error).__name__}: {error}",
            "exception": repr(error),
        }
    trial.timings_s["dynamic_execution"] = perf_counter() - started
    diagnostics = recorder.close()
    result["diagnostics"] = diagnostics
    snapshot_count = len(recorder.records)
    hard_failures = _hard_failures(result)
    if result.get("success") and not hard_failures:
        render_started = perf_counter()
        try:
            records = materialize_step_records(env, recorder.records)
        except Exception as error:
            result["success"] = False
            result["materialization_exception"] = repr(error)
            hard_failures.append("recording_materialization")
        finally:
            trial.timings_s["offline_render"] = perf_counter() - render_started
    env.close()
    trial.execution = result
    return trial, result, records, snapshot_count, hard_failures


def _write_collection_config(writer: LeRobotV21Writer, args: CollectionConfig) -> None:
    snapshot = {
        "task": "tic_tac_toe",
        "sampling_mode": SAMPLING_MODE,
        "scene_config": scene_config(),
        "scene_config_sha256": scene_config_sha256(),
        "motion_style_version": MOTION_STYLE_VERSION,
        "selection": "production",
        "split_manifest": str(args.split_manifest),
        "max_grasp_attempts": args.max_grasp_attempts,
        "grasp_candidates": {
            "angle_grid": "active_yaw_deg + range(0, 180, 10), modulo 180",
            "maximum_dynamic_candidates": args.max_grasp_attempts,
        },
        "preview_every": args.preview_every,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "limit": args.limit,
        "recording_mode": RECORDING_MODE,
        "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
        **args.cadence.to_dict(),
        "eef_rotation_continuity": EEF_ROTATION_CONTINUITY,
        "robot_initial_qpos_rad": ROBOT_INITIAL_QPOS_RAD.tolist(),
    }
    (writer.meta_dir / "collection_config.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n"
    )


def _write_source_snapshot(writer: LeRobotV21Writer) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[3]
    relative_paths = [
        "tasks/common/arm.py",
        "tasks/common/cadence.py",
        "tasks/common/eef_pose.py",
        "tasks/common/recorder.py",
        "tasks/common/scene_base.py",
        "tasks/assets/tic_tac_toe/model.py",
        "tasks/tic_tac_toe/catalog.py",
        "tasks/tic_tac_toe/environment.py",
        "tasks/tic_tac_toe/layout.py",
        "tasks/tic_tac_toe/split.py",
        "tasks/tic_tac_toe/success.py",
        "tasks/tic_tac_toe/expert/collection.py",
        "tasks/tic_tac_toe/expert/config.py",
        "tasks/tic_tac_toe/expert/merge.py",
        "tasks/tic_tac_toe/expert/planning.py",
        "tasks/tic_tac_toe/expert/probe.py",
        "tasks/tic_tac_toe/expert/quality.py",
        "tasks/tic_tac_toe/expert/recording.py",
    ]
    hashes = {
        relative: hashlib.sha256((project_root / relative).read_bytes()).hexdigest()
        for relative in relative_paths
    }
    git_head = os.environ.get("SO101_SOURCE_GIT_HEAD")
    if git_head is None:
        try:
            git_result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=project_root,
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError:
            git_result = None
        if git_result is not None and git_result.returncode == 0:
            git_head = git_result.stdout.strip()
    payload = {"git_head": git_head, "files_sha256": hashes}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["snapshot_sha256"] = hashlib.sha256(canonical).hexdigest()
    (writer.meta_dir / "source_snapshot.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    return payload


def validate_collection_dataset(
    root: Path,
    *,
    expected_episodes: int,
    require_all_previews: bool = False,
    expected_fps: int = DATASET_FPS,
) -> dict[str, Any]:
    """Decode and checksum every saved episode after collection."""
    info = json.loads((root / "meta" / "info.json").read_text())
    checksums = [
        json.loads(line)
        for line in (root / "meta" / "video_checksums.jsonl").read_text().splitlines()
        if line.strip()
    ]
    errors = []
    episode_reports = []
    if info.get("robot_type") != "sim_so101":
        errors.append("info.robot_type is not sim_so101")
    if info.get("fps") != expected_fps:
        errors.append(f"info.fps is {info.get('fps')}, expected {expected_fps}")
    if info.get("total_episodes") != expected_episodes:
        errors.append(
            f"info.total_episodes is {info.get('total_episodes')}, expected {expected_episodes}"
        )
    if len(checksums) != expected_episodes:
        errors.append(
            f"checksum rows are {len(checksums)}, expected {expected_episodes}"
        )
    expected_features = {STATE_KEY, ACTION_KEY, EEF_STATE_KEY, EEF_ACTION_KEY}
    if not expected_features <= set(info.get("features", {})):
        errors.append("required joint/EEF features are missing")
    if not expected_features <= set(info.get("units", {})):
        errors.append("required unit declarations are missing")
    for episode_index in range(expected_episodes):
        parquet_path = (
            root / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
        )
        frame_count = int(pq.read_metadata(parquet_path).num_rows)
        schema = pq.read_schema(parquet_path)
        expected_vector_types = {
            STATE_KEY: pa.list_(pa.float32(), 6),
            ACTION_KEY: pa.list_(pa.float32(), 6),
            EEF_STATE_KEY: pa.list_(pa.float32(), 7),
            EEF_ACTION_KEY: pa.list_(pa.float32(), 7),
        }
        for name, expected_type in expected_vector_types.items():
            if schema.field(name).type != expected_type:
                errors.append(
                    f"episode {episode_index} {name} type is "
                    f"{schema.field(name).type}, expected {expected_type}"
                )
        checksum = next(
            (
                row["sha256"]
                for row in checksums
                if row["episode_index"] == episode_index
            ),
            None,
        )
        if checksum is None:
            errors.append(f"episode {episode_index} has no checksum row")
            continue
        try:
            report = validate_episode_files(
                root,
                episode_index,
                frame_count,
                checksum,
            )
            episode_reports.append({"episode_index": episode_index, **report})
        except Exception as error:
            errors.append(f"episode {episode_index}: {type(error).__name__}: {error}")
        if require_all_previews:
            preview_path = (
                root
                / "videos"
                / "chunk-000"
                / "preview"
                / f"episode_{episode_index:06d}.mp4"
            )
            if not preview_path.exists():
                errors.append(f"episode {episode_index} has no preview")
            else:
                expected_preview_hash = checksum.get("preview")
                if expected_preview_hash is None:
                    errors.append(f"episode {episode_index} preview has no checksum")
                elif hashlib.sha256(preview_path.read_bytes()).hexdigest() != (
                    expected_preview_hash
                ):
                    errors.append(f"episode {episode_index} preview checksum mismatch")
                decoded = subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-v",
                        "error",
                        "-i",
                        str(preview_path),
                        "-f",
                        "null",
                        "-",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if decoded.returncode != 0:
                    errors.append(
                        f"episode {episode_index} preview decode failed: "
                        f"{decoded.stderr.strip()}"
                    )
    file_counts = {
        "parquet": len(list((root / "data" / "chunk-000").glob("episode_*.parquet"))),
        "trace": len(list((root / "meta" / "expert_traces").glob("episode_*.json"))),
        **{
            key: len(list((root / "videos" / "chunk-000" / key).glob("episode_*.mp4")))
            for key in VIDEO_KEYS
        },
    }
    if require_all_previews:
        file_counts["preview"] = len(
            list((root / "videos" / "chunk-000" / "preview").glob("episode_*.mp4"))
        )
    for name, count in file_counts.items():
        if count != expected_episodes:
            errors.append(f"{name} file count is {count}, expected {expected_episodes}")
    return {
        "passed": not errors,
        "expected_episodes": expected_episodes,
        "validated_episodes": len(episode_reports),
        "file_counts": file_counts,
        "errors": errors,
        "episode_reports": episode_reports,
    }


def collect(args: CollectionConfig) -> dict[str, Any]:
    cadence = args.cadence
    split_manifest = load_split_manifest(args.split_manifest)
    full_schedule = production_rows(split_manifest)
    schedule = shard_schedule(
        full_schedule,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        limit=args.limit,
    )
    writer = LeRobotV21Writer(
        args.output_dir,
        fps=cadence.dataset_fps,
        overwrite=args.overwrite,
    )
    _write_collection_config(writer, args)
    source_snapshot = _write_source_snapshot(writer)
    shutil.copy2(args.split_manifest, writer.meta_dir / "split_manifest.json")
    collection_started = perf_counter()
    episode_index = 0
    attempt_index = 0
    success_at_2 = 0
    top1_successes = 0
    hard_failure_rows: list[dict[str, Any]] = []
    recovered_candidate_failures: list[dict[str, Any]] = []
    selected_episodes = []
    outcome_counts: Counter[str] = Counter()
    stop_reason: str | None = None

    for selection_index, row in schedule:
        state_success = False
        state_hard_failure_rows: list[dict[str, Any]] = []
        try:
            resolved = resolve_expert_plan(
                row["state_id"],
                int(row["layout_seed"]),
                max_candidates=args.max_grasp_attempts,
            )
        except Exception as error:
            failure = {
                "selection_index": selection_index,
                "state_id": row["state_id"],
                "layout_seed": row["layout_seed"],
                "failures": ["expert_planning"],
                "error": f"{type(error).__name__}: {error}",
            }
            hard_failure_rows.append(failure)
            outcome_counts["expert_planning"] += 1
            stop_reason = f"expert_planning_failed:{row['state_id']}"
            break
        for rank, candidate in enumerate(resolved.candidates, start=1):
            attempt_index += 1
            trial, result, records, snapshot_count, hard_failures = _execute_candidate(
                row,
                selection_index=selection_index,
                instance=resolved.instance,
                candidate=candidate,
                planning_report=resolved.planning_report,
                cadence=cadence,
            )
            if hard_failures:
                state_hard_failure_rows.append(
                    {
                        "selection_index": selection_index,
                        "state_id": row["state_id"],
                        "layout_seed": row["layout_seed"],
                        "grasp_axis": candidate.name,
                        "expert_candidate": candidate.to_dict(),
                        "failures": hard_failures,
                    }
                )
            execution_success = bool(
                result.get("success") and records and not hard_failures
            )
            reject_reason = None if execution_success else _reject_reason(result)
            if execution_success:
                write_started = perf_counter()
                try:
                    writer.write_episode(
                        episode_index=episode_index,
                        records=records,
                        save_preview=True,
                        task=state_by_id(row["state_id"])["instruction"],
                    )
                except Exception as error:
                    execution_success = False
                    reject_reason = (
                        f"data_integrity:episode_write:{type(error).__name__}"
                    )
                    result["episode_write_exception"] = repr(error)
                    hard_failures.append("episode_write")
                    state_hard_failure_rows.append(
                        {
                            "selection_index": selection_index,
                            "state_id": row["state_id"],
                            "layout_seed": row["layout_seed"],
                            "grasp_axis": candidate.name,
                            "failures": ["episode_write"],
                        }
                    )
                finally:
                    trial.timings_s["video_parquet_write"] = (
                        perf_counter() - write_started
                    )
            writer.write_trial_result(
                attempt_index=attempt_index,
                episode_index=episode_index if execution_success else None,
                trial=trial,
                success=execution_success,
                frame_count=snapshot_count,
                reject_reason=reject_reason,
                records=records if execution_success else None,
            )
            outcome_counts["success" if execution_success else str(reject_reason)] += 1
            if execution_success:
                state_success = True
                success_at_2 += 1
                top1_successes += int(rank == 1)
                selected_episodes.append(
                    {
                        "episode_index": episode_index,
                        "selection_index": selection_index,
                        "attempt_index": attempt_index,
                        "grasp_rank": rank,
                        "grasp_axis": candidate.name,
                        "expert_candidate": candidate.to_dict(),
                        "sampling_attempt": resolved.instance.sampling_attempt,
                        "active_zone": resolved.instance.active_zone,
                        "yaw_mode": resolved.instance.yaw_mode,
                        "active_yaw_rad": resolved.instance.active_yaw_rad,
                        **row,
                        "board_position": resolved.instance.board_position,
                        "initial_state": trial.instance,
                        "frame_count": len(records),
                        "motion_style": (
                            None
                            if candidate.geometry_level == "legacy"
                            else ttt_motion_style(
                                row["state_id"], int(row["layout_seed"])
                            ).to_dict()
                        ),
                    }
                )
                print(
                    f"saved episode={episode_index:06d} selection={selection_index} "
                    f"state={row['state_id']} seed={row['layout_seed']} "
                    f"grasp={candidate.name} rank={rank} frames={len(records)}",
                    flush=True,
                )
                episode_index += 1
                del records
                gc.collect()
                break
            print(
                f"rejected selection={selection_index} state={row['state_id']} "
                f"seed={row['layout_seed']} grasp={candidate.name} reason={reject_reason}",
                flush=True,
            )
            del records
            gc.collect()
            if {"recording_materialization", "episode_write"} & set(hard_failures):
                break
        for failure in state_hard_failure_rows:
            if is_recoverable_candidate_failure(
                failure["failures"],
                state_success=state_success,
            ):
                recovered_candidate_failures.append(failure)
            else:
                hard_failure_rows.append(failure)
        if not state_success:
            stop_reason = f"state_failed_after_declared_candidates:{row['state_id']}"
            break

    if episode_index:
        writer.write_metadata(total_episodes=episode_index)
    attempted_instances = len(
        {row["selection_index"] for row in selected_episodes}
    ) + int(stop_reason is not None)
    success_rate = success_at_2 / attempted_instances if attempted_instances else 0.0
    expected_saved = len(schedule)
    dataset_validation = (
        validate_collection_dataset(
            args.output_dir,
            expected_episodes=expected_saved,
            require_all_previews=True,
            expected_fps=cadence.dataset_fps,
        )
        if episode_index and episode_index == expected_saved
        else {
            "passed": False,
            "expected_episodes": expected_saved,
            "validated_episodes": 0,
            "errors": [
                "saved episode count does not match the expected validation count"
            ],
        }
    )
    automatic_checks_passed = bool(
        not hard_failure_rows
        and dataset_validation["passed"]
        and episode_index == len(schedule)
    )
    collection_manifest = {
        "schema": COLLECTION_SCHEMA,
        "task": "tic_tac_toe",
        "sampling_mode": SAMPLING_MODE,
        "scene_config": scene_config(),
        "scene_config_sha256": scene_config_sha256(),
        "motion_style_version": MOTION_STYLE_VERSION,
        "selection": "production",
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "split_version": split_manifest["version"],
        "source_snapshot_sha256": source_snapshot["snapshot_sha256"],
        "scheduled_instances": len(schedule),
        "full_scheduled_instances": len(full_schedule),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "attempted_instances": attempted_instances,
        "saved_episodes": episode_index,
        "candidate_attempts": attempt_index,
        "top1_successes": top1_successes,
        "top1_success_rate": (
            top1_successes / attempted_instances if attempted_instances else 0.0
        ),
        "success_at_2": success_at_2,
        "success_at_2_rate": success_rate,
        "hard_failures": hard_failure_rows,
        "recovered_candidate_failures": recovered_candidate_failures,
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "stop_reason": stop_reason,
        "recording_mode": RECORDING_MODE,
        "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
        **cadence.to_dict(),
        "eef_rotation_continuity": EEF_ROTATION_CONTINUITY,
        "collection_wall_time_s": perf_counter() - collection_started,
        "selected_episodes": selected_episodes,
        "state_distribution": _selection_distribution(selected_episodes),
        "active_pose_distribution": _active_pose_distribution(selected_episodes),
        "dataset_validation": dataset_validation,
        "automatic_checks_passed": automatic_checks_passed,
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(collection_manifest, indent=2, ensure_ascii=False) + "\n"
    )
    validation_report = {
        "gate": f"{SAMPLING_MODE}_production_collection",
        "task": "tic_tac_toe",
        "sampling_mode": SAMPLING_MODE,
        "scene_config_sha256": scene_config_sha256(),
        "automatic_checks_passed": automatic_checks_passed,
        "next_stage_allowed": automatic_checks_passed,
        "manual_review_status": "not_required",
        "summary": {
            "scheduled_instances": len(schedule),
            "full_scheduled_instances": len(full_schedule),
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "attempted_instances": attempted_instances,
            "saved_episodes": episode_index,
            "success_at_2_rate": success_rate,
            "hard_failure_count": len(hard_failure_rows),
            "recovered_candidate_failure_count": len(recovered_candidate_failures),
            "dataset_validation_passed": dataset_validation["passed"],
        },
        "failed_samples": hard_failure_rows,
        "recovered_candidate_failures": recovered_candidate_failures,
        "video_index": [
            {
                "episode_index": row["episode_index"],
                "state_id": row["state_id"],
                "preview": (
                    f"videos/chunk-000/preview/episode_{row['episode_index']:06d}.mp4"
                ),
            }
            for row in selected_episodes
        ],
    }
    (writer.meta_dir / "validation_report.json").write_text(
        json.dumps(validation_report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(validation_report["summary"], ensure_ascii=False), flush=True)
    if not automatic_checks_passed:
        raise RuntimeError(
            f"production collection gate failed; evidence retained at {args.output_dir}"
        )
    return collection_manifest


__all__ = [
    "COLLECTION_SCHEMA",
    "CollectionConfig",
    "TicTacToeTrial",
    "collect",
    "validate_collection_dataset",
]
