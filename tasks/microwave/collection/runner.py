"""Collect one isolated Microwave task shard from the frozen S3 plan."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from tasks.common.cadence import CadenceConfig
from tasks.common.recorder import LeRobotV21Writer, StepRecord
from tasks.microwave.catalog import TASKS, MicrowaveTaskSpec, get_task
from tasks.microwave.collection.recording import (
    DATASET_FPS,
    EEF_ROTATION_CONTINUITY,
    OBSERVATION_ACTION_ALIGNMENT,
    RECORDING_MODE,
    DatasetSnapshotRecorder,
    StepSnapshot,
    materialize_step_records,
)
from tasks.microwave.collection_plan import (
    KNOB_INITIAL_MODE,
    PLAN_SCHEMA,
    MicrowaveCollectionPlan,
    PlannedEpisodeConfig,
    config_for_attempt,
    get_task_plan,
    iter_task_slots,
    load_collection_plan,
)
from tasks.microwave.environment import make_env
from tasks.microwave.expert import execute_expert, knob_endpoint_error_limit_rad
from tasks.microwave.probe import (
    _action_norm_evaluation,
    _composite_action_norm_evaluation,
    _safety_evaluation,
)

COLLECTION_SCHEMA = PLAN_SCHEMA
MINIMUM_SUCCESS_RATE = 0.80
MAX_PARALLEL_TASKS = 7
S3_V2_SUITE_CASE_COUNT = 1131
FORMAL_DATASET_NAME_PATTERN = re.compile(r"(?P<timestamp>\d{12})_real_quota_v2")


@dataclass(frozen=True)
class TaskShardRequest:
    """Pickle-safe unit submitted by the seven-worker collection orchestrator."""

    output_dir: Path
    task_id: str
    overwrite: bool = False
    save_preview: bool = True
    expert_hz: int = 50
    dataset_fps: int = DATASET_FPS

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "task_id", get_task(self.task_id).task_id)
        CadenceConfig(expert_hz=self.expert_hz, dataset_fps=self.dataset_fps)


@dataclass(frozen=True)
class PreflightTaskRequest:
    output_dir: Path
    task_id: str
    overwrite: bool = False
    save_preview: bool = True
    expert_hz: int = 50
    dataset_fps: int = DATASET_FPS

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "task_id", get_task(self.task_id).task_id)
        CadenceConfig(expert_hz=self.expert_hz, dataset_fps=self.dataset_fps)


@dataclass
class MicrowaveCollectionTrial:
    planned: PlannedEpisodeConfig
    expert: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None
    safety: dict[str, Any] | None = None
    action_norms: dict[str, Any] | None = None
    knob_endpoints: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    tiramisu_candidate: dict[str, Any] | None = None
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.planned.to_dict(),
            "expert": self.expert,
            "diagnostics": self.diagnostics,
            "safety": self.safety,
            "action_norms": self.action_norms,
            "knob_endpoints": list(self.knob_endpoints),
            "error": self.error,
            "tiramisu_candidate": self.tiramisu_candidate,
            "recording_mode": RECORDING_MODE,
            "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
            "eef_rotation_continuity": EEF_ROTATION_CONTINUITY,
            "timings_s": dict(self.timings_s),
        }


@dataclass
class _AttemptExecution:
    trial: MicrowaveCollectionTrial
    snapshots: list[StepSnapshot]
    accepted: bool
    hard_failure: bool
    reject_reason: str | None


def _planned_metadata(
    planned: PlannedEpisodeConfig,
    *,
    tiramisu_candidate: dict[str, Any] | None = None,
    knob_endpoints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    metadata = {
        "task_index": planned.task_index,
        "task_id": planned.task_id,
        "plan_slot": planned.plan_slot,
        "global_slot": planned.global_slot,
        "retry_index": planned.retry_index,
        "seed": planned.seed,
        "path_template": planned.path_template,
        "tempo_profile": planned.tempo_profile,
        "strata": dict(planned.strata),
        "episode_config": planned.episode_config.to_dict(),
    }
    if tiramisu_candidate is not None:
        metadata["tiramisu_candidate"] = dict(tiramisu_candidate)
    if knob_endpoints:
        metadata["knob_endpoints"] = list(knob_endpoints)
    return metadata


def _knob_endpoints(
    spec: MicrowaveTaskSpec,
    expert: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if expert is None:
        return []
    if spec.is_long_horizon:
        phases = expert.get("phases", ())
        return [
            dict(phase["knob_endpoint"])
            for phase in phases
            if str(phase.get("task_id", "")).startswith("turn_knob_")
            and isinstance(phase.get("knob_endpoint"), dict)
        ]
    endpoint = expert.get("knob_endpoint")
    return [dict(endpoint)] if isinstance(endpoint, dict) else []


def _knob_endpoint_gate(
    spec: MicrowaveTaskSpec,
    endpoints: list[dict[str, Any]],
    *,
    expected_target_rad: float,
) -> bool:
    expected = sum(step.startswith("turn_knob_") for step in spec.steps)
    if expected == 0:
        return not endpoints
    if len(endpoints) != expected:
        return False
    required_fields = {
        "requested_angle_rad",
        "final_angle_rad",
        "absolute_error_rad",
        "maximum_stable_error_rad",
        "stable_samples_rad",
        "stability_span_rad",
    }
    endpoint_error_limit_rad = knob_endpoint_error_limit_rad(spec.task_id)
    for endpoint in endpoints:
        if not required_fields.issubset(endpoint):
            return False
        try:
            maximum_error = float(endpoint["maximum_stable_error_rad"])
            samples = [float(value) for value in endpoint["stable_samples_rad"]]
            scalars = [
                maximum_error,
                float(endpoint["requested_angle_rad"]),
                float(endpoint["final_angle_rad"]),
                float(endpoint["absolute_error_rad"]),
                float(endpoint["stability_span_rad"]),
                *samples,
            ]
        except (TypeError, ValueError):
            return False
        computed_errors = [
            abs(value - float(endpoint["requested_angle_rad"])) for value in samples
        ]
        if (
            len(samples) != 3
            or not all(math.isfinite(value) for value in scalars)
            or maximum_error > endpoint_error_limit_rad
            or not math.isclose(
                float(endpoint["requested_angle_rad"]),
                expected_target_rad,
                abs_tol=1e-9,
            )
            or not math.isclose(
                float(endpoint["final_angle_rad"]), samples[-1], abs_tol=1e-9
            )
            or not math.isclose(
                float(endpoint["absolute_error_rad"]),
                computed_errors[-1],
                abs_tol=1e-9,
            )
            or not math.isclose(maximum_error, max(computed_errors), abs_tol=1e-9)
            or not math.isclose(
                float(endpoint["stability_span_rad"]),
                max(samples) - min(samples),
                abs_tol=1e-9,
            )
        ):
            return False
    return True


def _tiramisu_candidate(
    spec: MicrowaveTaskSpec,
    expert: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if expert is None or "place_tiramisu_in_drawer" not in spec.steps:
        return None
    if spec.is_long_horizon:
        phase = next(
            (
                item
                for item in expert.get("phases", ())
                if item.get("task_id") == "place_tiramisu_in_drawer"
            ),
            None,
        )
        plan = None if phase is None else phase.get("tiramisu_plan")
    else:
        plan = expert.get("tiramisu_plan")
    grasp = None if plan is None else plan.get("grasp")
    if not isinstance(grasp, dict):
        return None
    candidate_id = str(grasp["candidate_id"])
    return {
        "candidate_id": candidate_id,
        "grasp_axis": candidate_id.split("_", maxsplit=1)[0],
        "fixed_jaw_side": str(grasp["fixed_jaw_side"]),
    }


def _execute_attempt(
    spec: MicrowaveTaskSpec,
    planned: PlannedEpisodeConfig,
    cadence: CadenceConfig,
) -> _AttemptExecution:
    config = planned.episode_config
    env = make_env(episode_config=config)
    recorder = DatasetSnapshotRecorder(
        env,
        spec,
        every=cadence.control_ticks_per_sample,
    )
    trial = MicrowaveCollectionTrial(planned=planned)
    started = perf_counter()
    try:
        try:
            trial.expert = execute_expert(
                env,
                spec,
                recorder,
                config,
                action_hold_frames=cadence.action_hold_control_ticks,
            )
        except Exception as error:
            trial.error = f"{type(error).__name__}: {error}"
        trial.timings_s["dynamic_execution"] = perf_counter() - started
        trial.diagnostics = recorder.close()
        trial.safety = _safety_evaluation(spec.task_id, trial.diagnostics)
        if trial.expert is not None:
            trial.action_norms = (
                _composite_action_norm_evaluation(
                    trial.expert,
                    trial.diagnostics,
                    episode_task_id=spec.task_id,
                )
                if spec.is_long_horizon
                else _action_norm_evaluation(
                    spec.task_id,
                    trial.expert,
                    trial.diagnostics,
                )
            )
        trial.knob_endpoints = _knob_endpoints(spec, trial.expert)
        expert_success = bool(
            trial.expert is not None
            and trial.expert["evaluation"].get("success") is True
        )
        action_norms_passed = bool(
            trial.action_norms is not None and trial.action_norms["passed"] is True
        )
        safety_passed = bool(trial.safety["passed"] is True)
        knob_endpoint_passed = _knob_endpoint_gate(
            spec,
            trial.knob_endpoints,
            expected_target_rad=config.knob_final_angle_rad,
        )
        accepted = bool(
            expert_success
            and action_norms_passed
            and safety_passed
            and knob_endpoint_passed
        )
        recorder.finalize(success=accepted)
        trial.tiramisu_candidate = _tiramisu_candidate(spec, trial.expert)
        if not safety_passed:
            reject_reason = "safety_gate"
        elif trial.error is not None:
            reject_reason = "expert_exception"
        elif not expert_success:
            reject_reason = "semantic_failure"
        elif not knob_endpoint_passed:
            reject_reason = "knob_endpoint_gate"
        elif not action_norms_passed:
            reject_reason = "action_norm_gate"
        else:
            reject_reason = None
        return _AttemptExecution(
            trial=trial,
            snapshots=list(recorder.records),
            accepted=accepted,
            hard_failure=False,
            reject_reason=reject_reason,
        )
    finally:
        env.close()


def _materialize(
    planned: PlannedEpisodeConfig,
    snapshots: list[StepSnapshot],
) -> list[StepRecord]:
    render_env = make_env(episode_config=planned.episode_config)
    try:
        return materialize_step_records(render_env, snapshots)
    finally:
        render_env.close()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _plan_payload(plan: MicrowaveCollectionPlan) -> dict[str, Any]:
    to_dict = getattr(plan, "to_dict", None)
    if to_dict is None:
        raise TypeError("microwave collection plan must provide to_dict()")
    payload = dict(to_dict())
    if payload.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"Microwave formal collection requires schema {PLAN_SCHEMA}")
    return payload


def _write_source_snapshot(writer: LeRobotV21Writer) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[3]
    relative_paths = (
        "tasks/common/arm.py",
        "tasks/common/cadence.py",
        "tasks/common/eef_pose.py",
        "tasks/common/recorder.py",
        "tasks/common/scene_base.py",
        "tasks/assets/microwave/model.py",
        "tasks/microwave/catalog.py",
        "tasks/microwave/cli.py",
        "tasks/microwave/data/collection_plan.json",
        "tasks/microwave/collection_plan.py",
        "tasks/microwave/config.py",
        "tasks/microwave/environment.py",
        "tasks/microwave/expert.py",
        "tasks/microwave/probe.py",
        "tasks/microwave/strategy.py",
        "tasks/microwave/success.py",
        "tasks/microwave/tiramisu_planner.py",
        "tasks/microwave/collection/recording.py",
        "tasks/microwave/collection/runner.py",
        "tasks/microwave/collection/merge.py",
        "tasks/microwave/collection/validation.py",
    )
    hashes = {
        relative: hashlib.sha256((project_root / relative).read_bytes()).hexdigest()
        for relative in relative_paths
    }
    git_result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    git_head = os.environ.get("SO101_SOURCE_GIT_HEAD")
    if git_head is None and git_result.returncode == 0:
        git_head = git_result.stdout.strip()
    payload = {"git_head": git_head, "files_sha256": hashes}
    payload["snapshot_sha256"] = _canonical_sha256(payload)
    (writer.meta_dir / "source_snapshot.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    return payload


def _group_success_rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, list[bool]]] = {
        "path_templates": defaultdict(list),
        "tempo_profiles": defaultdict(list),
        "tiramisu_sides": defaultdict(list),
        "knob_initial_modes": defaultdict(list),
    }
    for row in rows:
        success = bool(row["success"])
        groups["path_templates"][row["path_template"]].append(success)
        groups["tempo_profiles"][row["tempo_profile"]].append(success)
        side = row.get("tiramisu_side")
        if side is not None:
            groups["tiramisu_sides"][side].append(success)
        knob_mode = row.get("knob_initial_mode")
        if knob_mode is not None:
            groups["knob_initial_modes"][knob_mode].append(success)
    result: dict[str, Any] = {}
    for family, members in groups.items():
        result[family] = {
            name: {
                "attempts": len(outcomes),
                "successes": sum(outcomes),
                "success_rate": sum(outcomes) / len(outcomes),
                "passed": sum(outcomes) / len(outcomes) >= MINIMUM_SUCCESS_RATE,
            }
            for name, outcomes in sorted(members.items())
        }
    return result


def _candidate_coverage(selected: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row["tiramisu_candidate"]
        for row in selected
        if row.get("tiramisu_candidate") is not None
    ]
    if not candidates:
        return None
    axes = Counter(candidate["grasp_axis"] for candidate in candidates)
    fixed_sides = Counter(candidate["fixed_jaw_side"] for candidate in candidates)
    minimum = 0.20 * len(candidates)
    unique_ids = {candidate["candidate_id"] for candidate in candidates}
    checks = {
        "x_y_axes_at_least_20_percent": all(
            axes[axis] >= minimum for axis in ("x", "y")
        ),
        "fixed_sides_at_least_20_percent": all(
            fixed_sides[side] >= minimum for side in ("negative", "positive")
        ),
        "at_least_8_candidate_ids": len(unique_ids) >= 8,
    }
    return {
        "attempts": len(candidates),
        "grasp_axes": dict(sorted(axes.items())),
        "fixed_jaw_sides": dict(sorted(fixed_sides.items())),
        "unique_candidate_ids": sorted(unique_ids),
        "checks": checks,
        "passed": all(checks.values()),
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def collect_task_shard(
    output_dir: Path,
    task_id: str,
    *,
    overwrite: bool = False,
    save_preview: bool = True,
    plan: MicrowaveCollectionPlan | None = None,
    expert_hz: int = 50,
    dataset_fps: int = DATASET_FPS,
) -> dict[str, Any]:
    """Fill one task's planned slots, retaining every failed attempt as evidence."""
    cadence = CadenceConfig(expert_hz=expert_hz, dataset_fps=dataset_fps)
    plan = load_collection_plan() if plan is None else plan
    spec = get_task(task_id)
    task_plan = get_task_plan(spec.task_id, plan)
    slots = iter_task_slots(spec.task_id, plan)
    if len(slots) != task_plan.episodes:
        raise ValueError("task plan slot count differs from its episode quota")
    if task_plan.max_attempts != 2 * task_plan.episodes:
        raise ValueError("Microwave task max_attempts must equal twice its quota")

    writer = LeRobotV21Writer(
        Path(output_dir),
        fps=cadence.dataset_fps,
        overwrite=overwrite,
    )
    plan_payload = _plan_payload(plan)
    plan_sha256 = _canonical_sha256(plan_payload)
    _write_json(writer.meta_dir / "collection_plan.json", plan_payload)
    source_snapshot = _write_source_snapshot(writer)

    selected: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    outcome_counts: Counter[str] = Counter()
    hard_failures: list[dict[str, Any]] = []
    attempt_index = 0
    stop_reason: str | None = None
    started = perf_counter()

    for slot in slots:
        retry_index = 0
        slot_succeeded = False
        while attempt_index < task_plan.max_attempts:
            planned = config_for_attempt(
                spec.task_id,
                slot.plan_slot,
                retry_index,
                plan,
            )
            if (
                planned.task_id != spec.task_id
                or planned.plan_slot != slot.plan_slot
                or planned.retry_index != retry_index
            ):
                raise ValueError("planned attempt identity differs from its slot")
            attempt_index += 1
            execution = _execute_attempt(spec, planned, cadence)
            trial = execution.trial
            metadata = _planned_metadata(
                planned,
                tiramisu_candidate=trial.tiramisu_candidate,
                knob_endpoints=trial.knob_endpoints,
            )
            records: list[StepRecord] = []
            success = execution.accepted
            reject_reason = execution.reject_reason
            fatal_write_error: Exception | None = None

            if success:
                render_started = perf_counter()
                try:
                    records = _materialize(planned, execution.snapshots)
                except Exception as error:
                    success = False
                    execution.hard_failure = True
                    reject_reason = (
                        f"data_integrity:offline_render:{type(error).__name__}"
                    )
                    trial.error = repr(error)
                finally:
                    trial.timings_s["offline_render"] = perf_counter() - render_started

            if success:
                write_started = perf_counter()
                try:
                    writer.write_episode(
                        episode_index=len(selected),
                        records=records,
                        save_preview=save_preview,
                        task=task_plan.instruction,
                        trace_metadata=metadata,
                    )
                except Exception as error:
                    success = False
                    execution.hard_failure = True
                    reject_reason = (
                        f"data_integrity:episode_write:{type(error).__name__}"
                    )
                    trial.error = repr(error)
                    fatal_write_error = error
                finally:
                    trial.timings_s["video_parquet_write"] = (
                        perf_counter() - write_started
                    )

            try:
                writer.write_trial_result(
                    attempt_index=attempt_index,
                    episode_index=len(selected) if success else None,
                    trial=trial,
                    success=success,
                    frame_count=len(execution.snapshots),
                    reject_reason=reject_reason,
                    records=records if success else None,
                    trial_metadata=metadata,
                )
            except Exception as error:
                success = False
                execution.hard_failure = True
                reject_reason = f"data_integrity:trial_write:{type(error).__name__}"
                fatal_write_error = error

            attempt_row = {
                "attempt_index": attempt_index,
                "plan_slot": planned.plan_slot,
                "retry_index": planned.retry_index,
                "path_template": planned.path_template,
                "tempo_profile": planned.tempo_profile,
                "tiramisu_side": (
                    None
                    if planned.episode_config.tiramisu is None
                    else planned.episode_config.tiramisu.requested_side
                ),
                "knob_initial_mode": planned.strata.get(KNOB_INITIAL_MODE),
                "success": success,
                "reject_reason": reject_reason,
            }
            attempt_rows.append(attempt_row)
            outcome_counts["success" if success else str(reject_reason)] += 1

            if success:
                selected.append(
                    {
                        "episode_index": len(selected),
                        "instruction": task_plan.instruction,
                        **metadata,
                        "frame_count": len(records),
                        "attempt_index": attempt_index,
                    }
                )
                print(
                    f"saved task={spec.task_id} episode={len(selected) - 1:06d} "
                    f"slot={planned.plan_slot} retry={retry_index} "
                    f"seed={planned.seed} frames={len(records)}",
                    flush=True,
                )
                slot_succeeded = True
            else:
                print(
                    f"rejected task={spec.task_id} slot={planned.plan_slot} "
                    f"retry={retry_index} seed={planned.seed} reason={reject_reason}",
                    flush=True,
                )

            if execution.hard_failure or fatal_write_error is not None:
                hard_failures.append(
                    {
                        **metadata,
                        "attempt_index": attempt_index,
                        "reject_reason": reject_reason,
                    }
                )
                stop_reason = str(reject_reason)
                break
            if slot_succeeded:
                break
            retry_index += 1
            del records
            gc.collect()

        if stop_reason is not None:
            break
        if not slot_succeeded:
            stop_reason = "maximum_attempts_exhausted"
            break

    if selected:
        try:
            writer.write_metadata(total_episodes=len(selected))
        except Exception as error:
            stop_reason = f"data_integrity:metadata_write:{type(error).__name__}"
            hard_failures.append(
                {
                    "task_index": spec.task_index,
                    "task_id": spec.task_id,
                    "reject_reason": stop_reason,
                    "error": repr(error),
                }
            )

    success_rates = _group_success_rates(attempt_rows)
    expected_knob_modes = set(getattr(task_plan, "knob_initial_mode_quotas", {}))
    actual_knob_modes = set(success_rates["knob_initial_modes"])
    rate_checks = {
        "task": bool(
            attempt_rows and len(selected) / len(attempt_rows) >= MINIMUM_SUCCESS_RATE
        ),
        "paths": all(row["passed"] for row in success_rates["path_templates"].values()),
        "tempos": all(
            row["passed"] for row in success_rates["tempo_profiles"].values()
        ),
        "tiramisu_sides": all(
            row["passed"] for row in success_rates["tiramisu_sides"].values()
        ),
        "knob_initial_modes": bool(
            actual_knob_modes == expected_knob_modes
            and all(
                row["passed"] for row in success_rates["knob_initial_modes"].values()
            )
        ),
    }
    candidate_coverage = _candidate_coverage(selected)
    automatic_checks_passed = bool(
        not hard_failures
        and stop_reason is None
        and len(selected) == task_plan.episodes
        and all(rate_checks.values())
        and (candidate_coverage is None or candidate_coverage["passed"])
    )
    manifest = {
        "schema": COLLECTION_SCHEMA,
        "task": "microwave",
        "task_index": spec.task_index,
        "task_id": spec.task_id,
        "instruction": task_plan.instruction,
        "requested_episodes": task_plan.episodes,
        "successful_episodes": len(selected),
        "attempts": attempt_index,
        "max_attempts": task_plan.max_attempts,
        "minimum_success_rate": MINIMUM_SUCCESS_RATE,
        "path_tempo_quotas": list(task_plan.path_tempo_quotas),
        "knob_initial_mode_quotas": dict(
            getattr(task_plan, "knob_initial_mode_quotas", {})
        ),
        "success_rates": success_rates,
        "rate_checks": rate_checks,
        "tiramisu_candidate_coverage": candidate_coverage,
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "hard_failures": hard_failures,
        "stop_reason": stop_reason,
        "plan_sha256": plan_sha256,
        "source_snapshot_sha256": source_snapshot["snapshot_sha256"],
        "recording_mode": RECORDING_MODE,
        "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
        **cadence.to_dict(),
        "eef_rotation_continuity": EEF_ROTATION_CONTINUITY,
        "collection_wall_time_s": perf_counter() - started,
        "selected_episodes": selected,
        "automatic_checks_passed": automatic_checks_passed,
    }
    _write_json(writer.meta_dir / "collection_manifest.json", manifest)
    _write_json(
        writer.meta_dir / "validation_report.json",
        {
            "gate": "microwave_s3_task_shard",
            "task_index": spec.task_index,
            "task_id": spec.task_id,
            "automatic_checks_passed": automatic_checks_passed,
            "next_stage_allowed": automatic_checks_passed,
            "manual_review_status": "required",
            "summary": {
                "requested_episodes": task_plan.episodes,
                "successful_episodes": len(selected),
                "attempts": attempt_index,
                "hard_failure_count": len(hard_failures),
            },
        },
    )
    if not automatic_checks_passed:
        raise RuntimeError(
            f"Microwave task shard gate failed; evidence retained at {output_dir}"
        )
    return manifest


def run_task_shard(request: TaskShardRequest) -> dict[str, Any]:
    """ProcessPool-compatible entry point for one independent task shard."""
    return collect_task_shard(
        request.output_dir,
        request.task_id,
        overwrite=request.overwrite,
        save_preview=request.save_preview,
        expert_hz=request.expert_hz,
        dataset_fps=request.dataset_fps,
    )


def run_preflight_task(request: PreflightTaskRequest) -> dict[str, Any]:
    """Write one complete collection-profile episode for a task preflight."""
    plan = load_collection_plan()
    spec = get_task(request.task_id)
    task_plan = get_task_plan(spec.task_id, plan)
    planned = config_for_attempt(spec.task_id, 0, 0, plan)
    cadence = CadenceConfig(
        expert_hz=request.expert_hz,
        dataset_fps=request.dataset_fps,
    )
    writer = LeRobotV21Writer(
        request.output_dir,
        fps=cadence.dataset_fps,
        overwrite=request.overwrite,
    )
    plan_payload = _plan_payload(plan)
    _write_json(writer.meta_dir / "collection_plan.json", plan_payload)
    source_snapshot = _write_source_snapshot(writer)
    execution = _execute_attempt(spec, planned, cadence)
    trial = execution.trial
    metadata = _planned_metadata(
        planned,
        tiramisu_candidate=trial.tiramisu_candidate,
        knob_endpoints=trial.knob_endpoints,
    )
    records: list[StepRecord] = []
    success = execution.accepted
    hard_failure = execution.hard_failure
    reject_reason = execution.reject_reason

    if success:
        try:
            records = _materialize(planned, execution.snapshots)
        except Exception as error:
            success = False
            hard_failure = True
            reject_reason = f"data_integrity:offline_render:{type(error).__name__}"
            trial.error = repr(error)
    if success:
        try:
            writer.write_episode(
                episode_index=0,
                records=records,
                save_preview=request.save_preview,
                task=task_plan.instruction,
                trace_metadata=metadata,
            )
        except Exception as error:
            success = False
            hard_failure = True
            reject_reason = f"data_integrity:episode_write:{type(error).__name__}"
            trial.error = repr(error)
    try:
        writer.write_trial_result(
            attempt_index=1,
            episode_index=0 if success else None,
            trial=trial,
            success=success,
            frame_count=len(execution.snapshots),
            reject_reason=reject_reason,
            records=records if success else None,
            trial_metadata=metadata,
        )
    except Exception as error:
        success = False
        hard_failure = True
        reject_reason = f"data_integrity:trial_write:{type(error).__name__}"
    if success:
        try:
            writer.write_metadata(total_episodes=1)
        except Exception as error:
            success = False
            hard_failure = True
            reject_reason = f"data_integrity:metadata_write:{type(error).__name__}"

    report = {
        "schema": "microwave_s3_collection_preflight_v2",
        "task": "microwave",
        "task_index": spec.task_index,
        "task_id": spec.task_id,
        "plan_slot": planned.plan_slot,
        "seed": planned.seed,
        "success": success,
        "hard_failure": hard_failure,
        "reject_reason": reject_reason,
        "frame_count": len(records),
        "plan_sha256": _canonical_sha256(plan_payload),
        "source_snapshot_sha256": source_snapshot["snapshot_sha256"],
        **cadence.to_dict(),
        "automatic_checks_passed": success,
    }
    _write_json(writer.meta_dir / "preflight_report.json", report)
    if not success:
        raise RuntimeError(
            f"Microwave preflight failed; evidence retained at {request.output_dir}"
        )
    return report


def _read_worker_failure(output_dir: Path) -> dict[str, Any]:
    candidates = (
        output_dir / "meta" / "collection_manifest.json",
        output_dir / "meta" / "preflight_report.json",
    )
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _is_hard_worker_failure(report: dict[str, Any]) -> bool:
    reasons = [
        str(report.get("stop_reason") or report.get("reject_reason") or ""),
        *[
            str(row.get("reject_reason") or "")
            for row in report.get("hard_failures", ())
            if isinstance(row, dict)
        ],
    ]
    if any(reason.startswith("data_integrity:") for reason in reasons):
        return True
    if any(reason == "safety_gate" for reason in reasons):
        return False
    return bool(report.get("hard_failure") is True or report.get("hard_failures"))


def _run_bounded_tasks(
    requests: list[TaskShardRequest] | list[PreflightTaskRequest],
    worker: Any,
    *,
    max_workers: int,
) -> dict[str, Any]:
    """Submit at most seven tasks and stop new submissions after a hard failure."""
    if not 1 <= max_workers <= MAX_PARALLEL_TASKS:
        raise ValueError(
            f"max_workers must be in [1, {MAX_PARALLEL_TASKS}]"
        )
    pending_requests = iter(requests)
    results: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, Any]] = {}
    submitted: list[str] = []
    hard_stop = False
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures: dict[Any, TaskShardRequest | PreflightTaskRequest] = {}

        def submit_next() -> bool:
            try:
                request = next(pending_requests)
            except StopIteration:
                return False
            futures[executor.submit(worker, request)] = request
            submitted.append(request.task_id)
            return True

        for _ in range(min(max_workers, len(requests))):
            submit_next()
        while futures:
            completed, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            for future in completed:
                request = futures.pop(future)
                try:
                    results[request.task_id] = future.result()
                except Exception as error:
                    evidence = _read_worker_failure(request.output_dir)
                    failures[request.task_id] = {
                        "error": f"{type(error).__name__}: {error}",
                        "hard_failure": (
                            _is_hard_worker_failure(evidence) if evidence else True
                        ),
                        "evidence": evidence,
                    }
                    hard_stop |= failures[request.task_id]["hard_failure"]
            while not hard_stop and len(futures) < max_workers and submit_next():
                pass

    skipped = [
        request.task_id for request in requests if request.task_id not in submitted
    ]
    return {
        "results": results,
        "failures": failures,
        "submitted_task_ids": submitted,
        "skipped_task_ids": skipped,
        "hard_stop": hard_stop,
        "parallelism": {
            "requested_max_workers": max_workers,
            "actual_workers": min(max_workers, len(requests)),
            "hard_limit": MAX_PARALLEL_TASKS,
        },
    }


def _prepare_parallel_root(root: Path) -> None:
    if root.exists():
        raise FileExistsError(f"{root} already exists")
    root.mkdir(parents=True)


def _collection_evidence_root(dataset_root: Path) -> Path:
    dataset_root = Path(dataset_root)
    match = FORMAL_DATASET_NAME_PATTERN.fullmatch(dataset_root.name)
    if match is None:
        raise ValueError(
            "Microwave S3 v2 dataset must be named <timestamp>_real_quota_v2"
        )
    artifacts_root = next(
        (
            parent
            for parent in (dataset_root.parent, *dataset_root.parents)
            if parent.name == "artifacts"
        ),
        None,
    )
    if artifacts_root is None:
        raise ValueError("Microwave S3 v2 dataset must be under artifacts/")
    expected_parent = artifacts_root / "datasets" / "sim" / "microwave"
    if dataset_root.parent != expected_parent:
        raise ValueError(f"Microwave S3 v2 dataset must be under {expected_parent}")
    timestamp = match.group("timestamp")
    return artifacts_root / "tasks" / "microwave" / f"{timestamp}_diversity_s3_v2"


def _validated_evidence_root(
    dataset_root: Path,
    *,
    evidence_root: Path | None = None,
    allow_failed_checks: bool = False,
) -> tuple[Path, dict[str, Any]]:
    evidence_root = (
        _collection_evidence_root(dataset_root)
        if evidence_root is None
        else Path(evidence_root).resolve()
    )
    if not evidence_root.is_dir():
        raise FileNotFoundError(
            "Microwave collection requires same-timestamp validate-v2 evidence at "
            f"{evidence_root}"
        )
    report_path = evidence_root / "validation_report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"invalid or missing validate-v2 report: {report_path}"
        ) from error
    if not isinstance(report, dict):
        raise ValueError(f"validate-v2 report must be an object: {report_path}")
    if report.get("plan_schema") != PLAN_SCHEMA:
        raise ValueError(f"validate-v2 report plan_schema must be {PLAN_SCHEMA}")
    automatic_checks_passed = report.get("automatic_checks_passed")
    if not isinstance(automatic_checks_passed, bool):
        raise ValueError("validate-v2 automatic_checks_passed must be boolean")
    if automatic_checks_passed is not True and not allow_failed_checks:
        raise RuntimeError("validate-v2 automatic checks have not passed")
    if report.get("stage") != "diversity_s3_v2":
        raise ValueError("validate-v2 report stage must be diversity_s3_v2")
    if report.get("suite_case_count") != S3_V2_SUITE_CASE_COUNT:
        raise ValueError(
            f"validate-v2 suite_case_count must be {S3_V2_SUITE_CASE_COUNT}"
        )
    for check_name in (
        "label_checks_passed",
        "safety_checks_passed",
        "execution_checks_passed",
    ):
        check_passed = report.get(check_name)
        if not isinstance(check_passed, bool):
            raise ValueError(f"validate-v2 {check_name} must be boolean")
        if check_passed is not True and not allow_failed_checks:
            raise RuntimeError(f"validate-v2 {check_name} is not true")
    parallelism = report.get("parallelism")
    if not isinstance(parallelism, dict):
        raise ValueError("validate-v2 parallelism must be an object")
    requested_workers = parallelism.get("requested_max_workers")
    actual_workers = parallelism.get("actual_workers")
    if (
        type(requested_workers) is not int
        or not 1 <= requested_workers <= MAX_PARALLEL_TASKS
        or type(actual_workers) is not int
        or actual_workers != requested_workers
    ):
        raise ValueError("validate-v2 requested/actual workers must match and be in [1, 7]")

    manifest_path = evidence_root / "suite_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"invalid or missing validate-v2 suite manifest: {manifest_path}"
        ) from error
    if not isinstance(manifest, dict):
        raise ValueError(
            f"validate-v2 suite manifest must be an object: {manifest_path}"
        )
    expected_manifest = {
        "plan_schema": PLAN_SCHEMA,
        "case_count": S3_V2_SUITE_CASE_COUNT,
        "parallel_workers": requested_workers,
    }
    for check_name, expected in expected_manifest.items():
        if manifest.get(check_name) != expected:
            raise ValueError(
                f"validate-v2 suite manifest {check_name} must be {expected!r}"
            )

    results_path = evidence_root / "results.jsonl"
    try:
        result_lines = [
            line
            for line in results_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except OSError as error:
        raise ValueError(f"missing validate-v2 results: {results_path}") from error
    if len(result_lines) != S3_V2_SUITE_CASE_COUNT:
        raise ValueError(
            "validate-v2 results must contain exactly "
            f"{S3_V2_SUITE_CASE_COUNT} non-empty rows"
        )
    for index, line in enumerate(result_lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"validate-v2 result row {index} is invalid JSON"
            ) from error
        if not isinstance(row, dict):
            raise ValueError(f"validate-v2 result row {index} must be an object")
    return evidence_root, report


def run_collection_preflight(
    output_dir: Path,
    *,
    max_workers: int = MAX_PARALLEL_TASKS,
    save_preview: bool = True,
    expert_hz: int = 50,
    dataset_fps: int = DATASET_FPS,
) -> dict[str, Any]:
    """Run eleven fully written one-episode preflights with bounded parallelism."""
    if not 1 <= max_workers <= MAX_PARALLEL_TASKS:
        raise ValueError(
            f"max_workers must be in [1, {MAX_PARALLEL_TASKS}]"
        )
    destination = Path(output_dir)
    _prepare_parallel_root(destination)
    requests = [
        PreflightTaskRequest(
            destination / f"task_{spec.task_index:02d}_{spec.task_id}",
            spec.task_id,
            save_preview=save_preview,
            expert_hz=expert_hz,
            dataset_fps=dataset_fps,
        )
        for spec in TASKS
    ]
    report = _run_bounded_tasks(
        requests,
        run_preflight_task,
        max_workers=max_workers,
    )
    report.update(
        gate="microwave_s3_v2_collection_preflight",
        expert_hz=expert_hz,
        dataset_fps=dataset_fps,
        automatic_checks_passed=bool(
            not report["failures"]
            and not report["skipped_task_ids"]
            and len(report["results"]) == len(TASKS)
        ),
    )
    _write_json(destination / "preflight_report.json", report)
    if not report["automatic_checks_passed"]:
        raise RuntimeError(
            f"Microwave collection preflight failed; evidence retained at {destination}"
        )
    return report


def collect_all_tasks(
    dataset_root: Path,
    *,
    evidence_root: Path | None = None,
    work_root: Path | None = None,
    max_workers: int = MAX_PARALLEL_TASKS,
    save_preview: bool = True,
    allow_failed_strategy_validation: bool = False,
    expert_hz: int = 50,
    dataset_fps: int = DATASET_FPS,
) -> dict[str, Any]:
    """Collect eleven isolated shards in parallel, then deterministically merge."""
    if not 1 <= max_workers <= MAX_PARALLEL_TASKS:
        raise ValueError(
            f"max_workers must be in [1, {MAX_PARALLEL_TASKS}]"
        )
    destination = Path(dataset_root)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    validation_report = None
    if evidence_root is not None or work_root is None:
        evidence_root, validation_report = _validated_evidence_root(
            destination,
            evidence_root=evidence_root,
            allow_failed_checks=allow_failed_strategy_validation,
        )
    validated_source = evidence_root
    if work_root is not None:
        evidence_root = Path(work_root).resolve()
    assert evidence_root is not None
    preflight_root = evidence_root / "preflight"
    shard_root = evidence_root / "shards"
    collection_report_path = evidence_root / "parallel_collection_report.json"
    for path in (preflight_root, shard_root, collection_report_path):
        if path.exists():
            raise FileExistsError(f"collection evidence already exists: {path}")
    preflight = run_collection_preflight(
        preflight_root,
        max_workers=max_workers,
        save_preview=save_preview,
        expert_hz=expert_hz,
        dataset_fps=dataset_fps,
    )
    shard_root.mkdir()
    requests = [
        TaskShardRequest(
            shard_root / f"task_{spec.task_index:02d}_{spec.task_id}",
            spec.task_id,
            save_preview=save_preview,
            expert_hz=expert_hz,
            dataset_fps=dataset_fps,
        )
        for spec in TASKS
    ]
    report = _run_bounded_tasks(
        requests,
        run_task_shard,
        max_workers=max_workers,
    )
    if validation_report is not None:
        strategy_validation = {
            "path": str(validated_source / "validation_report.json"),
            "plan_schema": validation_report["plan_schema"],
            "automatic_checks_passed": validation_report["automatic_checks_passed"],
        }
        if allow_failed_strategy_validation:
            strategy_validation.update(
                failed_checks_override=True,
                label_checks_passed=validation_report["label_checks_passed"],
                safety_checks_passed=validation_report["safety_checks_passed"],
                execution_checks_passed=validation_report["execution_checks_passed"],
            )
        report["strategy_validation"] = strategy_validation
    report.update(
        gate="microwave_s3_v2_parallel_collection",
        preflight=preflight,
        evidence_root=str(evidence_root),
        shard_root=str(shard_root),
        dataset_root=str(destination),
        expert_hz=expert_hz,
        dataset_fps=dataset_fps,
    )
    all_shards_passed = bool(
        not report["failures"]
        and not report["skipped_task_ids"]
        and len(report["results"]) == len(TASKS)
    )
    if all_shards_passed:
        from tasks.microwave.collection.merge import merge_shards

        try:
            report["merge"] = merge_shards(
                [request.output_dir for request in requests],
                destination,
                max_workers=max_workers,
            )
        except Exception as error:
            report["merge_error"] = f"{type(error).__name__}: {error}"
            all_shards_passed = False
    report["automatic_checks_passed"] = bool(
        all_shards_passed
        and report.get("merge", {}).get("automatic_checks_passed") is True
    )
    _write_json(collection_report_path, report)
    if not report["automatic_checks_passed"]:
        raise RuntimeError(
            f"Microwave parallel collection failed; evidence retained at {shard_root}"
        )
    return report


__all__ = [
    "COLLECTION_SCHEMA",
    "MAX_PARALLEL_TASKS",
    "MINIMUM_SUCCESS_RATE",
    "MicrowaveCollectionTrial",
    "PreflightTaskRequest",
    "TaskShardRequest",
    "collect_all_tasks",
    "collect_task_shard",
    "run_collection_preflight",
    "run_preflight_task",
    "run_task_shard",
]
