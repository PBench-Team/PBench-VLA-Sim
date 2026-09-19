"""Replay planned toaster_v2 clips and write one LeRobot v2.1 dataset."""

from __future__ import annotations

import fcntl
import json
import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tasks.common.arm import Arm
from tasks.common.cadence import (
    BASE_CONTROL_HZ,
    SUBSTEPS,
    CadenceConfig,
    cadence_from_metadata,
)
from tasks.common.recorder import (
    VIDEO_KEYS,
    LeRobotV21Writer,
    validate_episode_files,
)
from tasks.common.scene_base import CAMERA_HEIGHT, CAMERA_WIDTH
from tasks.toaster_v2.alignment.run import DEFAULT_MAX_WORKERS, MAX_PARALLEL_CASES
from tasks.toaster_v2.alignment.screen import clip_metrics, reject_reasons
from tasks.toaster_v2.catalog import TaskSpec, get_task
from tasks.toaster_v2.collection.plan import (
    SOURCE_PERTURBED,
    SOURCE_STITCHED,
    Candidate,
    CellPlan,
    CollectionPlan,
    load_plan,
)
from tasks.toaster_v2.collection.recording import (
    DATASET_FPS,
    EEF_ROTATION_CONTINUITY,
    OBSERVATION_ACTION_ALIGNMENT,
    RECORDING_MODE,
    DatasetSnapshotRecorder,
    materialize_step_records,
)
from tasks.toaster_v2.environment import make_env
from tasks.toaster_v2.instance import instance_for_task
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v2.replay.clips import clip_for_episode
from tasks.toaster_v2.replay.compose import BRIDGE_DIRECT, stitch_clip
from tasks.toaster_v2.replay.perturb import PERTURB_METHOD, perturb_clip
from tasks.toaster_v2.replay.runner import replay_task
from tasks.toaster_v2.replay.segments import segments_from_clip
from tasks.toaster_v2.success import capture_task_state, evaluate_task

COLLECTION_SCHEMA = "toaster_v2_inventory_v1"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# Quality tiers, best first.  A demonstration that completes the task is worth
# keeping even when it is not clean and cannot be re-executed from its own
# ``pos_action``; the two properties are independent, so rank instead of drop.
TIER_CLEAN_REPLAYABLE = 1
TIER_REPLAYABLE = 2
TIER_CLEAN = 3
TIER_COMPLETE = 4
TIER_LABELS = {
    TIER_CLEAN_REPLAYABLE: "clean_replayable",
    TIER_REPLAYABLE: "replayable",
    TIER_CLEAN: "clean",
    TIER_COMPLETE: "complete",
}
# How many attempts a cell may spend hunting for tier-1 episodes, as a multiple
# of its quota.  Without a cap a cell with no tier-1 candidate would burn its
# whole backup list.  L3 task4 needs 3.65x, the worst measured cell.
TIER_ATTEMPT_BUDGET = 4.0


def episode_tier(success: bool, clean: bool, actions_ok: bool) -> int | None:
    """Rank one finished attempt.  ``None`` means it did not complete the task."""

    if not success:
        return None
    if clean and actions_ok:
        return TIER_CLEAN_REPLAYABLE
    if actions_ok:
        return TIER_REPLAYABLE
    if clean:
        return TIER_CLEAN
    return TIER_COMPLETE


def _mother_key(result: Mapping[str, Any]) -> tuple[Any, ...]:
    """What makes two episodes the same demonstration, for diversity."""

    sources = result.get("sources") or []
    if sources:
        return tuple(
            (str(row.get("source_task")), int(row["episode"]))
            for row in sources
        )
    return ((str(result.get("task_id")), int(result["episode"])),)


def tiered_selection(
    results: Sequence[Mapping[str, Any]], quota: int
) -> list[dict[str, Any]]:
    """Fill a cell best-tier-first, spreading mother trajectories inside a tier."""

    chosen: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for tier in sorted(TIER_LABELS):
        if len(chosen) >= quota:
            break
        pool = [row for row in results if row.get("tier") == tier]
        deferred: list[Mapping[str, Any]] = []
        for row in pool:
            if len(chosen) >= quota:
                break
            key = _mother_key(row)
            if key in seen:
                deferred.append(row)
                continue
            chosen.append(dict(row))
            seen.add(key)
        for row in deferred:
            if len(chosen) >= quota:
                break
            chosen.append(dict(row))
    return chosen


def source_episode(candidate: Candidate | Mapping[str, Any]) -> int | None:
    """The real toaster_v21 episode whose initial placement this candidate uses.

    Whole and perturbed candidates are one mother clip, so they start in that
    episode's own scene.  A stitched candidate was planned against the cell's
    pre-states, and its donors were matched to them, so it starts there.
    """

    payload = candidate.to_dict() if isinstance(candidate, Candidate) else dict(candidate)
    if payload["source"] == SOURCE_STITCHED:
        return None
    if payload["source"] == SOURCE_PERTURBED:
        sources = list(payload.get("sources") or [])
        return int(sources[0]["episode"]) if sources else None
    return int(payload["episode"])


def reconstruct_clip(candidate: Candidate | Mapping[str, Any]):
    payload = candidate.to_dict() if isinstance(candidate, Candidate) else dict(candidate)
    layout_id = int(payload["layout_id"])
    task_id = str(payload["task_id"])
    if payload["source"] == SOURCE_STITCHED:
        segments = []
        clips = []
        bridges = set()
        for source in payload.get("sources") or []:
            bridges.add(str(source.get("bridge", BRIDGE_DIRECT)))
            source_task = str(source["source_task"])
            mother = clip_for_episode(
                layout_id, source_task, int(source["episode"])
            )
            mother_spec = get_task(source_task)
            segments.append(
                segments_from_clip(mother, mother_spec)[int(source["step_index"])]
            )
            clips.append(mother)
        if len(bridges) > 1:
            raise ValueError(f"stitched candidate mixes bridge modes: {sorted(bridges)}")
        bridge = next(iter(bridges), BRIDGE_DIRECT)
        return stitch_clip(segments, clips, task_id=task_id, bridge=bridge)
    if payload["source"] == SOURCE_PERTURBED:
        sources = list(payload.get("sources") or [])
        if len(sources) != 1:
            raise ValueError("perturbed candidate needs exactly one source clip")
        source = sources[0]
        if source.get("method") != PERTURB_METHOD:
            raise ValueError(f"unknown perturbation method {source.get('method')!r}")
        mother = clip_for_episode(
            layout_id, str(source["source_task"]), int(source["episode"])
        )
        shift = tuple(float(value) for value in source["tool_shift_mm"])
        return perturb_clip(mother, tool_shift_mm=shift)
    return clip_for_episode(layout_id, task_id, int(payload["episode"]))


def _replace_integer_column(table: pa.Table, name: str, values: Sequence[int]) -> pa.Table:
    column_index = table.schema.get_field_index(name)
    field = table.schema.field(column_index)
    return table.set_column(column_index, field, pa.array(values, type=field.type))


def _set_constant_stats(stats: dict[str, Any], name: str, value: int) -> None:
    entry = stats[name]
    entry["mean"] = [float(value)]
    entry["std"] = [0.0]
    entry["min"] = [float(value)]
    entry["max"] = [float(value)]


def _update_stats(
    source: Mapping[str, Any],
    *,
    episode_index: int,
    task_index: int,
    global_frame_start: int,
) -> dict[str, Any]:
    row = json.loads(json.dumps(source))
    row["episode_index"] = episode_index
    _set_constant_stats(row["stats"], "episode_index", episode_index)
    _set_constant_stats(row["stats"], "task_index", task_index)
    index_stats = row["stats"]["index"]
    delta = float(global_frame_start) - float(index_stats["min"][0])
    for key in ("mean", "min", "max"):
        index_stats[key] = [float(index_stats[key][0]) + delta]
    return row


def _validate_pos_action_replay(
    spec: TaskSpec,
    *,
    layout_id: int,
    episode: int | None,
    actions: Sequence[np.ndarray],
    dataset_fps: int,
) -> dict[str, Any]:
    """Replay the exact float32 labels under the deployment control contract."""

    scene = scene_for_layout(layout_id)
    env = make_env(
        scene=scene,
        instance=instance_for_task(spec, scene=scene, episode=episode),
    )
    try:
        initial_state = capture_task_state(env)
        arm = Arm(env.model, env.data)
        maximum_clip = 0.0
        physics_steps = SUBSTEPS * (BASE_CONTROL_HZ // dataset_fps)
        for action in actions:
            target = np.asarray(action, dtype=np.float64)
            clipped = np.clip(target, arm.lo, arm.hi)
            maximum_clip = max(
                maximum_clip,
                float(np.max(np.abs(clipped - target), initial=0.0)),
            )
            env.data.ctrl[arm.aids] = clipped
            for _ in range(physics_steps):
                mujoco.mj_step(env.model, env.data)
        evaluation = evaluate_task(
            env,
            spec,
            initial_state=initial_state,
            completed_steps=spec.steps,
            robot_home_qpos_rad=env.initial_qpos(),
        )
        return {
            "success": bool(evaluation["success"]),
            "failure_reason": evaluation["failure_reason"],
            "maximum_action_clip_rad": maximum_clip,
            "frames": len(actions),
        }
    finally:
        env.close()


def _collect_one(payload: Mapping[str, Any]) -> dict[str, Any]:
    candidate_id = str(payload["candidate_id"])
    staging_root = Path(payload["staging_root"])
    save_preview = bool(payload["save_preview"])
    cadence = CadenceConfig(
        expert_hz=int(payload["expert_hz"]),
        dataset_fps=int(payload["dataset_fps"]),
    )
    variant_dir = payload.get("variant_dir")
    if variant_dir:
        from tasks.toaster_v2.alignment.run import _activate_variant_dir

        _activate_variant_dir(variant_dir)
    try:
        spec = get_task(str(payload["task_id"]))
        layout_id = int(payload["layout_id"])
        episode = source_episode(payload)
        clip = reconstruct_clip(payload)
        scene = scene_for_layout(layout_id)
        env = make_env(
            scene=scene,
            instance=instance_for_task(spec, scene=scene, episode=episode),
        )
        recorder = DatasetSnapshotRecorder(
            env,
            every=cadence.control_ticks_per_sample,
        )
        recorder.bind_arm(
            Arm(
                env.model,
                env.data,
                action_hold_frames=cadence.action_hold_control_ticks,
            )
        )
        try:
            replay = replay_task(
                env,
                spec,
                clip=clip,
                recorder=recorder,
                action_hold_control_ticks=cadence.action_hold_control_ticks,
            )
            diagnostics = replay.diagnostics
            reasons = (
                reject_reasons(clip_metrics(diagnostics))
                if replay.success
                else ()
            )
            tiered = bool(payload.get("tiered", False))
            require_clean = bool(payload.get("require_clean", False)) and not tiered
            verify_actions = bool(payload.get("verify_actions", False)) or tiered
            clean_passed = not require_clean or not reasons
            action_replay = None
            if replay.success and clean_passed and verify_actions:
                action_replay = _validate_pos_action_replay(
                    spec,
                    layout_id=layout_id,
                    episode=episode,
                    actions=[record.action for record in recorder.records],
                    dataset_fps=cadence.dataset_fps,
                )
            actions_passed = action_replay is None or bool(action_replay["success"])
            # Tiered mode keeps every demonstration that completes the task and
            # ranks it later; the two gates become labels instead of filters.
            accepted = bool(replay.success) and (
                tiered or (clean_passed and actions_passed)
            )
            clean = bool(replay.success) and not reasons
            tier = episode_tier(replay.success, clean, actions_passed)
            if action_replay is not None and not actions_passed:
                reasons = (*reasons, "pos_action_replay_failed")
            recorder.finalize(success=bool(replay.success))
            trial = {
                "candidate_id": candidate_id,
                "layout_id": layout_id,
                "task_id": spec.task_id,
                "source": payload["source"],
                "episode": int(payload["episode"]),
                "sources": list(payload.get("sources") or []),
                "success": bool(replay.success),
                "accepted": accepted,
                "clean": clean if tiered else (accepted and not reasons),
                "actions_ok": actions_passed if action_replay is not None else None,
                "tier": tier,
                "reasons": list(reasons),
                "failure_reason": replay.failure_reason,
                "action_replay": action_replay,
                "control_frames": replay.control_frames,
                "recording_mode": RECORDING_MODE,
                "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
                "eef_rotation_continuity": EEF_ROTATION_CONTINUITY,
                **cadence.to_dict(),
            }
            # A survey run wants the tier labels, not the data: judging an
            # episode never touches the cameras, so skip the render entirely.
            if not accepted or payload.get("survey"):
                return {
                    **trial,
                    "hard_failure": False,
                    "frame_count": 0,
                    "staging_dir": None,
                }
            # Eight EGL renderers on a busy GPU livelocked one worker for hours
            # (L2 task5 stitched 554703926).  Physics stays parallel; only the
            # offline camera pass is exclusive.
            lock_path = staging_root.parent / ".toaster_v2_render.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("a") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                records = materialize_step_records(env, recorder.records)
            if not records:
                raise RuntimeError(f"{candidate_id} produced no dataset frames")
            staging_dir = staging_root / candidate_id
            writer = LeRobotV21Writer(
                staging_dir,
                fps=cadence.dataset_fps,
                image_shape=(CAMERA_HEIGHT, CAMERA_WIDTH, 3),
                overwrite=True,
            )
            writer.write_episode(
                episode_index=0,
                records=records,
                save_preview=save_preview,
                task=spec.instruction,
                trace_metadata={
                    "layout_id": layout_id,
                    "task_id": spec.task_id,
                    "source": payload["source"],
                    "source_episode": int(payload["episode"]),
                    "candidate_id": candidate_id,
                },
            )
            writer.write_trial_result(
                attempt_index=1,
                trial=_Trial(trial),
                success=True,
                frame_count=len(records),
                episode_index=0,
            )
            writer.write_metadata(total_episodes=1)
            return {
                **trial,
                "hard_failure": False,
                "frame_count": len(records),
                "staging_dir": str(staging_dir),
                "instruction": spec.instruction,
            }
        finally:
            recorder.close()
            env.close()
    except Exception as error:  # noqa: BLE001 - preserve infrastructure failures in trials.
        return {
            "candidate_id": candidate_id,
            "layout_id": int(payload["layout_id"]),
            "task_id": str(payload["task_id"]),
            "source": payload["source"],
            "episode": int(payload["episode"]),
            "success": False,
            "accepted": False,
            "hard_failure": True,
            "error": f"{type(error).__name__}: {error}",
            "frame_count": 0,
            "staging_dir": None,
            "reasons": [],
        }


class _Trial:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = dict(payload)

    def to_dict(self) -> dict[str, Any]:
        return dict(self._payload)


def _run_jobs(
    payloads: Sequence[Mapping[str, Any]],
    *,
    max_workers: int,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    if not payloads:
        return results
    workers = max(1, min(int(max_workers), MAX_PARALLEL_CASES, len(payloads)))
    if workers == 1:
        for payload in payloads:
            results[str(payload["candidate_id"])] = _collect_one(payload)
        return results
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_collect_one, payload): payload
            for payload in payloads
        }
        for future in as_completed(futures):
            payload = futures[future]
            candidate_id = str(payload["candidate_id"])
            try:
                results[candidate_id] = future.result()
            except Exception as error:  # noqa: BLE001 - worker failures must stop collection.
                results[candidate_id] = {
                    "candidate_id": candidate_id,
                    "layout_id": int(payload["layout_id"]),
                    "task_id": str(payload["task_id"]),
                    "source": payload["source"],
                    "episode": int(payload["episode"]),
                    "success": False,
                    "accepted": False,
                    "hard_failure": True,
                    "error": f"{type(error).__name__}: {error}",
                    "frame_count": 0,
                    "staging_dir": None,
                    "reasons": [],
                }
    return results


def _pack_dataset(
    output_dir: Path,
    selected: Sequence[Mapping[str, Any]],
    trials: Sequence[Mapping[str, Any]],
    plan: CollectionPlan,
    *,
    save_preview: bool,
    dataset_fps: int,
) -> dict[str, Any]:
    data_dir = output_dir / "data" / "chunk-000"
    video_root = output_dir / "videos" / "chunk-000"
    meta_dir = output_dir / "meta"
    trace_dir = meta_dir / "expert_traces"
    data_dir.mkdir(parents=True)
    trace_dir.mkdir(parents=True)
    for key in (*VIDEO_KEYS, "preview"):
        (video_root / key).mkdir(parents=True, exist_ok=True)

    task_names: list[str] = []
    episode_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    checksum_rows: list[dict[str, Any]] = []
    global_frame = 0
    for episode_index, row in enumerate(selected):
        staging = Path(str(row["staging_dir"]))
        staging_info = json.loads((staging / "meta" / "info.json").read_text())
        if int(staging_info["fps"]) != dataset_fps:
            raise ValueError("staged episode fps does not match packed dataset fps")
        table = pq.read_table(staging / "data" / "chunk-000" / "episode_000000.parquet")
        frame_count = table.num_rows
        instruction = str(row["instruction"])
        if instruction not in task_names:
            task_names.append(instruction)
        task_index = task_names.index(instruction)
        table = _replace_integer_column(
            table, "episode_index", [episode_index] * frame_count
        )
        table = _replace_integer_column(
            table, "index", list(range(global_frame, global_frame + frame_count))
        )
        table = _replace_integer_column(
            table, "task_index", [task_index] * frame_count
        )
        name = f"episode_{episode_index:06d}"
        pq.write_table(table, data_dir / f"{name}.parquet")
        hashes: dict[str, str] = {}
        source_checksums = json.loads(
            (staging / "meta" / "video_checksums.jsonl").read_text(encoding="utf-8")
        )
        expected = source_checksums["sha256"]
        for key in VIDEO_KEYS:
            source = staging / "videos" / "chunk-000" / key / "episode_000000.mp4"
            target = video_root / key / f"{name}.mp4"
            shutil.copy2(source, target)
            hashes[key] = expected[key]
        if save_preview:
            preview_source = (
                staging / "videos" / "chunk-000" / "preview" / "episode_000000.mp4"
            )
            preview_target = video_root / "preview" / f"{name}.mp4"
            shutil.copy2(preview_source, preview_target)
            hashes["preview"] = expected["preview"]
        shutil.copy2(
            staging / "meta" / "expert_traces" / "episode_000000.json",
            trace_dir / f"{name}.json",
        )
        validate_episode_files(output_dir, episode_index, frame_count, hashes)
        stats = json.loads(
            (staging / "meta" / "episodes_stats.jsonl").read_text(encoding="utf-8")
        )
        stats_rows.append(
            _update_stats(
                stats,
                episode_index=episode_index,
                task_index=task_index,
                global_frame_start=global_frame,
            )
        )
        checksum_rows.append({"episode_index": episode_index, "sha256": hashes})
        episode_rows.append(
            {
                "episode_index": episode_index,
                "tasks": [instruction],
                "length": frame_count,
            }
        )
        global_frame += frame_count

    with tempfile.TemporaryDirectory() as tmp:
        dummy = LeRobotV21Writer(
            Path(tmp),
            fps=dataset_fps,
            image_shape=(CAMERA_HEIGHT, CAMERA_WIDTH, 3),
            overwrite=True,
        )
        dummy._task_list = list(task_names)
        dummy._total_frames = global_frame
        dummy._episodes_stats = stats_rows
        dummy.write_metadata(total_episodes=len(selected))
        for name in ("info.json", "tasks.jsonl", "episodes_stats.jsonl", "modality.json"):
            shutil.copy2(Path(tmp) / "meta" / name, meta_dir / name)
    _write_jsonl(meta_dir / "episodes.jsonl", episode_rows)
    _write_jsonl(meta_dir / "video_checksums.jsonl", checksum_rows)
    _write_json(meta_dir / "collection_plan.json", plan.to_dict())

    _write_trials(output_dir, trials, selected)
    return {
        "total_frames": global_frame,
        "task_count": len(task_names),
        "attempts": len(trials),
    }


def _write_trials(
    output_dir: Path,
    trials: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]] = (),
) -> None:
    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    trial_rows = []
    episode_of = {
        str(row["candidate_id"]): index for index, row in enumerate(selected)
    }
    for attempt_index, trial in enumerate(trials, start=1):
        accepted = bool(trial.get("accepted"))
        trial_rows.append(
            {
                "attempt_index": attempt_index,
                "episode_index": episode_of.get(str(trial["candidate_id"])),
                "success": accepted,
                "frame_count": int(trial.get("frame_count") or 0),
                "reject_reason": None
                if accepted
                else (
                    str(trial.get("error") or "")
                    or ",".join(trial.get("reasons") or [])
                    or trial.get("failure_reason")
                    or "expert_failed"
                ),
                "trial": {
                    key: trial.get(key)
                    for key in (
                        "candidate_id",
                        "layout_id",
                        "task_id",
                        "source",
                        "episode",
                        "sources",
                        "reasons",
                        "failure_reason",
                        "action_replay",
                    )
                },
                "hard_failure": bool(trial.get("hard_failure")),
            }
        )
    _write_jsonl(meta_dir / "trials.jsonl", trial_rows)


def run_collect(
    screen_path: Path,
    *,
    output_dir: Path | None = None,
    stitch_path: Path | Sequence[Path] | None = None,
    layout_ids: Sequence[int] | None = None,
    task_ids: Sequence[str] | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    limit: int | None = None,
    dry_run: bool = False,
    save_preview: bool = True,
    variant_dir: Path | str | None = None,
    expert_hz: int = 50,
    dataset_fps: int = DATASET_FPS,
    clean_only: bool = False,
    verify_actions: bool = False,
    tiered: bool = False,
    survey: bool = False,
) -> dict[str, Any]:
    from tasks.toaster_v2.alignment.run import _activate_variant_dir

    if tiered and clean_only:
        raise ValueError("tiered ranks the gates instead of filtering on them")

    cadence = CadenceConfig(expert_hz=expert_hz, dataset_fps=dataset_fps)
    if variant_dir is not None:
        _activate_variant_dir(variant_dir)
    plan = load_plan(
        screen_path,
        stitch_path,
        layout_ids=layout_ids,
        task_ids=task_ids,
        limit=limit,
        clean_only=clean_only,
    )
    if output_dir is None:
        stamp = datetime.now().astimezone().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/datasets/sim/toaster_v2") / f"{stamp}_inventory"
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} is not empty; choose another dir"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "collection_plan.json", plan.to_dict())
    report: dict[str, Any] = {
        "task_name": "toaster_v2",
        "phase": "collect",
        "schema": COLLECTION_SCHEMA,
        "output_dir": str(output_dir.resolve()),
        "screen_path": str(Path(screen_path).resolve()),
        "stitch_path": plan.stitch_path,
        "planned": plan.planned,
        "dry_run": dry_run,
        "clean_only": clean_only,
        "verify_actions": verify_actions or tiered,
        "tiered": tiered,
        "survey": survey,
        "recording_mode": RECORDING_MODE,
        **cadence.to_dict(),
    }
    if dry_run or plan.planned == 0:
        report.update(
            {
                "successful_episodes": 0,
                "attempts": 0,
                "hard_failures": [],
                "automatic_checks_passed": plan.planned == 0 and not dry_run,
                "cells": [cell.to_dict() for cell in plan.cells],
            }
        )
        _write_json(output_dir / "collection_manifest.json", report)
        return report

    staging_root = output_dir.parent / f".{output_dir.name}.staging"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True)

    def payload_for(candidate: Candidate) -> dict[str, Any]:
        body = candidate.to_dict()
        body["staging_root"] = str(staging_root)
        body["save_preview"] = save_preview
        body["variant_dir"] = None if variant_dir is None else str(Path(variant_dir).resolve())
        body["expert_hz"] = cadence.expert_hz
        body["dataset_fps"] = cadence.dataset_fps
        body["require_clean"] = clean_only
        body["verify_actions"] = verify_actions
        body["tiered"] = tiered
        body["survey"] = survey
        return body

    filled: dict[tuple[int, str], list[dict[str, Any]]] = {
        (cell.layout_id, cell.task_id): [] for cell in plan.cells
    }
    trials: list[dict[str, Any]] = []
    hard_failures: list[dict[str, Any]] = []

    first = _run_jobs(
        [payload_for(candidate) for candidate in plan.primaries],
        max_workers=max_workers,
    )
    for cell in plan.cells:
        key = (cell.layout_id, cell.task_id)
        for candidate in cell.primaries:
            result = first[candidate.candidate_id]
            trials.append(result)
            if result.get("hard_failure"):
                hard_failures.append(result)
            elif result.get("accepted"):
                filled[key].append(result)
    _write_trials(output_dir, trials)
    used_backups = {key: 0 for key in filled}
    attempts_per_cell = {
        (cell.layout_id, cell.task_id): len(cell.primaries) for cell in plan.cells
    }

    def still_needed(cell: CellPlan) -> int:
        """How many more attempts this cell should spend."""

        key = (cell.layout_id, cell.task_id)
        target = len(cell.primaries)
        if not tiered:
            return max(target - len(filled[key]), 0)
        # Keep hunting for tier-1 episodes, but do not let one cell spend its
        # whole backup list: the lower tiers already collected are usable.
        budget = math.ceil(TIER_ATTEMPT_BUDGET * target)
        room = max(budget - attempts_per_cell[key], 0)
        have = sum(
            1 for row in filled[key] if row.get("tier") == TIER_CLEAN_REPLAYABLE
        )
        return min(max(target - have, 0), room)

    while not hard_failures:
        backup_jobs = []
        for cell in plan.cells:
            key = (cell.layout_id, cell.task_id)
            need = still_needed(cell)
            start = used_backups[key]
            candidates = cell.backups[start:start + need]
            backup_jobs.extend(payload_for(candidate) for candidate in candidates)
            used_backups[key] += len(candidates)
            attempts_per_cell[key] += len(candidates)
        if not backup_jobs:
            break
        results = _run_jobs(backup_jobs, max_workers=max_workers)
        for payload in backup_jobs:
            result = results[payload["candidate_id"]]
            trials.append(result)
            key = (int(payload["layout_id"]), str(payload["task_id"]))
            if result.get("hard_failure"):
                hard_failures.append(result)
            elif result.get("accepted"):
                filled[key].append(result)
        _write_trials(output_dir, trials)

    selected: list[dict[str, Any]] = []
    per_cell_selected: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for cell in plan.cells:
        key = (cell.layout_id, cell.task_id)
        rows = filled[key]
        if tiered:
            rows = tiered_selection(rows, len(cell.primaries))
        per_cell_selected[key] = list(rows)
        selected.extend(rows)

    packed = {"total_frames": 0, "task_count": 0, "attempts": len(trials)}
    if selected and not hard_failures and not survey:
        packed = _pack_dataset(
            output_dir,
            selected,
            trials,
            plan,
            save_preview=save_preview,
            dataset_fps=cadence.dataset_fps,
        )
    shutil.rmtree(staging_root, ignore_errors=True)

    cell_rows = []
    for cell in plan.cells:
        key = (cell.layout_id, cell.task_id)
        rows = per_cell_selected[key]
        saved = len(rows)
        row: dict[str, Any] = {
            **cell.to_dict(),
            "saved": saved,
            "reproduced": saved == len(cell.primaries),
        }
        if tiered:
            row["tiers"] = {
                label: sum(1 for item in rows if item.get("tier") == tier)
                for tier, label in sorted(TIER_LABELS.items())
            }
            row["mother_trajectories"] = len({_mother_key(item) for item in rows})
        cell_rows.append(row)
    reproduced = all(row["reproduced"] for row in cell_rows)
    report.update(
        {
            "successful_episodes": len(selected),
            "attempts": len(trials),
            "hard_failures": [
                {
                    "candidate_id": row.get("candidate_id"),
                    "error": row.get("error"),
                }
                for row in hard_failures
            ],
            "automatic_checks_passed": not hard_failures and reproduced and bool(selected),
            "total_frames": packed["total_frames"],
            "cells": cell_rows,
        }
    )
    if tiered:
        report["tiers"] = {
            label: sum(1 for row in selected if row.get("tier") == tier)
            for tier, label in sorted(TIER_LABELS.items())
        }
    _write_json(output_dir / "collection_manifest.json", report)
    if "meta" in {path.name for path in output_dir.iterdir()}:
        _write_json(output_dir / "meta" / "collection_manifest.json", report)
    return report


def selected_from_staging(
    plan: CollectionPlan,
    staging_roots: Sequence[Path | str],
) -> list[dict[str, Any]]:
    """Pick staged episodes in plan order, filling each cell up to its quota."""

    roots = [Path(root) for root in staging_roots]
    selected: list[dict[str, Any]] = []
    for cell in plan.cells:
        taken = 0
        for candidate in (*cell.primaries, *cell.backups):
            if taken >= cell.quota:
                break
            staging = None
            for root in roots:
                path = root / candidate.candidate_id
                parquet = path / "data" / "chunk-000" / "episode_000000.parquet"
                if parquet.exists():
                    staging = path
                    break
            if staging is None:
                continue
            selected.append(
                {
                    **candidate.to_dict(),
                    "staging_dir": str(staging.resolve()),
                    "instruction": get_task(candidate.task_id).instruction,
                    "accepted": True,
                }
            )
            taken += 1
    return selected


def pack_from_staging(
    plan: CollectionPlan,
    *,
    output_dir: Path,
    staging_roots: Sequence[Path | str],
    save_preview: bool = True,
) -> dict[str, Any]:
    """Merge already-written staging episodes into one LeRobot v2.1 dataset."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = selected_from_staging(plan, staging_roots)
    if not selected:
        raise RuntimeError("no staged episodes to pack")
    cadences = []
    for row in selected:
        staging = Path(str(row["staging_dir"]))
        info = json.loads((staging / "meta" / "info.json").read_text())
        trial_row = json.loads(
            (staging / "meta" / "trials.jsonl").read_text().splitlines()[0]
        )
        cadences.append(
            cadence_from_metadata(
                trial_row.get("trial", {}),
                fallback_dataset_fps=int(info["fps"]),
            )
        )
    cadence = cadences[0]
    if any(item != cadence for item in cadences[1:]):
        raise ValueError("staged episodes use different collection cadences")
    packed = _pack_dataset(
        output_dir,
        selected,
        selected,
        plan,
        save_preview=save_preview,
        dataset_fps=cadence.dataset_fps,
    )
    cell_rows = []
    saved_of: dict[tuple[int, str], int] = {}
    for row in selected:
        key = (int(row["layout_id"]), str(row["task_id"]))
        saved_of[key] = saved_of.get(key, 0) + 1
    for cell in plan.cells:
        key = (cell.layout_id, cell.task_id)
        saved = saved_of.get(key, 0)
        cell_rows.append(
            {
                **cell.to_dict(),
                "saved": saved,
                "reproduced": saved == len(cell.primaries),
            }
        )
    reproduced = all(row["reproduced"] for row in cell_rows)
    report = {
        "task_name": "toaster_v2",
        "phase": "collect",
        "schema": COLLECTION_SCHEMA,
        "output_dir": str(output_dir.resolve()),
        "screen_path": plan.screen_path,
        "stitch_path": plan.stitch_path,
        "planned": plan.planned,
        "dry_run": False,
        "recording_mode": RECORDING_MODE,
        **cadence.to_dict(),
        "successful_episodes": len(selected),
        "attempts": len(selected),
        "hard_failures": [],
        "automatic_checks_passed": reproduced and bool(selected),
        "total_frames": packed["total_frames"],
        "cells": cell_rows,
        "packed_from_staging": [str(Path(root).resolve()) for root in staging_roots],
    }
    _write_json(output_dir / "collection_manifest.json", report)
    if (output_dir / "meta").exists():
        _write_json(output_dir / "meta" / "collection_manifest.json", report)
    return report


__all__ = [
    "COLLECTION_SCHEMA",
    "pack_from_staging",
    "reconstruct_clip",
    "run_collect",
    "selected_from_staging",
]
