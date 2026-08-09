"""Closed-loop planning and execution for the fixed v1 tic-tac-toe task."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from so101_sim_robot.auto_plan import AUTO_PLAN_SCHEMA
from so101_sim_robot.benchmark import TIC_TAC_TOE_CONTROL_DEFAULTS, canonical_sha256
from so101_sim_robot.contracts import validate_actions
from so101_sim_robot.results import timing_summary, utc_now
from so101_sim_robot.tasks.desk01 import (
    INITIAL_SETTLE_PHYSICS_STEPS,
    PHYSICS_STEPS_PER_ACTION,
    apply_action_ema,
    build_observation,
    derive_inference_seed,
)

FPS = 25
VIDEO_ROLES = ("wrist", "left_rear", "right_rear")
TERMINAL_FAILURES = {
    "wrong_empty_cell",
    "occupied_cell",
    "cell_boundary_or_off_board",
    "not_supported_by_board",
    "board_state_changed",
}
TERMINAL_STABLE_FRAMES = 3
MAX_POLICY_STEPS = int(TIC_TAC_TOE_CONTROL_DEFAULTS["max_policy_steps"])
MAX_FINAL_SETTLE_STEPS = int(TIC_TAC_TOE_CONTROL_DEFAULTS["final_settle_steps"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_key(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-") or "dataset"
    return f"{slug}_{hashlib.sha256(name.encode()).hexdigest()[:8]}"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON metadata: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"metadata must be an object: {path}")
    return value


def _resolve_dataset(dataset_root: Path, name: str) -> Path:
    root = dataset_root.expanduser().resolve()
    direct = root / "meta" / "collection_manifest.json"
    nested = root / name / "meta" / "collection_manifest.json"
    if root.name == name and direct.is_file():
        return root
    if nested.is_file():
        return root / name
    raise FileNotFoundError(
        f"tic-tac-toe dataset {name!r} was not found at {root} or {root / name}"
    )


def _split_manifest_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "tasks"
        / "tic_tac_toe"
        / "data"
        / "v1_split_seed42.json"
    )


def build_episode_plan(
    dataset_root: Path,
    training_data: dict[str, Any],
    *,
    episodes_per_dataset: int,
    splits: Sequence[str],
    **_: Any,
) -> dict[str, Any]:
    """Build the frozen train-seen/orbit-heldout v1 plan."""
    if training_data.get("task") != "tic_tac_toe":
        raise ValueError("checkpoint training_data.task does not match tic_tac_toe")
    datasets = training_data.get("datasets")
    if not isinstance(datasets, list) or len(datasets) != 1:
        raise ValueError("tic-tac-toe v1 requires exactly one training dataset")
    entry = datasets[0]
    if entry.get("robot_type") != "sim_so101":
        raise ValueError("tic-tac-toe training dataset robot_type must be sim_so101")
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tic-tac-toe training dataset name is invalid")
    if not 1 <= episodes_per_dataset <= 25:
        raise ValueError("tic-tac-toe episodes_per_dataset must be in [1, 25]")
    selected_splits = tuple(splits)
    if not selected_splits or any(value not in {"train_seen", "heldout"} for value in selected_splits):
        raise ValueError("tic-tac-toe splits must contain train_seen and/or heldout")

    dataset = _resolve_dataset(Path(dataset_root), name)
    collection_path = dataset / "meta" / "collection_manifest.json"
    collection = _read_json(collection_path)
    if collection.get("task") != "tic_tac_toe":
        raise ValueError("collection manifest task does not match tic_tac_toe")
    if collection.get("version") != "v1_fixed" or collection.get("selection") != "production":
        raise ValueError("tic-tac-toe evaluation requires the v1_fixed production dataset")
    if collection.get("automatic_checks_passed") is not True:
        raise ValueError("tic-tac-toe collection automatic gate did not pass")
    rows = collection.get("selected_episodes")
    if not isinstance(rows, list) or len(rows) != 300:
        raise ValueError("tic-tac-toe production collection must contain 300 episodes")

    from tasks.tic_tac_toe.split import load_v1_split_manifest

    split_path = _split_manifest_path()
    split_manifest = load_v1_split_manifest(split_path)
    split_hash = split_manifest["manifest_sha256"]
    if collection.get("split_manifest_sha256") != split_hash:
        raise ValueError("collection and frozen split manifest hashes do not match")
    source_by_state = {row["state_id"]: int(row["episode_index"]) for row in rows}
    definitions = {
        "train_seen": split_manifest["benchmarks"]["train_seen_25"],
        "heldout": split_manifest["benchmarks"]["orbit_heldout_25"],
    }
    train_orbits = set(split_manifest["orbit_split"]["train"])
    heldout_orbits = set(split_manifest["orbit_split"]["heldout"])
    episodes: list[dict[str, Any]] = []
    output_key = _dataset_key(name)
    for split in selected_splits:
        selected = definitions[split][:episodes_per_dataset]
        for index, row in enumerate(selected):
            orbit = row["symmetry_orbit_id"]
            expected_orbits = train_orbits if split == "train_seen" else heldout_orbits
            if orbit not in expected_orbits:
                raise ValueError(f"{split} state {row['state_id']} is in the wrong orbit set")
            if split == "train_seen" and row["state_id"] not in source_by_state:
                raise ValueError(f"train-seen state is absent from production: {row['state_id']}")
            episodes.append(
                {
                    "episode_id": f"{output_key}_{split}_{index:02d}_{row['state_id']}",
                    "dataset": name,
                    "dataset_key": output_key,
                    "split": split,
                    "split_kind": "training_orbit" if split == "train_seen" else "d4_orbit",
                    "sampling_mode": "v1_fixed",
                    **dict(row),
                    "source_episode_index": source_by_state.get(row["state_id"]),
                }
            )
    return {
        "schema": AUTO_PLAN_SCHEMA,
        "task": "tic_tac_toe",
        "generation": {
            "version": "v1_fixed",
            "episodes_per_dataset": episodes_per_dataset,
            "selected_splits": list(selected_splits),
            "split_manifest": str(split_path),
            "split_manifest_sha256": split_hash,
        },
        "datasets": [
            {
                "name": name,
                "output_key": output_key,
                "dataset_path": str(dataset),
                "manifest_relpath": "meta/collection_manifest.json",
                "manifest_sha256": _sha256(collection_path),
                "split_manifest_sha256": split_hash,
                "training_episode_count": len(rows),
            }
        ],
        "episodes": episodes,
    }


def manifest_hashes(plan: dict[str, Any]) -> dict[str, str]:
    return {item["name"]: item["manifest_sha256"] for item in plan["datasets"]}


def validate_control(control: dict[str, Any]) -> None:
    limits = {
        "max_policy_steps": MAX_POLICY_STEPS,
        "final_settle_steps": MAX_FINAL_SETTLE_STEPS,
    }
    for name, limit in limits.items():
        value = int(control[name])
        if not 1 <= value <= limit:
            raise ValueError(f"tic-tac-toe {name} must be in [1, {limit}], got {value}")


def _advance(
    model: Any,
    data: Any,
    steps: int,
    *,
    contact_pair: tuple[int, int] | None = None,
) -> bool:
    import mujoco

    contacted = False
    for _ in range(steps):
        mujoco.mj_step(model, data)
        if contact_pair is None:
            continue
        body_a, body_b = contact_pair
        for contact in data.contact:
            bodies = {
                int(model.geom_bodyid[int(contact.geom1)]),
                int(model.geom_bodyid[int(contact.geom2)]),
            }
            if body_a in bodies and body_b in bodies:
                contacted = True
                break
    return contacted


class ThreeCameraVideoWriter:
    def __init__(self, temporary_dir: Path):
        import imageio.v2 as imageio

        temporary_dir.mkdir(parents=True, exist_ok=True)
        self.paths = {role: temporary_dir / f"{role}.mp4" for role in VIDEO_ROLES}
        self.frames = 0
        self._writers = {}
        try:
            for role, path in self.paths.items():
                self._writers[role] = imageio.get_writer(
                    path,
                    fps=FPS,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=1,
                    ffmpeg_log_level="error",
                )
        except Exception:
            self.close()
            raise

    def capture(self, env: Any) -> None:
        rendered = env.render_cameras()
        frames = {
            "wrist": rendered["wrist_camera"],
            "left_rear": rendered["overhead_left_camera"],
            "right_rear": rendered["overhead_right_camera"],
        }
        for role in VIDEO_ROLES:
            self._writers[role].append_data(frames[role])
        self.frames += 1

    def close(self) -> None:
        writers, self._writers = self._writers, {}
        first_error = None
        for writer in writers.values():
            try:
                writer.close()
            except Exception as error:  # pragma: no cover - backend-specific cleanup
                first_error = first_error or error
        if first_error is not None:
            raise first_error


def _video_destination(
    output_dir: Path,
    video_prefix: Path,
    spec: dict[str, Any],
    status: str,
) -> Path:
    return output_dir / "videos" / video_prefix / status / spec["episode_id"]


def _placement_signature(
    evaluation: dict[str, Any],
    ever_active_board_contact: bool,
) -> tuple[str, int | None, bool, bool, bool] | None:
    active = evaluation.get("active_piece") or {}
    if not (
        ever_active_board_contact
        and active.get("released") is True
        and active.get("stable") is True
    ):
        return None
    if evaluation.get("task_success") is True:
        outcome = "success"
    else:
        reason = evaluation.get("failure_reason")
        if reason not in TERMINAL_FAILURES:
            return None
        outcome = str(reason)
    return (
        outcome,
        evaluation.get("placed_cell"),
        bool(evaluation.get("placement_success")),
        bool(evaluation.get("task_success")),
        bool(evaluation.get("board_state_preserved")),
    )


@dataclass
class StablePlacementTracker:
    candidate: tuple[str, int | None, bool, bool, bool] | None = None
    frames: int = 0

    def update(
        self,
        evaluation: dict[str, Any],
        *,
        ever_active_board_contact: bool,
    ) -> str | None:
        current = _placement_signature(evaluation, ever_active_board_contact)
        if current == self.candidate:
            self.frames = self.frames + 1 if current else 0
        else:
            self.candidate = current
            self.frames = 1 if current else 0
        if current is not None and self.frames >= TERMINAL_STABLE_FRAMES:
            return current[0]
        return None


def run_episode(
    spec: dict[str, Any],
    *,
    sampling_mode: str,
    worker: Any,
    metadata: dict,
    output_dir: Path,
    control: dict,
    video_prefix: Path = Path(),
    video_policy: str = "all",
) -> tuple[dict, Exception | None]:
    from tasks.common.arm import Arm
    from tasks.tic_tac_toe.environment import make_env
    from tasks.tic_tac_toe.layout import instantiate_state, state_by_id

    validate_control(control)
    if sampling_mode != "v1_fixed":
        raise ValueError(f"unsupported tic-tac-toe sampling mode: {sampling_mode}")
    if video_policy not in {"all", "failures", "none"}:
        raise ValueError(f"unsupported video policy: {video_policy}")
    state = state_by_id(spec["state_id"])
    for field in ("symmetry_orbit_id", "side_to_move", "bucket_id", "tactic", "optimal_cell"):
        if state[field] != spec[field]:
            raise ValueError(f"episode {field} does not match catalog state")
    instance = instantiate_state(state, spec["layout_seed"], sampling_mode="v1_fixed")
    temporary_dir = output_dir / "videos" / video_prefix / "_tmp" / spec["episode_id"]
    env = None
    video = None
    caught: Exception | None = None
    success = False
    termination = "infrastructure_error"
    policy_steps = settle_steps = clipped_action_steps = inference_calls = 0
    round_trip_ms: list[float] = []
    model_inference_ms: list[float] = []
    broker_queue_ms: list[float] = []
    broker_worker_round_trip_ms: list[float] = []
    broker_batch_wait_ms: list[float] = []
    broker_batch_arrival_span_ms: list[float] = []
    inference_batch_size_actual: list[int] = []
    inference_batch_size_fixed: list[int] = []
    preprocess_ms: list[float] = []
    final_evaluation: dict[str, Any] | None = None
    ever_active_board_contact = False
    terminal_reason: str | None = None
    placement_tracker = StablePlacementTracker()
    started = time.perf_counter()
    try:
        import mujoco

        env = make_env(instance)
        if not math.isclose(float(env.model.opt.timestep), 0.001, abs_tol=1e-12):
            raise ValueError(f"tic-tac-toe timestep must be 0.001, got {env.model.opt.timestep}")
        arm = Arm(env.model, env.data)
        _advance(env.model, env.data, INITIAL_SETTLE_PHYSICS_STEPS)
        active_body = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            env.instance.active_piece.name,
        )
        board_body = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "board",
        )
        ema_target = np.asarray(env.data.qpos[arm.qadr], dtype=np.float64).copy()
        prompt = state["instruction"]
        worker.request("reset", {"episode_id": spec["episode_id"], "prompt": prompt})
        if video_policy != "none":
            shutil.rmtree(temporary_dir, ignore_errors=True)
            video = ThreeCameraVideoWriter(temporary_dir)
            video.capture(env)
        final_evaluation = env.evaluate()
        termination = "running"
        chunk_index = 0
        while not success and terminal_reason is None and policy_steps < control["max_policy_steps"]:
            observation, diagnostic = build_observation(env, arm, prompt, metadata)
            preprocess_ms.append(float(diagnostic["preprocess_ms"]))
            if metadata["capabilities"]["inference_seed"]:
                observation["inference_seed"] = derive_inference_seed(
                    control["inference_seed"], spec["episode_id"], chunk_index
                )
            request_started = time.perf_counter()
            response = worker.request("infer", observation)
            round_trip_ms.append((time.perf_counter() - request_started) * 1000.0)
            inference_calls += 1
            timing = response.get("timing") or {}
            samples = (
                ("model_inference_ms", model_inference_ms, float),
                ("broker_queue_ms", broker_queue_ms, float),
                ("broker_worker_round_trip_ms", broker_worker_round_trip_ms, float),
                ("broker_batch_wait_ms", broker_batch_wait_ms, float),
                ("broker_batch_arrival_span_ms", broker_batch_arrival_span_ms, float),
                ("inference_batch_size_actual", inference_batch_size_actual, int),
                ("inference_batch_size_fixed", inference_batch_size_fixed, int),
            )
            for key, destination, cast in samples:
                if timing.get(key) is not None:
                    destination.append(cast(timing[key]))
            actions = validate_actions(response.get("actions"), metadata["chunk_size"])
            steps_this_chunk = min(
                control["execute_horizon"], control["max_policy_steps"] - policy_steps
            )
            for action in actions[:steps_this_chunk]:
                bounded = np.clip(np.asarray(action, dtype=np.float64), arm.lo, arm.hi)
                clipped_action_steps += int(np.any(np.abs(bounded - action) > 1e-8))
                command = np.clip(
                    apply_action_ema(bounded, ema_target, control["action_ema_alpha"]),
                    arm.lo,
                    arm.hi,
                )
                ema_target = command.copy()
                env.data.ctrl[arm.aids] = command
                ever_active_board_contact |= _advance(
                    env.model,
                    env.data,
                    PHYSICS_STEPS_PER_ACTION,
                    contact_pair=(active_body, board_body),
                )
                policy_steps += 1
                if video is not None:
                    video.capture(env)
                final_evaluation = env.evaluate()
                active = final_evaluation["active_piece"]
                ever_active_board_contact |= bool(active["board_contact"])
                outcome = placement_tracker.update(
                    final_evaluation,
                    ever_active_board_contact=ever_active_board_contact,
                )
                if outcome == "success":
                    success = True
                    termination = "success"
                    break
                if outcome is not None:
                    terminal_reason = outcome
                    termination = outcome
                    break
            chunk_index += 1
        if not success and terminal_reason is None:
            for _ in range(control["final_settle_steps"]):
                ever_active_board_contact |= _advance(
                    env.model,
                    env.data,
                    PHYSICS_STEPS_PER_ACTION,
                    contact_pair=(active_body, board_body),
                )
                if video is not None:
                    video.capture(env)
                settle_steps += 1
                final_evaluation = env.evaluate()
                active = final_evaluation["active_piece"]
                ever_active_board_contact |= bool(active["board_contact"])
                outcome = placement_tracker.update(
                    final_evaluation,
                    ever_active_board_contact=ever_active_board_contact,
                )
                if outcome == "success":
                    success = True
                    termination = "success_after_settle"
                    break
                if outcome is not None:
                    terminal_reason = outcome
                    termination = outcome
                    break
            if not success and terminal_reason is None:
                termination = "timeout"
    except Exception as error:
        caught = error
    finally:
        if video is not None:
            try:
                video.close()
            except Exception as error:
                caught = caught or error
        if env is not None:
            try:
                env.close()
            except Exception as error:
                caught = caught or error

    video_paths: dict[str, str] = {}
    if video_policy != "none" and caught is None:
        for role in VIDEO_ROLES:
            path = temporary_dir / f"{role}.mp4"
            if not path.is_file() or path.stat().st_size <= 0:
                caught = RuntimeError(f"video encoder produced no non-empty {role} MP4")
                break
    category = "error" if caught is not None else ("success" if success else "failure")
    keep_video = video_policy == "all" or (
        video_policy == "failures" and category in {"failure", "error"}
    )
    if temporary_dir.is_dir() and keep_video:
        destination = _video_destination(output_dir, video_prefix, spec, category)
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                shutil.rmtree(destination)
            os.replace(temporary_dir, destination)
            video_paths = {
                role: str((destination / f"{role}.mp4").relative_to(output_dir))
                for role in VIDEO_ROLES
            }
        except Exception as error:
            caught = caught or error
    elif temporary_dir.is_dir():
        shutil.rmtree(temporary_dir)
    if caught is not None:
        category = "error"
    final_evaluation = final_evaluation or {}
    placement_decided = success or terminal_reason is not None
    result = {
        "schema": "so101-sim-result-v1",
        "task": "tic_tac_toe",
        "episode_id": spec["episode_id"],
        "state_id": spec["state_id"],
        "symmetry_orbit_id": spec["symmetry_orbit_id"],
        "layout_seed": spec["layout_seed"],
        "side_to_move": spec["side_to_move"],
        "bucket_id": spec["bucket_id"],
        "occupied_count": spec["occupied_count"],
        "tactic": spec["tactic"],
        "status": "error" if caught is not None else "completed",
        "success": None if caught is not None else success,
        "placement_success": None
        if caught is not None
        else bool(placement_decided and final_evaluation.get("placement_success")),
        "task_success": None if caught is not None else success,
        "placed_cell": final_evaluation.get("placed_cell"),
        "optimal_cell": spec["optimal_cell"],
        "failure_reason": None
        if success
        else str(final_evaluation.get("failure_reason") or "timeout"),
        "termination": "infrastructure_error" if caught is not None else termination,
        "ever_active_board_contact": ever_active_board_contact,
        "initial_state": instance.to_dict(),
        "policy_steps": policy_steps,
        "settle_steps": settle_steps,
        "video_frames": 0 if video is None else video.frames,
        "video_path": video_paths.get("right_rear"),
        "video_paths": video_paths,
        "inference_calls": inference_calls,
        "round_trip": timing_summary(round_trip_ms),
        "model_inference": timing_summary(model_inference_ms),
        "preprocess": timing_summary(preprocess_ms),
        "round_trip_samples_ms": round_trip_ms,
        "model_inference_samples_ms": model_inference_ms,
        "broker_queue_samples_ms": broker_queue_ms,
        "broker_worker_round_trip_samples_ms": broker_worker_round_trip_ms,
        "clipped_action_steps": clipped_action_steps,
        "final_evaluation": final_evaluation or None,
        "wall_time_s": time.perf_counter() - started,
        "error": None if caught is None else f"{type(caught).__name__}: {caught}",
        "completed_at": utc_now(),
    }
    if inference_batch_size_actual:
        result.update(
            {
                "broker_batch_wait_samples_ms": broker_batch_wait_ms,
                "broker_batch_arrival_span_samples_ms": broker_batch_arrival_span_ms,
                "inference_batch_size_actual_samples": inference_batch_size_actual,
                "inference_batch_size_fixed_samples": inference_batch_size_fixed,
            }
        )
    return result, caught


def control_semantics() -> dict[str, Any]:
    return {
        "initial_settle_physics_steps": INITIAL_SETTLE_PHYSICS_STEPS,
        "physics_steps_per_action": PHYSICS_STEPS_PER_ACTION,
        "terminal_stable_frames": TERMINAL_STABLE_FRAMES,
        "terminal_arming_event": "active_piece_direct_board_contact",
        "max_policy_steps": MAX_POLICY_STEPS,
        "max_final_settle_steps": MAX_FINAL_SETTLE_STEPS,
    }


__all__ = [
    "TERMINAL_STABLE_FRAMES",
    "MAX_FINAL_SETTLE_STEPS",
    "MAX_POLICY_STEPS",
    "StablePlacementTracker",
    "ThreeCameraVideoWriter",
    "build_episode_plan",
    "canonical_sha256",
    "control_semantics",
    "manifest_hashes",
    "run_episode",
    "validate_control",
]
