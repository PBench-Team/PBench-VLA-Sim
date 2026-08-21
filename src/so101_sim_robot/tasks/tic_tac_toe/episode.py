"""Closed-loop execution for the canonical tic-tac-toe scene."""

from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np

from so101_sim_robot.simulation.control import (
    INITIAL_SETTLE_PHYSICS_STEPS,
    PHYSICS_STEPS_PER_ACTION,
    apply_action_ema,
    derive_inference_seed,
    timing_summary,
    utc_now,
    validate_actions,
)
from so101_sim_robot.simulation.observation import build_observation
from so101_sim_robot.simulation.video import (
    VIDEO_LAYOUT,
    CompositeVideoWriter,
    video_destination,
)
from so101_sim_robot.tasks.api import EpisodeOutcome, EpisodeRequest

from .outcome import StablePlacementTracker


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


def run_episode(request: EpisodeRequest) -> EpisodeOutcome:
    from tasks.common.arm import Arm
    from tasks.tic_tac_toe.environment import make_env
    from tasks.tic_tac_toe.layout import instantiate_state, state_by_id

    spec = request.spec
    worker = request.worker
    metadata = request.metadata
    output_dir = request.output_dir
    control = request.control
    video_prefix = request.video_prefix
    video_policy = request.video_policy
    from tasks.tic_tac_toe.layout import SAMPLING_MODE

    sampling_mode = spec["sampling_mode"]
    if sampling_mode != SAMPLING_MODE:
        raise ValueError(f"unsupported tic-tac-toe sampling mode: {sampling_mode}")
    if video_policy not in {"all", "failures", "none"}:
        raise ValueError(f"unsupported video policy: {video_policy}")
    state = state_by_id(spec["state_id"])
    for field in (
        "symmetry_orbit_id",
        "side_to_move",
        "bucket_id",
        "tactic",
        "optimal_cell",
    ):
        if state[field] != spec[field]:
            raise ValueError(f"episode {field} does not match catalog state")
    instance = instantiate_state(state, spec["layout_seed"])
    if instance.board_position != spec["board_position"]:
        raise ValueError("episode board_position does not match layout seed")
    temporary_video = (
        output_dir / "videos" / video_prefix / "_tmp" / f"{spec['episode_id']}.mp4"
    )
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
            raise ValueError(
                f"tic-tac-toe timestep must be 0.001, got {env.model.opt.timestep}"
            )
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
            temporary_video.parent.mkdir(parents=True, exist_ok=True)
            temporary_video.unlink(missing_ok=True)
            video = CompositeVideoWriter(temporary_video)
            video.capture(env)
        final_evaluation = env.evaluate()
        termination = "running"
        chunk_index = 0
        while (
            not success
            and terminal_reason is None
            and policy_steps < control["max_policy_steps"]
        ):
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

    if (
        video_policy != "none"
        and caught is None
        and (not temporary_video.is_file() or temporary_video.stat().st_size <= 0)
    ):
        caught = RuntimeError("video encoder produced no non-empty composite MP4")
    category = "error" if caught is not None else ("success" if success else "failure")
    video_path = None
    keep_video = video_policy == "all" or (
        video_policy == "failures" and category in {"failure", "error"}
    )
    if temporary_video.is_file() and keep_video:
        destination = video_destination(output_dir, video_prefix, spec, category)
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temporary_video, destination)
            video_path = str(destination.relative_to(output_dir))
        except Exception as error:
            caught = caught or error
            video_path = str(temporary_video.relative_to(output_dir))
    elif temporary_video.is_file():
        temporary_video.unlink()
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
        "video_path": video_path,
        "video_layout": VIDEO_LAYOUT,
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
    return EpisodeOutcome(result=result, error=caught)
