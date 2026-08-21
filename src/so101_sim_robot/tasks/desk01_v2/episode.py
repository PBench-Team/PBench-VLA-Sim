"""Provider-independent closed-loop driver for DESK01 v2."""

from __future__ import annotations

import math
import os
import time

import numpy as np

from so101_sim_robot.simulation.control import (
    INITIAL_SETTLE_PHYSICS_STEPS,
    PHYSICS_STEPS_PER_ACTION,
    advance_physics,
    apply_action_ema,
    derive_inference_seed,
    timing_summary,
    utc_now,
    validate_actions,
)
from so101_sim_robot.simulation.eef_control import EefActionController
from so101_sim_robot.simulation.observation import ObservationBuilder
from so101_sim_robot.simulation.video import (
    VIDEO_LAYOUT,
    CompositeVideoWriter,
    video_destination,
)
from so101_sim_robot.tasks.api import EpisodeOutcome, EpisodeRequest


def _task(scene_id: str, task_index: int) -> tuple[dict, str, dict]:
    from tasks.desk01_v2.catalog import build_instruction, get_scene

    scene = get_scene(scene_id)
    targets = scene["tasks"][task_index]["targets"]
    return scene, build_instruction(scene, targets), targets


def _value_summary(values: list[float], unit: str) -> dict:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p95": None,
            "max": None,
            "unit": unit,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "unit": unit,
    }


def run_episode(request: EpisodeRequest) -> EpisodeOutcome:
    from tasks.common.arm import Arm
    from tasks.desk01_v2.environment import make_env
    from tasks.desk01_v2.layout import instantiate_scene

    spec = request.spec
    worker = request.worker
    metadata = request.metadata
    output_dir = request.output_dir
    control = request.control
    video_prefix = request.video_prefix
    video_policy = request.video_policy
    sampling_mode = spec["sampling_mode"]
    if video_policy not in {"all", "failures", "none"}:
        raise ValueError(f"unsupported video policy: {video_policy}")
    temporary_video = (
        output_dir / "videos" / video_prefix / "_tmp" / f"{spec['episode_id']}.mp4"
    )
    env = None
    video = None
    caught: Exception | None = None
    success = False
    termination = "infrastructure_error"
    policy_steps = 0
    settle_steps = 0
    clipped_action_steps = 0
    inference_calls = 0
    round_trip_ms: list[float] = []
    model_inference_ms: list[float] = []
    broker_queue_ms: list[float] = []
    broker_worker_round_trip_ms: list[float] = []
    broker_batch_wait_ms: list[float] = []
    broker_batch_arrival_span_ms: list[float] = []
    inference_batch_size_actual: list[int] = []
    inference_batch_size_fixed: list[int] = []
    preprocess_ms: list[float] = []
    ik_solve_ms: list[float] = []
    ik_position_residual_m: list[float] = []
    ik_rotation_residual_rad: list[float] = []
    ik_nonconverged_steps = 0
    ik_held_steps = 0
    final_evaluation = None
    started = time.perf_counter()
    try:
        scene, prompt, targets = _task(spec["scene_id"], spec["task_index"])
        instance = instantiate_scene(
            scene,
            spec["layout_seed"],
            task_index=spec["task_index"],
            sampling_mode=sampling_mode,
            layout_id=spec["layout_id"],
        )
        env = make_env(scene, instance=instance)
        if not math.isclose(float(env.model.opt.timestep), 0.001, abs_tol=1e-12):
            raise ValueError(
                f"DESK01 timestep must be 0.001, got {env.model.opt.timestep}"
            )
        arm = Arm(env.model, env.data)
        advance_physics(env.model, env.data, INITIAL_SETTLE_PHYSICS_STEPS)
        ema_target = np.asarray(env.data.qpos[arm.qadr], dtype=np.float64).copy()
        observation_builder = ObservationBuilder(env, arm, metadata)
        eef_controller = (
            EefActionController(env.model, env.data, arm)
            if metadata["action_spec"]["representation"] == "eef_pose"
            else None
        )
        worker.request(
            "reset",
            {"episode_id": spec["episode_id"], "prompt": prompt},
        )
        if video_policy != "none":
            temporary_video.parent.mkdir(parents=True, exist_ok=True)
            temporary_video.unlink(missing_ok=True)
            video = CompositeVideoWriter(temporary_video)
            video.capture(env)
        final_evaluation = env.evaluate(targets)
        success = bool(final_evaluation["success"])
        termination = "success" if success else "running"
        chunk_index = 0
        while not success and policy_steps < control["max_policy_steps"]:
            observation, diagnostic = observation_builder.build(prompt)
            preprocess_ms.append(float(diagnostic["preprocess_ms"]))
            if metadata["capabilities"]["inference_seed"]:
                observation["inference_seed"] = derive_inference_seed(
                    control["inference_seed"],
                    spec["episode_id"],
                    chunk_index,
                )
            request_started = time.perf_counter()
            response = worker.request("infer", observation)
            round_trip_ms.append((time.perf_counter() - request_started) * 1000.0)
            inference_calls += 1
            model_value = (response.get("timing") or {}).get("model_inference_ms")
            if model_value is not None:
                model_inference_ms.append(float(model_value))
            queue_value = (response.get("timing") or {}).get("broker_queue_ms")
            if queue_value is not None:
                broker_queue_ms.append(float(queue_value))
            worker_value = (response.get("timing") or {}).get(
                "broker_worker_round_trip_ms"
            )
            if worker_value is not None:
                broker_worker_round_trip_ms.append(float(worker_value))
            batch_wait_value = (response.get("timing") or {}).get(
                "broker_batch_wait_ms"
            )
            if batch_wait_value is not None:
                broker_batch_wait_ms.append(float(batch_wait_value))
            arrival_span_value = (response.get("timing") or {}).get(
                "broker_batch_arrival_span_ms"
            )
            if arrival_span_value is not None:
                broker_batch_arrival_span_ms.append(float(arrival_span_value))
            actual_size = (response.get("timing") or {}).get(
                "inference_batch_size_actual"
            )
            fixed_size = (response.get("timing") or {}).get(
                "inference_batch_size_fixed"
            )
            if actual_size is not None:
                inference_batch_size_actual.append(int(actual_size))
            if fixed_size is not None:
                inference_batch_size_fixed.append(int(fixed_size))
            actions = validate_actions(
                response.get("actions"),
                metadata["chunk_size"],
                metadata["action_spec"]["dim"],
            )
            steps_this_chunk = min(
                control["execute_horizon"],
                control["max_policy_steps"] - policy_steps,
            )
            for action in actions[:steps_this_chunk]:
                if eef_controller is None:
                    bounded = np.clip(
                        np.asarray(action, dtype=np.float64), arm.lo, arm.hi
                    )
                    clipped_action_steps += int(np.any(np.abs(bounded - action) > 1e-8))
                else:
                    ik_result = eef_controller.solve(action)
                    bounded = ik_result.command
                    clipped_action_steps += int(ik_result.clipped)
                    ik_solve_ms.append(ik_result.solve_ms)
                    if np.isfinite(ik_result.position_residual_m):
                        ik_position_residual_m.append(ik_result.position_residual_m)
                    if np.isfinite(ik_result.rotation_residual_rad):
                        ik_rotation_residual_rad.append(ik_result.rotation_residual_rad)
                    ik_nonconverged_steps += int(not ik_result.converged)
                    ik_held_steps += int(ik_result.held)
                command = apply_action_ema(
                    bounded,
                    ema_target,
                    control["action_ema_alpha"],
                )
                command = np.clip(command, arm.lo, arm.hi)
                ema_target = command.copy()
                if eef_controller is not None:
                    eef_controller.commit(command)
                env.data.ctrl[arm.aids] = command
                advance_physics(env.model, env.data, PHYSICS_STEPS_PER_ACTION)
                policy_steps += 1
                if video is not None:
                    video.capture(env)
                final_evaluation = env.evaluate(targets)
                if final_evaluation["success"]:
                    success = True
                    termination = "success"
                    break
            chunk_index += 1
        if not success:
            for _ in range(control["final_settle_steps"]):
                advance_physics(env.model, env.data, PHYSICS_STEPS_PER_ACTION)
                if video is not None:
                    video.capture(env)
                settle_steps += 1
            final_evaluation = env.evaluate(targets)
            success = bool(final_evaluation["success"])
            termination = "success_after_settle" if success else "timeout"
    except Exception as error:
        caught = error
    finally:
        if video is not None:
            try:
                video.close()
            except Exception as error:
                if caught is None:
                    caught = error
        if env is not None:
            try:
                env.close()
            except Exception as error:
                if caught is None:
                    caught = error
    if (
        video_policy != "none"
        and caught is None
        and (not temporary_video.is_file() or temporary_video.stat().st_size <= 0)
    ):
        caught = RuntimeError("video encoder produced no non-empty MP4")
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
            if caught is None:
                caught = error
            video_path = str(temporary_video.relative_to(output_dir))
    elif temporary_video.is_file():
        temporary_video.unlink()
    result = {
        "schema": "so101-sim-result-v1",
        "episode_id": spec["episode_id"],
        "scene_id": spec["scene_id"],
        "task_index": spec["task_index"],
        "layout_seed": spec["layout_seed"],
        "status": "error" if caught is not None else "completed",
        "success": None if caught is not None else success,
        "termination": "infrastructure_error" if caught is not None else termination,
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
        "final_evaluation": final_evaluation,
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
    if metadata["action_spec"]["representation"] == "eef_pose":
        result.update(
            {
                "ik_nonconverged_steps": ik_nonconverged_steps,
                "ik_held_steps": ik_held_steps,
                "ik_solve": timing_summary(ik_solve_ms),
                "ik_position_residual": _value_summary(ik_position_residual_m, "meter"),
                "ik_rotation_residual": _value_summary(
                    ik_rotation_residual_rad, "radian"
                ),
                "ik_solve_samples_ms": ik_solve_ms,
                "ik_position_residual_samples_m": ik_position_residual_m,
                "ik_rotation_residual_samples_rad": ik_rotation_residual_rad,
            }
        )
    return EpisodeOutcome(result=result, error=caught)
