"""One-environment continuous-prompt PBench trial runner."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from so101_sim_robot.protocol.telemetry import timing_summary, utc_now
from so101_sim_robot.simulation.control import (
    INITIAL_SETTLE_PHYSICS_STEPS,
    advance_physics,
    apply_action_ema,
    derive_inference_seed,
    frames_for_25hz_duration,
    physics_steps_per_action,
    validate_actions,
)
from so101_sim_robot.simulation.eef_control import EefActionController
from so101_sim_robot.simulation.observation import ObservationBuilder
from so101_sim_robot.simulation.video import VIDEO_LAYOUT, CompositeVideoWriter

from .home_return import auto_home
from .results import RESULT_SCHEMA
from .scoring import HomeTracker, MilestoneTracker, PenaltyTracker

SETTLE_FRAMES = 25


def _joint_command(
    scene: Any, action: Any, previous: np.ndarray, alpha: float
) -> tuple[np.ndarray, bool]:
    """关节动作到下发命令：只依赖动作和上一条命令，不依赖仿真状态。"""
    raw = np.asarray(action, dtype=np.float64)
    bounded = np.clip(raw, scene.arm.lo, scene.arm.hi)
    command = np.clip(
        apply_action_ema(bounded, previous, alpha), scene.arm.lo, scene.arm.hi
    )
    return command, bool(np.any(np.abs(bounded - raw) > 1e-8))


def _timing_sample(
    response: Mapping[str, Any], key: str, destination: list[float]
) -> None:
    value = (response.get("timing") or {}).get(key)
    if value is not None:
        destination.append(float(value))


def _gate(
    scene: Any,
    tracker: MilestoneTracker,
    conditions: list[dict[str, Any]],
) -> dict[str, Any]:
    diagnostics = []
    for condition in conditions:
        kind = condition["kind"]
        if kind == "milestone_latched":
            node_id = str(condition["node_id"])
            success = tracker.is_latched(node_id)
            diagnostics.append(
                {
                    "kind": kind,
                    "node_id": node_id,
                    "success": success,
                    "diagnostic": {"latched": success},
                }
            )
        elif kind == "state_check":
            success, diagnostic = scene.evaluate(condition)
            diagnostics.append(
                {
                    "kind": kind,
                    "check": condition["check"],
                    "success": success,
                    "diagnostic": diagnostic,
                }
            )
        else:
            raise ValueError(f"unsupported PBench gate kind {kind!r}")
    return {
        "success": all(item["success"] for item in diagnostics),
        "conditions": diagnostics,
    }


def _bound_target(gate: Mapping[str, Any]) -> dict[str, Any] | None:
    for condition in gate["conditions"]:
        diagnostic = condition.get("diagnostic") or {}
        if diagnostic.get("bound_target") is not None:
            return {
                "id": diagnostic["bound_target"],
                "selection": diagnostic.get("selection"),
                "candidates": diagnostic.get("candidates", {}),
            }
    return None


def _home_now(scene: Any, home: np.ndarray, tolerances: np.ndarray) -> dict[str, Any]:
    error = np.abs(scene.arm.qpos() - home)
    return {
        "success": bool(np.all(error <= tolerances)),
        "error_rad": error.tolist(),
        "tolerances_rad": tolerances.tolist(),
    }


def _home_failure_reason(
    prompt_id: str, return_method: str, home_check: Mapping[str, Any]
) -> str | None:
    if return_method == "runner_failed" or not home_check["success"]:
        return f"home_failed_after_{prompt_id}"
    return None


def run_trial(
    *,
    task_id: str,
    round_id: int,
    rule: dict[str, Any],
    layout: dict[str, Any],
    trial_hash: str,
    worker: Any,
    metadata: dict[str, Any],
    output_dir: Path,
    control: dict[str, Any],
) -> tuple[dict[str, Any], Exception | None]:
    control_hz = int(metadata.get("control_hz", 25))
    settle_frames = frames_for_25hz_duration(SETTLE_FRAMES, control_hz)
    home_hold_frames = frames_for_25hz_duration(25, control_hz)
    if "action_interpolation" in control:
        raise ValueError(
            "action_interpolation is no longer supported; actions hold for "
            f"{1000 / control_hz:.1f} ms"
        )

    from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD

    from .scenes import make_scene

    trial_id = f"{task_id}_round{round_id}"
    temporary_video = output_dir / "videos" / "_tmp" / f"{trial_id}.mp4"
    final_video = output_dir / "videos" / f"{trial_id}.mp4"
    scene = None
    video = None
    physics_trace = None
    physics_trace_result = None
    trace_frame = 0
    trace_phase = "policy"
    trace_action = None
    caught: Exception | None = None
    frame = 0
    inference_calls = 0
    clipped_action_steps = 0
    round_trip_ms: list[float] = []
    model_inference_ms: list[float] = []
    preprocess_ms: list[float] = []
    prompt_results: list[dict[str, Any]] = []
    initial_state = None
    final_state = None
    tracker = MilestoneTracker(rule["prompts"], control_hz=control_hz)
    penalties = PenaltyTracker(
        task_id, rule["prompts"], tracker, control_hz=control_hz
    )
    board_state_preserved = None
    started = time.perf_counter()
    home = np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=np.float64)
    tolerances = np.asarray(control["home_tolerances_rad"], dtype=np.float64)
    skip_remaining: str | None = None

    def step(steps: int) -> None:
        nonlocal trace_frame
        if physics_trace is not None:
            physics_trace.begin(
                scene.data, frame=trace_frame + 1, prompt=prompt["id"],
                phase=trace_phase, steps=steps, raw_action=trace_action,
            )
        advance_physics(scene.model, scene.data, steps)
        trace_frame += 1
        if physics_trace is not None:
            physics_trace.end(scene.data)

    try:
        scene = make_scene(task_id, layout)
        if not math.isclose(float(scene.model.opt.timestep), 0.001, abs_tol=1e-12):
            raise ValueError(
                f"PBench timestep must be 0.001, got {scene.model.opt.timestep}"
            )
        advance_physics(scene.model, scene.data, INITIAL_SETTLE_PHYSICS_STEPS)
        initial_home = _home_now(scene, home, tolerances)
        if not initial_home["success"]:
            raise RuntimeError(
                f"PBench scene did not settle at robot home: {initial_home}"
            )
        scene.freeze_initial_state()
        tracker.start_trial(scene.object_height)
        initial_state = scene.snapshot()
        observation_builder = ObservationBuilder(scene.env, scene.arm, metadata)
        uses_eef = metadata["action_spec"]["representation"] == "eef_pose"
        temporary_video.parent.mkdir(parents=True, exist_ok=True)
        temporary_video.unlink(missing_ok=True)
        video = CompositeVideoWriter(temporary_video, fps=control_hz)
        video.capture(scene.env)
        if control.get("record_physics", False):
            from so101_sim_robot.simulation.physics_trace import PhysicsTrace

            physics_trace = PhysicsTrace(
                scene.model, scene.arm, output_dir / "physics" / trial_id
            )

        for prompt in rule["prompts"]:
            if skip_remaining is not None:
                prompt_results.append(
                    {
                        "prompt_id": prompt["id"],
                        "prompt": prompt["text"],
                        "status": "skipped",
                        "termination": "skipped",
                        "skip_reason": skip_remaining,
                        "gate": None,
                        "return_method": None,
                        "frames": 0,
                        "policy_frames": 0,
                        "policy_end_frame": None,
                        "penalty_state": None,
                        "terminal_eval_frame": None,
                        "bound_target": None,
                    }
                )
                continue
            gate = _gate(scene, tracker, prompt["gate"])
            if not gate["success"]:
                skip_remaining = f"gate_failed_before_{prompt['id']}"
                prompt_results.append(
                    {
                        "prompt_id": prompt["id"],
                        "prompt": prompt["text"],
                        "status": "skipped",
                        "termination": "gate_failed",
                        "skip_reason": skip_remaining,
                        "gate": gate,
                        "return_method": None,
                        "frames": 0,
                        "policy_frames": 0,
                        "policy_end_frame": None,
                        "penalty_state": None,
                        "terminal_eval_frame": None,
                        "bound_target": None,
                    }
                )
                continue

            bound_target = _bound_target(gate)
            bind_target_nodes = prompt.get("bind_target_nodes", ())
            if bind_target_nodes:
                if bound_target is None:
                    raise RuntimeError(
                        f"PBench prompt {prompt['id']} gate did not bind a target"
                    )
                tracker.bind_target(bind_target_nodes, bound_target["id"])

            prompt_episode_id = f"{trial_id}_{prompt['id']}"
            worker.request(
                "reset", {"episode_id": prompt_episode_id, "prompt": prompt["text"]}
            )
            home_tracker = HomeTracker(tolerances, hold_frames=home_hold_frames)
            ema_target = scene.arm.qpos()
            # Auto-home bypasses IK; seed each prompt from the settled arm.
            eef_controller = (
                EefActionController(scene.model, scene.data, scene.arm)
                if uses_eef
                else None
            )
            prompt_start_frame = frame
            tracker.start_prompt(prompt["id"], scene.evaluate, scene.object_height)
            penalties.begin_prompt(prompt["id"], scene)
            max_duration_s = float(
                control.get("max_duration_s") or prompt["max_duration_s"]
            )
            max_frames = math.ceil(max_duration_s * control_hz)
            termination = "timeout"
            return_method = "none"
            auto_home_result = None
            chunk_index = 0
            trace_phase = "policy"
            while frame - prompt_start_frame < max_frames:
                observation, diagnostic = observation_builder.build(prompt["text"])
                preprocess_ms.append(float(diagnostic["preprocess_ms"]))
                if metadata["capabilities"]["inference_seed"]:
                    observation["inference_seed"] = derive_inference_seed(
                        control["inference_seed"], prompt_episode_id, chunk_index
                    )
                request_started = time.perf_counter()
                response = worker.request("infer", observation)
                round_trip_ms.append((time.perf_counter() - request_started) * 1000.0)
                inference_calls += 1
                _timing_sample(response, "model_inference_ms", model_inference_ms)
                actions = validate_actions(
                    response.get("actions"),
                    metadata["chunk_size"],
                    metadata["action_spec"]["dim"],
                )
                remaining = max_frames - (frame - prompt_start_frame)
                execute = min(control["execute_horizon"], remaining)
                returned_home = False
                for action in actions[:execute]:
                    if eef_controller is None:
                        command, clipped = _joint_command(
                            scene, action, ema_target, control["action_ema_alpha"]
                        )
                    else:
                        ik_result = eef_controller.solve(action)
                        clipped = bool(ik_result.clipped)
                        command = np.clip(
                            apply_action_ema(
                                ik_result.command,
                                ema_target,
                                control["action_ema_alpha"],
                            ),
                            scene.arm.lo,
                            scene.arm.hi,
                        )
                    clipped_action_steps += int(clipped)
                    ema_target = command.copy()
                    if eef_controller is not None:
                        eef_controller.commit(command)
                    scene.data.ctrl[scene.arm.aids] = command
                    trace_action = action
                    step(physics_steps_per_action(control_hz, frame))
                    frame += 1
                    video.capture(scene.env)
                    tracker.observe(prompt["id"], frame, scene.evaluate)
                    penalties.observe(prompt["id"], frame, scene)
                    if home_tracker.observe(scene.arm.qpos(), home):
                        termination = "policy_returned_home"
                        return_method = "policy"
                        returned_home = True
                        break
                chunk_index += 1
                if returned_home:
                    break

            policy_end_frame = frame
            policy_frames = frame - prompt_start_frame
            if return_method == "none":
                trace_phase, trace_action = "auto_home", None
                auto_home_result = auto_home(
                    scene,
                    home,
                    tolerances,
                    control_hz=control_hz,
                    start_tick=frame,
                    capture=lambda: video.capture(scene.env),
                    **({"step": step} if physics_trace is not None else {}),
                )
                frame += int(
                    auto_home_result["interpolation_frames"]
                    + auto_home_result["follow_frames"]
                )
                return_method = (
                    "runner" if auto_home_result["success"] else "runner_failed"
                )
                termination = (
                    "timeout_auto_home"
                    if auto_home_result["success"]
                    else "timeout_auto_home_failed"
                )

            trace_phase, trace_action = "settle", None
            for _ in range(settle_frames):
                step(physics_steps_per_action(control_hz, frame))
                frame += 1
                video.capture(scene.env)
            terminal_eval_frame = frame
            tracker.finish_prompt(prompt["id"], frame, scene.evaluate)
            penalties.finish_prompt(prompt["id"], termination=termination)
            if task_id == "1-1":
                target = next(iter(tracker.targets(prompt["id"], {"grasp"})))
                board_state_preserved = scene.board_state_preserved(target)
            home_check = _home_now(scene, home, tolerances)
            prompt_result = {
                "prompt_id": prompt["id"],
                "prompt": prompt["text"],
                "status": "completed",
                "termination": termination,
                "skip_reason": None,
                "gate": gate,
                "return_method": return_method,
                "home_tracker": home_tracker.diagnostic(),
                "auto_home": auto_home_result,
                "post_settle_home": home_check,
                "frames": frame - prompt_start_frame,
                "policy_frames": policy_frames,
                "policy_end_frame": policy_end_frame,
                "score_after_prompt": tracker.score,
                "penalty_state": penalties.result(prompt["id"]),
                "terminal_eval_frame": terminal_eval_frame,
                "bound_target": bound_target,
            }
            prompt_results.append(prompt_result)
            skip_remaining = _home_failure_reason(
                prompt["id"], return_method, home_check
            )

        final_state = scene.snapshot()
    except Exception as error:  # noqa: BLE001 - infrastructure errors are recorded before aborting.
        caught = error
    finally:
        if physics_trace is not None:
            try:
                physics_trace_result = physics_trace.close()
                physics_trace_result["directory"] = f"physics/{trial_id}"
            except Exception as error:  # noqa: BLE001 - persist failures like video errors.
                caught = caught or error
        if video is not None:
            try:
                video.close()
            except Exception as error:  # noqa: BLE001 - encoder failures are infrastructure errors.
                caught = caught or error
        if scene is not None:
            try:
                scene.close()
            except Exception as error:  # noqa: BLE001 - close failures must stop the run.
                caught = caught or error

    video_path = None
    if caught is None:
        if not temporary_video.is_file() or temporary_video.stat().st_size <= 0:
            caught = RuntimeError("PBench video encoder produced no non-empty MP4")
        else:
            final_video.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temporary_video, final_video)
            video_path = str(final_video.relative_to(output_dir))
    score = tracker.score
    result = {
        "schema": RESULT_SCHEMA,
        "trial_id": trial_id,
        "trial_hash": trial_hash,
        "task_id": task_id,
        "round": round_id,
        "status": "error" if caught is not None else "completed",
        "score": score,
        "success": bool(caught is None and math.isclose(score, 1.0, abs_tol=1e-9)),
        "prompts": prompt_results,
        "milestones": tracker.result(),
        "board_state_preserved": board_state_preserved,
        "initial_layout": layout,
        "initial_state": initial_state,
        "final_state": final_state,
        "video_path": video_path,
        "physics_trace": physics_trace_result,
        "video_layout": VIDEO_LAYOUT,
        "control_hz": control_hz,
        "video_frames": 0 if video is None else video.frames,
        "inference_calls": inference_calls,
        "clipped_action_steps": clipped_action_steps,
        "round_trip": timing_summary(round_trip_ms),
        "model_inference": timing_summary(model_inference_ms),
        "preprocess": timing_summary(preprocess_ms),
        "round_trip_samples_ms": round_trip_ms,
        "model_inference_samples_ms": model_inference_ms,
        "wall_time_s": time.perf_counter() - started,
        "error": None if caught is None else f"{type(caught).__name__}: {caught}",
        "completed_at": utc_now(),
    }
    return result, caught


__all__ = ["SETTLE_FRAMES", "run_trial"]
