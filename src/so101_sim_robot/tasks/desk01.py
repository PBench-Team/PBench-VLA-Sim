"""Provider-independent closed-loop driver for the authoritative DESK01 task."""

from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from so101_sim_robot.contracts import validate_actions
from so101_sim_robot.images import encode_image
from so101_sim_robot.results import timing_summary, utc_now

RAW_CAMERA_KEYS = {
    "wrist": "wrist_camera",
    "left_rear": "overhead_left_camera",
    "right_rear": "overhead_right_camera",
}
RIGHT_REAR_CAMERA = "overhead_right_cam"
PHYSICS_STEPS_PER_ACTION = 40
INITIAL_SETTLE_PHYSICS_STEPS = 250
VIDEO_SIZE = (640, 480)
FPS = 25


def derive_inference_seed(root_seed: int, episode_id: str, chunk_index: int) -> int:
    payload = f"{int(root_seed)}\0{episode_id}\0{int(chunk_index)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def apply_action_ema(action: np.ndarray, previous: np.ndarray, alpha: float) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64).reshape(6)
    previous = np.asarray(previous, dtype=np.float64).reshape(6)
    if not np.isfinite(action).all() or not np.isfinite(previous).all():
        raise ValueError("EMA inputs must contain only finite values")
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("action_ema_alpha must be finite and in (0, 1]")
    result = action.copy()
    result[:5] = alpha * action[:5] + (1.0 - alpha) * previous[:5]
    return result


def build_observation(env: Any, arm: Any, prompt: str, metadata: dict) -> tuple[dict, dict]:
    started = time.perf_counter()
    rendered = env.render_cameras()
    images: dict[str, bytes] = {}
    shapes: dict[str, list[int]] = {}
    for spec in metadata["observation_spec"]["images"]:
        role = spec["role"]
        encoded, shape = encode_image(rendered[RAW_CAMERA_KEYS[role]], spec)
        images[role] = encoded
        shapes[role] = shape
    state = np.asarray(env.data.qpos[arm.qadr], dtype=np.float32).reshape(6)
    if not np.isfinite(state).all():
        raise RuntimeError("MuJoCo joint state contains NaN or Inf")
    return (
        {
            "images": images,
            "states": {"joint_position": state.astype(float).tolist()},
            "prompt": prompt,
        },
        {
            "preprocess_ms": (time.perf_counter() - started) * 1000.0,
            "image_shapes": shapes,
            "transport_bytes": sum(len(value) for value in images.values()),
        },
    )


class RightRearVideoWriter:
    def __init__(self, model: Any, path: Path):
        import imageio.v2 as imageio
        import mujoco

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.frames = 0
        self._renderer = mujoco.Renderer(model, height=VIDEO_SIZE[1], width=VIDEO_SIZE[0])
        self._option = mujoco.MjvOption()
        self._option.geomgroup[3] = 0
        try:
            self._writer = imageio.get_writer(
                path,
                fps=FPS,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
        except Exception:
            self._renderer.close()
            raise

    def capture(self, data: Any) -> None:
        self._renderer.update_scene(
            data,
            camera=RIGHT_REAR_CAMERA,
            scene_option=self._option,
        )
        self._writer.append_data(self._renderer.render().copy())
        self.frames += 1

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            self._renderer.close()


def _advance(model: Any, data: Any, steps: int) -> None:
    import mujoco

    for _ in range(steps):
        mujoco.mj_step(model, data)


def _task(scene_id: str, task_index: int) -> tuple[dict, str, dict]:
    from tasks.desk01.catalog import build_instruction, get_scene

    scene = get_scene(scene_id)
    targets = scene["tasks"][task_index]["targets"]
    return scene, build_instruction(scene, targets), targets


def _video_destination(
    output_dir: Path,
    video_prefix: Path,
    spec: dict,
    status: str,
) -> Path:
    return output_dir / "videos" / video_prefix / status / f"{spec['episode_id']}.mp4"


def run_episode(
    spec: dict,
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
    from tasks.desk01.environment import make_env
    from tasks.desk01.layout import instantiate_scene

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
    final_evaluation = None
    started = time.perf_counter()
    try:
        scene, prompt, targets = _task(spec["scene_id"], spec["task_index"])
        instance = instantiate_scene(
            scene,
            spec["layout_seed"],
            task_index=spec["task_index"],
            sampling_mode=sampling_mode,
        )
        env = make_env(scene, instance=instance)
        if not math.isclose(float(env.model.opt.timestep), 0.001, abs_tol=1e-12):
            raise ValueError(f"DESK01 timestep must be 0.001, got {env.model.opt.timestep}")
        arm = Arm(env.model, env.data)
        _advance(env.model, env.data, INITIAL_SETTLE_PHYSICS_STEPS)
        ema_target = np.asarray(env.data.qpos[arm.qadr], dtype=np.float64).copy()
        worker.request(
            "reset",
            {"episode_id": spec["episode_id"], "prompt": prompt},
        )
        if video_policy != "none":
            temporary_video.parent.mkdir(parents=True, exist_ok=True)
            temporary_video.unlink(missing_ok=True)
            video = RightRearVideoWriter(env.model, temporary_video)
            video.capture(env.data)
        final_evaluation = env.evaluate(targets)
        success = bool(final_evaluation["success"])
        termination = "success" if success else "running"
        chunk_index = 0
        while not success and policy_steps < control["max_policy_steps"]:
            observation, diagnostic = build_observation(env, arm, prompt, metadata)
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
            actions = validate_actions(response.get("actions"), metadata["chunk_size"])
            steps_this_chunk = min(
                control["execute_horizon"],
                control["max_policy_steps"] - policy_steps,
            )
            for action in actions[:steps_this_chunk]:
                bounded = np.clip(np.asarray(action, dtype=np.float64), arm.lo, arm.hi)
                clipped_action_steps += int(np.any(np.abs(bounded - action) > 1e-8))
                command = apply_action_ema(
                    bounded,
                    ema_target,
                    control["action_ema_alpha"],
                )
                command = np.clip(command, arm.lo, arm.hi)
                ema_target = command.copy()
                env.data.ctrl[arm.aids] = command
                _advance(env.model, env.data, PHYSICS_STEPS_PER_ACTION)
                policy_steps += 1
                if video is not None:
                    video.capture(env.data)
                final_evaluation = env.evaluate(targets)
                if final_evaluation["success"]:
                    success = True
                    termination = "success"
                    break
            chunk_index += 1
        if not success:
            for _ in range(control["final_settle_steps"]):
                _advance(env.model, env.data, PHYSICS_STEPS_PER_ACTION)
                if video is not None:
                    video.capture(env.data)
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
    if video_policy != "none" and caught is None and (
        not temporary_video.is_file() or temporary_video.stat().st_size <= 0
    ):
        caught = RuntimeError("video encoder produced no non-empty MP4")
    category = "error" if caught is not None else ("success" if success else "failure")
    video_path = None
    keep_video = video_policy == "all" or (
        video_policy == "failures" and category in {"failure", "error"}
    )
    if temporary_video.is_file() and keep_video:
        destination = _video_destination(output_dir, video_prefix, spec, category)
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
    return result, caught


def _initialization_validator():
    from tasks.desk01.catalog import get_scene
    from tasks.desk01.layout import instantiate_scene
    from tasks.desk01.validation import validate_instance_physics

    def validate(scene_id: str, seed: int, task_index: int, sampling_mode: str) -> bool:
        try:
            scene = get_scene(scene_id)
            instance = instantiate_scene(
                scene,
                seed,
                task_index=task_index,
                sampling_mode=sampling_mode,
            )
            report = validate_instance_physics(instance, scene=scene, settle_steps=250)
        except (RuntimeError, ValueError, FloatingPointError):
            return False
        return bool(report.passed)

    return validate


def build_episode_plan(
    dataset_root: Path,
    training_data: dict[str, Any],
    *,
    episodes_per_dataset: int,
    selection_seed: int,
    test_seed_offset: int,
    splits: tuple[str, ...],
    **_: Any,
) -> dict[str, Any]:
    from so101_sim_robot.auto_plan import build_auto_plan

    if training_data.get("task") != "desk01":
        raise ValueError("checkpoint training_data.task does not match desk01")
    plan = build_auto_plan(
        dataset_root,
        training_data,
        episodes_per_dataset=episodes_per_dataset,
        selection_seed=selection_seed,
        test_seed_offset=test_seed_offset,
        is_valid_initialization=_initialization_validator(),
    )
    selected = set(splits)
    plan["episodes"] = [row for row in plan["episodes"] if row["split"] in selected]
    plan["generation"]["selected_splits"] = list(splits)
    return plan


def manifest_hashes(plan: dict[str, Any]) -> dict[str, str]:
    return {item["name"]: item["manifest_sha256"] for item in plan["datasets"]}


def control_semantics() -> dict[str, Any]:
    return {
        "initial_settle_physics_steps": INITIAL_SETTLE_PHYSICS_STEPS,
        "physics_steps_per_action": PHYSICS_STEPS_PER_ACTION,
    }
