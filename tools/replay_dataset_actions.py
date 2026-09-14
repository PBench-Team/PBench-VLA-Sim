"""Replay archived joint trajectories at the dataset's declared frame rate.

This intentionally measures the deployment interpretation of the dataset: each
stored joint target is held for one dataset period. It does not reuse the expert
controller or the success labels recorded during collection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import mujoco
import numpy as np
import pyarrow.parquet as pq

from tasks.common.arm import JOINTS
from tasks.common.cadence import BASE_CONTROL_HZ, SUBSTEPS, SUPPORTED_RATES_HZ

DATASET_TO_TASK = {
    "desk01": "desk01_v2",
    "microwave": "microwave",
    "tic_tac_toe": "tic_tac_toe",
    "toaster": "toaster_v2",
}
EXPECTED_EPISODES = {
    "desk01": 422,
    "microwave": 324,
    "tic_tac_toe": 150,
    "toaster": 430,
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _task_name(root: Path, task_index: int) -> str:
    tasks = _read_jsonl(root / "meta" / "tasks.jsonl")
    by_index = {int(row["task_index"]): str(row["task"]) for row in tasks}
    try:
        return by_index[task_index]
    except KeyError as error:
        raise ValueError(f"unknown dataset task_index {task_index}") from error


def _episode_path(root: Path, episode_index: int) -> Path:
    return root / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"


def _dataset_fps(root: Path) -> int:
    fps = int(_read_json(root / "meta" / "info.json")["fps"])
    if fps not in SUPPORTED_RATES_HZ:
        raise ValueError(f"unsupported dataset fps {fps} in {root}")
    return fps


def _load_controls(path: Path, control_key: str) -> tuple[np.ndarray, int]:
    table = pq.read_table(path, columns=[control_key, "task_index"])
    controls = np.asarray(table.column(control_key).to_pylist(), dtype=np.float64)
    if controls.ndim != 2 or controls.shape[1] != len(JOINTS):
        raise ValueError(
            f"{path}: {control_key} shape is {controls.shape}, expected (N, 6)"
        )
    task_values = table.column("task_index").to_pylist()
    task_indices = {int(value) for value in task_values}
    if len(task_indices) != 1:
        raise ValueError(f"{path}: task_index is not constant: {sorted(task_indices)}")
    if not np.isfinite(controls).all():
        raise ValueError(f"{path}: {control_key} contains non-finite values")
    return controls, task_indices.pop()


def _drive(
    env: Any,
    actions: np.ndarray,
    *,
    dataset_fps: int,
) -> dict[str, float]:
    model, data = env.model, env.data
    actuators = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in JOINTS
        ]
    )
    control_range = np.asarray(model.actuator_ctrlrange[actuators], dtype=np.float64)
    clipped = np.clip(actions, control_range[:, 0], control_range[:, 1])
    maximum_clip = float(np.max(np.abs(clipped - actions), initial=0.0))
    physics_steps_per_action = SUBSTEPS * (BASE_CONTROL_HZ // dataset_fps)
    started = perf_counter()
    for target in clipped:
        data.ctrl[actuators] = target
        for _ in range(physics_steps_per_action):
            mujoco.mj_step(model, data)
    return {
        "duration_s": len(actions) / dataset_fps,
        "physics_wall_time_s": perf_counter() - started,
        "maximum_action_clip_rad": maximum_clip,
    }


def _desk_env(metadata: Mapping[str, Any]) -> tuple[Any, dict[str, str | None]]:
    from tasks.desk01_v2.catalog import get_scene
    from tasks.desk01_v2.environment import make_env
    from tasks.desk01_v2.layout import instantiate_scene

    scene = get_scene(str(metadata["scene_id"]))
    task_index = int(metadata.get("scene_task_index", metadata["task_index"]))
    instance = instantiate_scene(
        scene,
        int(metadata["layout_seed"]),
        task_index=task_index,
        sampling_mode=str(metadata["sampling_mode"]),
        layout_id=str(metadata["layout_id"]),
    )
    actual_orientations = {
        block.asset_id: block.orientation for block in instance.blocks
    }
    if actual_orientations != metadata.get("block_orientations"):
        raise ValueError("reconstructed DESK01 block orientations differ from manifest")
    targets = dict(scene["tasks"][task_index]["targets"])
    return make_env(instance), targets


def _replay_desk(
    root: Path,
    metadata: Mapping[str, Any],
    control_key: str,
    dataset_fps: int,
) -> dict[str, Any]:
    env, targets = _desk_env(metadata)
    try:
        actions, task_index = _load_controls(
            _episode_path(root, int(metadata["episode_index"])), control_key
        )
        if task_index != int(metadata["task_index"]):
            raise ValueError("DESK01 parquet task_index differs from manifest")
        timing = _drive(env, actions, dataset_fps=dataset_fps)
        evaluation = env.evaluate(targets)
        failed = [
            name
            for name, passed in evaluation["per_block"].items()
            if not passed
        ]
        scene_task_index = metadata.get(
            "scene_task_index", metadata["task_index"]
        )
        return {
            "task": f"{metadata['scene_id']}/task{scene_task_index}",
            "success": bool(evaluation["success"]),
            "failure_reason": None if evaluation["success"] else ",".join(failed),
            "evaluation": evaluation,
            "frames": len(actions),
            **timing,
        }
    finally:
        env.close()


def _replay_tic_tac_toe(
    root: Path,
    metadata: Mapping[str, Any],
    control_key: str,
    dataset_fps: int,
) -> dict[str, Any]:
    from tasks.tic_tac_toe.environment import make_env
    from tasks.tic_tac_toe.layout import instantiate_state

    instance = instantiate_state(
        str(metadata["state_id"]),
        int(metadata["layout_seed"]),
        sampling_attempt=int(metadata["sampling_attempt"]),
    )
    if instance.to_dict() != metadata["initial_state"]:
        raise ValueError("reconstructed tic-tac-toe state differs from manifest")
    env = make_env(instance)
    try:
        actions, task_index = _load_controls(
            _episode_path(root, int(metadata["episode_index"])), control_key
        )
        expected_task = int(metadata["optimal_cell"]) + (
            0 if metadata["side_to_move"] == "black" else 9
        )
        if task_index != expected_task:
            raise ValueError("tic-tac-toe parquet task_index differs from manifest")
        timing = _drive(env, actions, dataset_fps=dataset_fps)
        evaluation = env.evaluate()
        return {
            "task": f"task{expected_task}",
            "success": bool(evaluation["success"]),
            "failure_reason": evaluation["failure_reason"],
            "evaluation": evaluation,
            "frames": len(actions),
            **timing,
        }
    finally:
        env.close()


def _microwave_initial_position(config: Any, task_id: str) -> float:
    if task_id in {"open_door", "close_door"}:
        return float(config.initial_pose.door_angle_rad)
    if task_id in {"pull_drawer", "push_drawer"}:
        return float(config.initial_pose.drawer_extension_m)
    if task_id in {"turn_knob_left_to_right", "turn_knob_right_to_left"}:
        return float(config.initial_pose.lever_angle_rad)
    raise ValueError(f"{task_id} has no mechanism initial position")


def _replay_microwave(
    root: Path,
    metadata: Mapping[str, Any],
    control_key: str,
    dataset_fps: int,
) -> dict[str, Any]:
    from tasks.microwave.catalog import get_task
    from tasks.microwave.config import MicrowaveEpisodeConfig
    from tasks.microwave.environment import make_env
    from tasks.microwave.success import evaluate_task

    config = MicrowaveEpisodeConfig.from_dict(metadata["episode_config"])
    spec = get_task(str(metadata["task_id"]))
    env = make_env(episode_config=config)
    try:
        actions, task_index = _load_controls(
            _episode_path(root, int(metadata["episode_index"])), control_key
        )
        if task_index != int(metadata["task_index"]):
            raise ValueError("microwave parquet task_index differs from manifest")
        timing = _drive(env, actions, dataset_fps=dataset_fps)
        if spec.is_long_horizon:
            evaluation = evaluate_task(
                env,
                spec,
                completed_steps=spec.steps,
                step_results=[
                    {
                        "success": True,
                        "task_id": step,
                        "evidence": "ordered_dataset_action_sequence",
                    }
                    for step in spec.steps
                ],
            )
        elif spec.task_id == "place_tiramisu_in_drawer":
            evaluation = evaluate_task(env, spec)
        else:
            evaluation = evaluate_task(
                env,
                spec,
                initial_position=_microwave_initial_position(config, spec.task_id),
            )
        return {
            "task": spec.task_id,
            "success": bool(evaluation["success"]),
            "failure_reason": evaluation.get("failure_reason") or (
                None if evaluation["success"] else "target_not_reached"
            ),
            "evaluation": evaluation,
            "frames": len(actions),
            **timing,
        }
    finally:
        env.close()


def _toaster_metadata(root: Path) -> list[dict[str, Any]]:
    rows = []
    for trial in _read_jsonl(root / "meta" / "trials.jsonl"):
        if trial.get("episode_index") is None:
            continue
        rows.append({"episode_index": int(trial["episode_index"]), **trial["trial"]})
    return sorted(rows, key=lambda row: int(row["episode_index"]))


def _replay_toaster(
    root: Path,
    metadata: Mapping[str, Any],
    control_key: str,
    dataset_fps: int,
) -> dict[str, Any]:
    from tasks.toaster_v2.catalog import get_task
    from tasks.toaster_v2.environment import make_env
    from tasks.toaster_v2.instance import instance_for_task
    from tasks.toaster_v2.layout import scene_for_layout
    from tasks.toaster_v2.success import capture_task_state, evaluate_task

    spec = get_task(str(metadata["task_id"]))
    layout_id = int(metadata["layout_id"])
    scene = scene_for_layout(layout_id)
    env = make_env(scene=scene, instance=instance_for_task(spec, scene=scene))
    try:
        initial_state = capture_task_state(env)
        actions, task_index = _load_controls(
            _episode_path(root, int(metadata["episode_index"])), control_key
        )
        if _task_name(root, task_index) != spec.instruction:
            raise ValueError("toaster parquet task_index differs from task catalog")
        timing = _drive(env, actions, dataset_fps=dataset_fps)
        evaluation = evaluate_task(
            env,
            spec,
            initial_state=initial_state,
            completed_steps=spec.steps,
            robot_home_qpos_rad=env.initial_qpos(),
        )
        return {
            "task": spec.task_id,
            "layout_id": layout_id,
            "source": metadata.get("source"),
            "success": bool(evaluation["success"]),
            "failure_reason": evaluation["failure_reason"],
            "evaluation": evaluation,
            "frames": len(actions),
            **timing,
        }
    finally:
        env.close()


def _metadata(root: Path, dataset: str) -> list[dict[str, Any]]:
    if dataset == "toaster":
        return _toaster_metadata(root)
    manifest = _read_json(root / "meta" / "collection_manifest.json")
    return sorted(manifest["selected_episodes"], key=lambda row: row["episode_index"])


def _validate_complete_dataset(
    root: Path,
    dataset: str,
    metadata: list[dict[str, Any]],
) -> None:
    expected = EXPECTED_EPISODES[dataset]
    recorded = int(_read_json(root / "meta" / "info.json")["total_episodes"])
    if recorded != expected or len(metadata) != expected:
        raise ValueError(
            f"{dataset} dataset is incomplete: info={recorded}, "
            f"metadata={len(metadata)}, expected={expected}"
        )


def _worker(
    dataset: str,
    root: str,
    metadata: Mapping[str, Any],
    control_key: str,
    dataset_fps: int,
) -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    dataset_root = Path(root)
    episode_index = int(metadata["episode_index"])
    started = perf_counter()
    try:
        if dataset == "desk01":
            row = _replay_desk(
                dataset_root, metadata, control_key, dataset_fps
            )
        elif dataset == "microwave":
            row = _replay_microwave(
                dataset_root, metadata, control_key, dataset_fps
            )
        elif dataset == "tic_tac_toe":
            row = _replay_tic_tac_toe(
                dataset_root, metadata, control_key, dataset_fps
            )
        elif dataset == "toaster":
            row = _replay_toaster(
                dataset_root, metadata, control_key, dataset_fps
            )
        else:
            raise ValueError(f"unsupported dataset {dataset!r}")
        return {
            "dataset": dataset,
            "episode_index": episode_index,
            "control_key": control_key,
            "dataset_fps": dataset_fps,
            "episode_wall_time_s": perf_counter() - started,
            **row,
        }
    except Exception as error:  # Preserve per-episode infrastructure failures.
        return {
            "dataset": dataset,
            "episode_index": episode_index,
            "control_key": control_key,
            "dataset_fps": dataset_fps,
            "task": str(metadata.get("task_id", metadata.get("task_index", "unknown"))),
            "success": False,
            "hard_failure": True,
            "failure_reason": f"{type(error).__name__}: {error}",
            "frames": 0,
            "episode_wall_time_s": perf_counter() - started,
        }


def _summary(
    rows: list[dict[str, Any]],
    dataset: str,
    root: Path,
    control_key: str,
    dataset_fps: int,
) -> dict[str, Any]:
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    failure_reasons: Counter[str] = Counter()
    for row in rows:
        counter = by_task[str(row["task"])]
        counter["episodes"] += 1
        counter["successes"] += int(row["success"])
        counter["hard_failures"] += int(bool(row.get("hard_failure")))
        if not row["success"]:
            failure_reasons[str(row.get("failure_reason") or "unknown")] += 1
    task_rows = {}
    for task, counter in sorted(by_task.items()):
        task_rows[task] = {
            **counter,
            "success_rate": counter["successes"] / counter["episodes"],
        }
    episodes = len(rows)
    successes = sum(int(row["success"]) for row in rows)
    return {
        "schema": "so101_dataset_joint_replay_v2",
        "created_at": datetime.now().astimezone().isoformat(),
        "dataset": dataset,
        "dataset_root": str(root.resolve()),
        "replay_contract": {
            "control_key": control_key,
            "control_rate_hz": dataset_fps,
            "control_hold_ms": 1000.0 / dataset_fps,
            "physics_steps_per_action": (
                SUBSTEPS * (BASE_CONTROL_HZ // dataset_fps)
            ),
            "rendering": False,
            "score": "final task semantics; collection cleanliness gates excluded",
        },
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes if episodes else math.nan,
        "hard_failures": sum(int(bool(row.get("hard_failure"))) for row in rows),
        "frames": sum(int(row["frames"]) for row in rows),
        "physics_wall_time_s": sum(
            float(row.get("physics_wall_time_s", 0.0)) for row in rows
        ),
        "failure_reasons": dict(failure_reasons.most_common()),
        "tasks": task_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(DATASET_TO_TASK))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--control-key",
        choices=("pos_action", "observation.pos_state"),
        default="pos_action",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    metadata = _metadata(args.dataset_root, args.dataset)
    _validate_complete_dataset(args.dataset_root, args.dataset, metadata)
    dataset_fps = _dataset_fps(args.dataset_root)
    if args.limit is not None:
        metadata = metadata[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results_path = args.output_dir / "results.jsonl"
    results: dict[int, dict[str, Any]] = {}
    with results_path.open("w", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(metadata))) as pool:
            futures = {
                pool.submit(
                    _worker,
                    args.dataset,
                    str(args.dataset_root),
                    row,
                    args.control_key,
                    dataset_fps,
                ): int(row["episode_index"])
                for row in metadata
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                row = future.result()
                results[int(row["episode_index"])] = row
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                if completed % 25 == 0 or completed == len(futures):
                    successes = sum(int(item["success"]) for item in results.values())
                    print(
                        f"{args.dataset}: {completed}/{len(futures)} "
                        f"success={successes}/{completed}",
                        flush=True,
                    )
    ordered = [results[index] for index in sorted(results)]
    summary = _summary(
        ordered,
        args.dataset,
        args.dataset_root,
        args.control_key,
        dataset_fps,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
