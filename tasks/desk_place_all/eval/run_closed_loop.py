"""Closed-loop desk_place_all eval for joint or EEF starVLA policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.eef_pose import EefPoseHelper  # noqa: E402
from tasks.common.expert_lib import Arm, SUBSTEPS  # noqa: E402
from tasks.desk_place_all.eval.eef_ik_adapter import EefIkAdapter  # noqa: E402
from tasks.desk_place_all.eval.input_adapter import build_policy_example  # noqa: E402
from tasks.desk_place_all.expert.expert import (  # noqa: E402
    prepare_initial_state,
    sample_and_prepare_initial_state,
)
from tasks.desk_place_all.scene import SceneSpec, make_env, sample_scene, scene_instruction  # noqa: E402


def _load_websocket_client(starvla_dir: str):
    if starvla_dir and starvla_dir not in sys.path:
        sys.path.insert(0, starvla_dir)
    try:
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
    except Exception as exc:
        raise SystemExit(
            f"Could not import WebsocketClientPolicy from {starvla_dir!r}: {exc}"
        ) from exc
    return WebsocketClientPolicy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--starvla-dir", default=os.environ.get("STARVLA_ROOT"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--action-space", choices=("joint", "eef"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("train-seen", "held-out", "dev"), default="dev")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=200000)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--unnorm-key", default="new_embodiment")
    parser.add_argument("--results-dir", type=Path, default=Path("tasks/desk_place_all/eval/results"))
    parser.add_argument("--video-fps", type=int, default=25)
    parser.add_argument("--no-save-videos", action="store_true")
    args = parser.parse_args()
    if not args.starvla_dir:
        parser.error("set STARVLA_ROOT or pass --starvla-dir")
    return args


def _scene_from_dict(scene: dict) -> SceneSpec:
    return SceneSpec(
        box_kind=scene["box_kind"],
        box_center=tuple(scene["box_center_m"]),
        box_color=scene["box_color"],
        shapes=tuple(scene["shapes"]),
        block_colors=tuple(scene["block_colors"]),
        block_centers=tuple(tuple(center) for center in scene["block_centers_m"]),
    )


def load_manifest(args: argparse.Namespace) -> tuple[list[dict], str | None]:
    if args.manifest is None:
        episodes = [
            {
                "episode_index": index,
                "seed": args.seed + index,
                "scene": sample_scene(args.seed + index).to_dict(),
            }
            for index in range(args.episodes)
        ]
        return episodes, None
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        episodes = payload.get("episodes", [])
    else:
        episodes = payload
    checksum = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    return episodes[: args.episodes], checksum


def _load_imageio():
    try:
        import imageio.v2 as imageio
    except Exception as exc:
        raise SystemExit(f"Video saving requires imageio: {exc}") from exc
    return imageio


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _pad_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    out = np.zeros((height, image.shape[1], image.shape[2]), dtype=image.dtype)
    out[: image.shape[0], : image.shape[1], :] = image
    return out


def _compose_video_frame(env) -> np.ndarray:
    images = env.render_cameras()
    ordered = [
        _to_uint8_rgb(images["wrist_camera"]),
        _to_uint8_rgb(images["overhead_left_camera"]),
        _to_uint8_rgb(images["overhead_right_camera"]),
    ]
    height = max(image.shape[0] for image in ordered)
    return np.concatenate([_pad_to_height(image, height) for image in ordered], axis=1)


def _step_action(env, arm: Arm, action: np.ndarray) -> int:
    clipped = np.clip(action, arm.lo, arm.hi).astype(np.float64)
    clip_count = int(np.any(np.abs(clipped - action) > 1e-8))
    env.data.ctrl[arm.aids] = clipped
    for _ in range(2):
        for _ in range(SUBSTEPS):
            mujoco.mj_step(env.model, env.data)
    return clip_count


def _state_for_policy(
    action_space: str,
    env,
    arm: Arm,
    eef_pose: EefPoseHelper,
) -> np.ndarray:
    qpos = env.data.qpos[arm.qadr].astype(np.float32)
    if action_space == "joint":
        return qpos[None, :]
    return eef_pose.pose_from_joints(env.data, qpos)[None, :]


def _failure_reason(success: bool, non_finite: bool, ik_divergence: bool) -> str | None:
    if success:
        return None
    if non_finite:
        return "non_finite_action"
    if ik_divergence:
        return "ik_divergence"
    return "timeout"


def _wilson(successes: int, total: int) -> dict[str, float]:
    if total == 0:
        return {"low": 0.0, "high": 0.0}
    z = 1.959963984540054
    phat = successes / total
    denom = 1.0 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = z * np.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return {"low": float(center - margin), "high": float(center + margin)}


def run_episode(client, args, episode: dict, root: Path, server_meta: dict) -> dict:
    seed = int(episode["seed"])
    scene = _scene_from_dict(episode["scene"]) if "scene" in episode else sample_scene(seed)
    env = make_env(scene_spec=scene)
    writer = None
    tmp_video_path = None
    final_video_path = None
    try:
        initial_qpos = episode.get("initial_qpos_rad")
        if initial_qpos is not None:
            initial_qpos = np.asarray(initial_qpos, dtype=np.float64)
            initial_reject = prepare_initial_state(env, initial_qpos)
        else:
            rng = np.random.default_rng(seed + 1_000_003)
            initial_qpos, initial_reject = sample_and_prepare_initial_state(env, rng)
        if initial_reject is not None or initial_qpos is None:
            raise RuntimeError(
                f"failed to initialize episode seed={seed}: {initial_reject}"
            )
        arm = Arm(env.model, env.data)
        eef_pose = EefPoseHelper(env.model, arm)
        eef_adapter = EefIkAdapter(env.model, env.data, arm) if args.action_space == "eef" else None
        instruction = episode.get("instruction") or scene_instruction(scene)
        chunk_size = int(server_meta.get("action_chunk_size", 8))
        cached_chunk: np.ndarray | None = None
        success = False
        non_finite = False
        policy_requests = 0
        latencies_ms = []
        action_clip_count = 0

        if not args.no_save_videos:
            imageio = _load_imageio()
            tmp_dir = root / "videos" / "_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_video_path = tmp_dir / f"episode_{episode['episode_index']:03d}_seed_{seed}.mp4"
            writer = imageio.get_writer(tmp_video_path, fps=args.video_fps, macro_block_size=1)
            writer.append_data(_compose_video_frame(env))

        for step in range(args.max_steps):
            if cached_chunk is None or step % chunk_size == 0:
                example = build_policy_example(
                    env,
                    instruction=instruction,
                    state=_state_for_policy(args.action_space, env, arm, eef_pose),
                )
                started = time.perf_counter()
                response = client.predict_action(
                    {
                        "examples": [example],
                        "unnorm_key": args.unnorm_key,
                        "do_sample": False,
                    }
                )
                latencies_ms.append((time.perf_counter() - started) * 1000.0)
                policy_requests += 1
                if not response.get("ok", True):
                    raise RuntimeError(response.get("error", {}).get("message", "policy error"))
                cached_chunk = np.asarray(response["data"]["actions"], dtype=np.float32)[0]
                expected_dim = 6 if args.action_space == "joint" else 7
                if cached_chunk.ndim != 2 or cached_chunk.shape[1] != expected_dim:
                    raise RuntimeError(
                        f"server action shape {cached_chunk.shape} does not match "
                        f"{args.action_space} dim {expected_dim}"
                    )

            raw_action = cached_chunk[step % chunk_size]
            if not np.isfinite(raw_action).all():
                non_finite = True
                break
            if args.action_space == "joint":
                command = raw_action
            else:
                assert eef_adapter is not None
                command, _resid, _failed = eef_adapter.command_from_eef(raw_action)
                if eef_adapter.stats.divergence:
                    break
            action_clip_count += _step_action(env, arm, command)
            if writer is not None:
                writer.append_data(_compose_video_frame(env))
            info = env.get_info()
            if bool(info["success"]):
                success = True
                break

        steps = step + 1
        info = env.get_info()
        if writer is not None:
            writer.close()
            status = "success" if success else "failure"
            final_dir = root / "videos" / status
            final_dir.mkdir(parents=True, exist_ok=True)
            final_video_path = final_dir / (
                f"episode_{episode['episode_index']:03d}_seed_{seed}_steps_{steps:03d}.mp4"
            )
            if final_video_path.exists():
                final_video_path.unlink()
            shutil.move(str(tmp_video_path), final_video_path)

        ik_stats = eef_adapter.stats if eef_adapter is not None else None
        return {
            "run_id": args.run_id,
            "checkpoint": args.checkpoint,
            "mode": args.mode,
            "episode_index": int(episode["episode_index"]),
            "seed": seed,
            "scene": scene.to_dict(),
            "initial_qpos_rad": [float(value) for value in initial_qpos],
            "instruction": instruction,
            "success": success,
            "steps": steps,
            "num_blocks": int(info["num_blocks"]),
            "num_correctly_placed": int(info["num_correctly_placed"]),
            "per_block_final_metrics": info["blocks"],
            "action_clip_count": action_clip_count,
            "non_finite_action": non_finite,
            "policy_requests": policy_requests,
            "mean_policy_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
            "video_path": None if final_video_path is None else str(final_video_path),
            "failure_reason": _failure_reason(
                success,
                non_finite,
                bool(ik_stats and ik_stats.divergence),
            ),
            "action_space": args.action_space,
            "ik_failure_count": 0 if ik_stats is None else ik_stats.failure_count,
            "ik_resid_mean": 0.0 if ik_stats is None else ik_stats.mean,
            "ik_resid_p99": 0.0 if ik_stats is None else ik_stats.p99,
        }
    finally:
        if writer is not None:
            writer.close()
        env.close()


def summarize(results: list[dict], args, manifest_checksum: str | None) -> dict:
    successes = sum(int(row["success"]) for row in results)
    by_group: dict[str, dict[str, int]] = defaultdict(lambda: {"success": 0, "total": 0})
    for row in results:
        scene = row["scene"]
        groups = {
            "overall": "overall",
            "box_kind": scene["box_kind"],
            "num_blocks": f"N={len(scene['shapes'])}",
        }
        for group_name, group_value in groups.items():
            key = f"{group_name}:{group_value}"
            by_group[key]["success"] += int(row["success"])
            by_group[key]["total"] += 1
    failure_counts = Counter(row["failure_reason"] or "success" for row in results)
    return {
        "run_id": args.run_id,
        "checkpoint": args.checkpoint,
        "mode": args.mode,
        "action_space": args.action_space,
        "manifest": None if args.manifest is None else str(args.manifest),
        "manifest_checksum": manifest_checksum,
        "episodes": len(results),
        "successes": successes,
        "success_rate": successes / len(results) if results else 0.0,
        "wilson_95": _wilson(successes, len(results)),
        "groups": {
            key: {
                **value,
                "success_rate": value["success"] / value["total"] if value["total"] else 0.0,
                "wilson_95": _wilson(value["success"], value["total"]),
            }
            for key, value in sorted(by_group.items())
        },
        "failure_reason_counts": dict(failure_counts),
        "mean_steps": float(np.mean([row["steps"] for row in results])) if results else 0.0,
        "action_clip_count": int(sum(row["action_clip_count"] for row in results)),
        "non_finite_action_count": int(sum(row["non_finite_action"] for row in results)),
        "ik_failure_count": int(sum(row["ik_failure_count"] for row in results)),
        "ik_resid_p99_max": float(max([row["ik_resid_p99"] for row in results], default=0.0)),
    }


def main() -> None:
    args = parse_args()
    WebsocketClientPolicy = _load_websocket_client(args.starvla_dir)
    episodes, manifest_checksum = load_manifest(args)
    root = args.results_dir / args.run_id / Path(args.checkpoint).stem / args.mode
    root.mkdir(parents=True, exist_ok=True)
    results_path = root / "results.jsonl"
    summary_path = root / "summary.json"

    client = WebsocketClientPolicy(args.host, args.port)
    server_meta = client.get_server_metadata()
    expected_keys = {
        "joint": ["action.single_arm", "action.gripper"],
        "eef": ["action.eef_position", "action.eef_rotation", "action.eef_gripper"],
    }[args.action_space]
    if server_meta.get("action_keys") and server_meta["action_keys"] != expected_keys:
        raise SystemExit(
            f"server action_keys={server_meta['action_keys']} do not match "
            f"{args.action_space}: {expected_keys}"
        )

    results = []
    with results_path.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            row = run_episode(client, args, episode, root, server_meta)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            results.append(row)
            print(
                f"episode={row['episode_index']:03d} seed={row['seed']} "
                f"success={row['success']} steps={row['steps']} "
                f"failure={row['failure_reason']}"
            )

    summary = summarize(results, args, manifest_checksum)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
