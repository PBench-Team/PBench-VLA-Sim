"""用真机 v2.1 joint checkpoint 在 desk_place_all MuJoCo 场景闭环评测。"""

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
PROJECT_ROOT = HERE.parents[3]
DEFAULT_STARVLA_DIR = os.environ.get("STARVLA_ROOT")
DEFAULT_MANIFEST = HERE / "manifests/real_v21_tasks_100_seed300000.json"
sys.path.insert(0, str(PROJECT_ROOT))

from tasks.common.expert_lib import Arm  # noqa: E402
from tasks.desk_place_all.eval.input_adapter import build_policy_example  # noqa: E402
from tasks.desk_place_all.expert.expert import prepare_initial_state  # noqa: E402
from tasks.desk_place_all.scene import SceneSpec, make_env  # noqa: E402

from unit_adapter import real_action_to_sim_units, sim_state_to_real_units  # noqa: E402


EXPECTED_ACTION_KEYS = ["action.single_arm", "action.gripper"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--starvla-dir", type=Path, default=DEFAULT_STARVLA_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--unnorm-key", default="new_embodiment")
    parser.add_argument(
        "--run-id",
        default="so101_real_v21_qwen35_0p8b_full_joint_step6000_real2sim",
    )
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--no-save-videos", action="store_true")
    parser.add_argument("--allow-checkpoint-mismatch", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.starvla_dir is None:
        parser.error("set STARVLA_ROOT or pass --starvla-dir")
    if args.checkpoint is None:
        args.checkpoint = (
            args.starvla_dir
            / "playground/Checkpoints/so101_real_v21_qwen35_0p8b_full_joint"
            / "checkpoints/steps_10000_pytorch_model.pt"
        )
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.control_hz <= 0:
        parser.error("--control-hz must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume 与 --overwrite 不能同时使用")
    return args


def _load_websocket_client(starvla_dir: Path):
    path = str(starvla_dir)
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
    except Exception as exc:
        raise SystemExit(f"无法从 {starvla_dir} 导入 WebsocketClientPolicy: {exc}") from exc
    return WebsocketClientPolicy


def _scene_from_dict(scene: dict) -> SceneSpec:
    return SceneSpec(
        box_kind=scene["box_kind"],
        box_center=tuple(scene["box_center_m"]),
        box_color=scene["box_color"],
        shapes=tuple(scene["shapes"]),
        block_colors=tuple(scene["block_colors"]),
        block_centers=tuple(tuple(center) for center in scene["block_centers_m"]),
    )


def load_manifest(path: Path, episodes: int) -> tuple[list[dict], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "so101_real2sim_eval_manifest_v1":
        raise SystemExit(f"不支持的 manifest schema: {payload.get('schema')!r}")
    items = payload.get("items", [])
    if len(items) < episodes:
        raise SystemExit(f"manifest 只有 {len(items)} 条，--episodes={episodes}")
    selected = items[:episodes]
    if [row["episode_index"] for row in selected] != list(range(episodes)):
        raise SystemExit("manifest episode_index 必须从 0 连续递增")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    return selected, checksum


def _resolve_server_checkpoint(server_value: str, starvla_dir: Path) -> Path:
    path = Path(server_value)
    if not path.is_absolute():
        path = starvla_dir / path
    return path.resolve()


def validate_server_metadata(args: argparse.Namespace, metadata: dict) -> int:
    if metadata.get("action_keys") != EXPECTED_ACTION_KEYS:
        raise SystemExit(
            f"server action_keys={metadata.get('action_keys')}，期望 {EXPECTED_ACTION_KEYS}"
        )
    keys = metadata.get("available_unnorm_keys", [])
    if args.unnorm_key not in keys:
        raise SystemExit(f"unnorm_key={args.unnorm_key!r} 不在 server keys={keys}")
    chunk_size = int(metadata.get("action_chunk_size", 0))
    if chunk_size <= 0:
        raise SystemExit(f"无效的 action_chunk_size={chunk_size}")

    server_checkpoint = metadata.get("ckpt_path")
    if not server_checkpoint:
        raise SystemExit("server metadata 缺少 ckpt_path")
    expected = args.checkpoint.resolve()
    actual = _resolve_server_checkpoint(server_checkpoint, args.starvla_dir)
    if actual != expected and not args.allow_checkpoint_mismatch:
        raise SystemExit(
            "policy server checkpoint 与评测参数不一致：\n"
            f"  server: {actual}\n"
            f"  expected: {expected}\n"
            "如确实需要忽略，请显式传 --allow-checkpoint-mismatch"
        )
    return chunk_size


def _load_imageio():
    try:
        import imageio.v2 as imageio
    except Exception as exc:
        raise SystemExit(f"保存视频需要 imageio: {exc}") from exc
    return imageio


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def _compose_video_frame(env) -> np.ndarray:
    images = env.render_cameras()
    return np.concatenate(
        [
            _to_uint8_rgb(images["wrist_camera"]),
            _to_uint8_rgb(images["overhead_left_camera"]),
            _to_uint8_rgb(images["overhead_right_camera"]),
        ],
        axis=1,
    )


class FixedRateStepper:
    """按目标控制频率把一次 action 转成整数个 MuJoCo 物理步。"""

    def __init__(self, model: mujoco.MjModel, control_hz: float) -> None:
        self.model = model
        self.steps_per_action = 1.0 / (float(control_hz) * float(model.opt.timestep))
        if self.steps_per_action < 1.0:
            raise ValueError(
                f"control_hz={control_hz} 高于物理频率 {1.0 / model.opt.timestep}"
            )
        self.phase = 0.0

    def next_substeps(self) -> int:
        self.phase += self.steps_per_action
        substeps = int(np.floor(self.phase + 1e-12))
        self.phase -= substeps
        return substeps

    def step(self, data: mujoco.MjData) -> int:
        substeps = self.next_substeps()
        for _ in range(substeps):
            mujoco.mj_step(self.model, data)
        return substeps


def _failure_reason(success: bool, non_finite: bool) -> str | None:
    if success:
        return None
    if non_finite:
        return "non_finite_action"
    return "timeout"


def run_episode(
    client,
    args: argparse.Namespace,
    episode: dict,
    output_root: Path,
    chunk_size: int,
) -> dict:
    seed = int(episode["seed"])
    scene = _scene_from_dict(episode["scene"])
    env = make_env(scene_spec=scene)
    writer = None
    temporary_video: Path | None = None
    final_video: Path | None = None
    try:
        initial_qpos = np.asarray(episode["initial_qpos_rad"], dtype=np.float64)
        initial_reject = prepare_initial_state(env, initial_qpos)
        if initial_reject is not None:
            raise RuntimeError(f"seed={seed} 初态无效: {initial_reject}")

        arm = Arm(env.model, env.data)
        stepper = FixedRateStepper(env.model, args.control_hz)
        instruction = episode["instruction"]
        cached_chunk: np.ndarray | None = None
        success = False
        non_finite = False
        action_clip_count = 0
        policy_requests = 0
        latencies_ms: list[float] = []
        physics_substeps = 0

        if not args.no_save_videos:
            imageio = _load_imageio()
            temporary_dir = output_root / "videos/_tmp"
            temporary_dir.mkdir(parents=True, exist_ok=True)
            temporary_video = temporary_dir / (
                f"episode_{episode['episode_index']:03d}_seed_{seed}.mp4"
            )
            writer = imageio.get_writer(
                temporary_video,
                fps=args.video_fps,
                macro_block_size=1,
            )
            writer.append_data(_compose_video_frame(env))

        for step in range(args.max_steps):
            if cached_chunk is None or step % chunk_size == 0:
                qpos_rad = env.data.qpos[arm.qadr].astype(np.float64)
                state_real = sim_state_to_real_units(qpos_rad, arm.lo, arm.hi)[None, :]
                example = build_policy_example(
                    env,
                    instruction=instruction,
                    state=state_real,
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
                if cached_chunk.shape != (chunk_size, 6):
                    raise RuntimeError(
                        f"server action shape={cached_chunk.shape}，期望 {(chunk_size, 6)}"
                    )

            raw_action = cached_chunk[step % chunk_size]
            if not np.isfinite(raw_action).all():
                non_finite = True
                break
            command, was_clipped = real_action_to_sim_units(raw_action, arm.lo, arm.hi)
            action_clip_count += int(was_clipped)
            env.data.ctrl[arm.aids] = command
            physics_substeps += stepper.step(env.data)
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
            writer = None
            status = "success" if success else "failure"
            final_dir = output_root / "videos" / status
            final_dir.mkdir(parents=True, exist_ok=True)
            final_video = final_dir / (
                f"episode_{episode['episode_index']:03d}_seed_{seed}_steps_{steps:04d}.mp4"
            )
            if final_video.exists():
                final_video.unlink()
            assert temporary_video is not None
            shutil.move(str(temporary_video), final_video)

        return {
            "run_id": args.run_id,
            "checkpoint": str(args.checkpoint),
            "mode": "real2sim-held-out",
            "episode_index": int(episode["episode_index"]),
            "real_task_index": int(episode["real_task_index"]),
            "seed": seed,
            "scene": scene.to_dict(),
            "initial_qpos_rad": initial_qpos.tolist(),
            "instruction": instruction,
            "success": success,
            "steps": steps,
            "num_blocks": int(info["num_blocks"]),
            "num_correctly_placed": int(info["num_correctly_placed"]),
            "per_block_final_metrics": info["blocks"],
            "action_clip_count": action_clip_count,
            "non_finite_action": non_finite,
            "policy_requests": policy_requests,
            "mean_policy_latency_ms": (
                float(np.mean(latencies_ms)) if latencies_ms else 0.0
            ),
            "physics_substeps": physics_substeps,
            "control_hz": args.control_hz,
            "video_path": None if final_video is None else str(final_video),
            "failure_reason": _failure_reason(success, non_finite),
        }
    finally:
        if writer is not None:
            writer.close()
        env.close()


def _wilson(successes: int, total: int) -> dict[str, float]:
    if total == 0:
        return {"low": 0.0, "high": 0.0}
    z = 1.959963984540054
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * np.sqrt((rate * (1 - rate) + z * z / (4 * total)) / total)
    margin /= denominator
    return {"low": float(center - margin), "high": float(center + margin)}


def summarize(
    results: list[dict],
    args: argparse.Namespace,
    manifest_checksum: str,
    server_metadata: dict,
) -> dict:
    successes = sum(int(row["success"]) for row in results)
    per_task: dict[int, dict] = defaultdict(
        lambda: {"instruction": "", "successes": 0, "episodes": 0}
    )
    for row in results:
        group = per_task[row["real_task_index"]]
        group["instruction"] = row["instruction"]
        group["successes"] += int(row["success"])
        group["episodes"] += 1
    return {
        "run_id": args.run_id,
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "manifest_checksum": manifest_checksum,
        "mode": "real2sim-held-out",
        "control_hz": args.control_hz,
        "action_chunk_size": server_metadata.get("action_chunk_size"),
        "server_metadata": server_metadata,
        "episodes": len(results),
        "successes": successes,
        "success_rate": successes / len(results) if results else 0.0,
        "wilson_95": _wilson(successes, len(results)),
        "per_task": {
            str(task_index): {
                **group,
                "success_rate": (
                    group["successes"] / group["episodes"] if group["episodes"] else 0.0
                ),
                "wilson_95": _wilson(group["successes"], group["episodes"]),
            }
            for task_index, group in sorted(per_task.items())
        },
        "failure_reason_counts": dict(
            Counter(row["failure_reason"] or "success" for row in results)
        ),
        "mean_steps": float(np.mean([row["steps"] for row in results])) if results else 0.0,
        "mean_policy_latency_ms": (
            float(np.mean([row["mean_policy_latency_ms"] for row in results]))
            if results
            else 0.0
        ),
        "action_clip_count": int(sum(row["action_clip_count"] for row in results)),
        "non_finite_action_count": int(sum(row["non_finite_action"] for row in results)),
    }


def load_completed_results(
    results_path: Path,
    episodes: list[dict],
    args: argparse.Namespace,
) -> list[dict]:
    if not results_path.exists() or results_path.stat().st_size == 0:
        return []
    if args.overwrite:
        return []
    if not args.resume:
        raise SystemExit(
            f"结果文件已存在：{results_path}\n"
            "继续未完成评测请传 --resume；确认重跑请传 --overwrite。"
        )

    rows = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) > len(episodes):
        raise SystemExit("已有 results.jsonl 比当前 manifest 选择的 episode 更多")
    for index, row in enumerate(rows):
        expected = episodes[index]
        if row.get("episode_index") != index or row.get("seed") != expected["seed"]:
            raise SystemExit(f"已有结果第 {index} 条与当前 manifest 不一致")
        if Path(row.get("checkpoint", "")).resolve() != args.checkpoint.resolve():
            raise SystemExit(f"已有结果第 {index} 条使用了不同 checkpoint")
    return rows


def main() -> None:
    args = parse_args()
    episodes, manifest_checksum = load_manifest(args.manifest, args.episodes)
    WebsocketClientPolicy = _load_websocket_client(args.starvla_dir)
    client = WebsocketClientPolicy(args.host, args.port)
    server_metadata = client.get_server_metadata()
    chunk_size = validate_server_metadata(args, server_metadata)

    output_root = (
        args.results_dir
        / args.run_id
        / args.checkpoint.stem
        / "real2sim-held-out"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    results_path = output_root / "results.jsonl"
    summary_path = output_root / "summary.json"

    results = load_completed_results(results_path, episodes, args)
    file_mode = "w" if args.overwrite or not results else "a"
    if results:
        print(f"从已有 {len(results)} 条结果继续", flush=True)
    with results_path.open(file_mode, encoding="utf-8") as handle:
        for episode in episodes[len(results) :]:
            row = run_episode(client, args, episode, output_root, chunk_size)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            results.append(row)
            print(
                f"episode={row['episode_index']:03d} task={row['real_task_index']:02d} "
                f"seed={row['seed']} success={row['success']} steps={row['steps']} "
                f"failure={row['failure_reason']}",
                flush=True,
            )

    summary = summarize(results, args, manifest_checksum, server_metadata)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    client.close()


if __name__ == "__main__":
    main()
