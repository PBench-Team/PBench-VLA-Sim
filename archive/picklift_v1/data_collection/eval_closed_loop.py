"""Closed-loop evaluation of a starVLA policy in the MuJoCo PickLift env.

Architecture (two processes / two environments):

  [starVLA conda env]                         [so101-nexus .venv]
   policy server (GPU, model)  <--websocket-->  THIS client (MuJoCo)
   returns already-UNNORMALIZED                 steps the env, converts
   actions in dataset units                     dataset-units -> sim radians

Data flow per step:
  obs (wrist+overhead images, joint state)
    -> example {"image": [wrist, overhead], "lang": INSTRUCTION, "state": normalized_qpos}
    -> server.predict_action -> action chunk (T, 6) in LeRobot dataset units
    -> per action: {joint.pos: value} -> leader_action_to_sim_qpos -> radians
    -> clip to action_space -> env.step

`leader_action_to_sim_qpos` is the exact inverse of `qpos_rad_to_dataset_units`
used during collection, so units round-trip cleanly.

Run in the so101-nexus .venv. The websocket client is imported from the starVLA
repo (needs `websockets` + `msgpack` available); point at it with --starvla-dir.

Example:
  MUJOCO_GL=egl python data_collection/eval_closed_loop.py \
      --starvla-dir /work/pengkun/starVLA \
      --host 127.0.0.1 --port 10093 \
      --episodes 50 --instruction "Pick up the red cube." \
      --unnorm-key new_embodiment
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from picklift_collection.config import JOINT_NAMES  # noqa: E402
from picklift_collection.env import make_env  # noqa: E402
from picklift_collection.expert import qpos_rad_to_dataset_units  # noqa: E402
from so101_nexus_core.lerobot_adapter.normalization import (  # noqa: E402
    build_so101_motors,
    leader_action_to_sim_qpos,
    read_gripper_limits_rad,
)
from so101_nexus_core.lerobot_adapter.synthetic_calibration import (  # noqa: E402
    build_synthetic_calibration,
)


def _load_websocket_client(starvla_dir: str):
    if starvla_dir and starvla_dir not in sys.path:
        sys.path.insert(0, starvla_dir)
    try:
        from deployment.model_server.tools.websocket_policy_client import (
            WebsocketClientPolicy,
        )
    except Exception as exc:  # pragma: no cover - integration glue
        raise SystemExit(
            "Could not import WebsocketClientPolicy from the starVLA repo.\n"
            f"  --starvla-dir was: {starvla_dir!r}\n"
            f"  error: {exc}\n"
            "Ensure --starvla-dir points at the starVLA checkout and that "
            "`websockets` and `msgpack` are installed in THIS env."
        )
    return WebsocketClientPolicy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop starVLA eval in MuJoCo PickLift.")
    p.add_argument("--starvla-dir", default="/work/pengkun/starVLA")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=10093)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=180)
    p.add_argument("--instruction", default="Pick up the red cube.")
    # Which dataset-stats key the SERVER should un-normalize with. For the SO101
    # NEW_EMBODIMENT DataConfig, current starVLA metadata exposes "new_embodiment".
    p.add_argument("--unnorm-key", default="new_embodiment")
    p.add_argument("--seed", type=int, default=10000)
    # Eval object-pose distribution (match the training collection ranges).
    p.add_argument("--spawn-min-radius", type=float, default=0.08)
    p.add_argument("--spawn-max-radius", type=float, default=0.18)
    p.add_argument("--spawn-angle-half-range-deg", type=float, default=120.0)
    p.add_argument("--robot-init-qpos-noise", type=float, default=0.1)
    p.add_argument("--use-ddim", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-ddim-steps", type=int, default=10)
    p.add_argument("--video-dir", type=Path, default=Path("eval_videos/closed_loop"))
    p.add_argument("--video-fps", type=int, default=30)
    p.add_argument("--no-save-videos", action="store_true")
    p.add_argument(
        "--policy-state-stats",
        type=Path,
        default=None,
        help=(
            "Optional dataset_statistics.json path for normalizing the current robot state "
            "before sending it to the policy. Defaults to the file next to the "
            "checkpoint advertised by the policy server."
        ),
    )
    p.add_argument(
        "--train-trials-jsonl",
        type=Path,
        default=None,
        help="Optional training trials.jsonl to source episode seeds from.",
    )
    p.add_argument(
        "--train-success-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --train-trials-jsonl is set, use only successful training episodes.",
    )
    return p.parse_args()


def load_episode_seeds(args: argparse.Namespace) -> list[int]:
    if args.train_trials_jsonl is None:
        return [args.seed + ep for ep in range(args.episodes)]

    seeds: list[int] = []
    with args.train_trials_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if args.train_success_only and not (
                item.get("success") and item.get("episode_index") is not None
            ):
                continue
            seeds.append(int(item["trial"]["seed"]))
            if len(seeds) >= args.episodes:
                break

    if len(seeds) < args.episodes:
        raise SystemExit(
            f"Only found {len(seeds)} seeds in {args.train_trials_jsonl}; "
            f"--episodes requires {args.episodes}."
        )
    return seeds


def build_norm_context(env) -> dict:
    return {
        "motors": build_so101_motors(use_degrees=False),
        "calibration": build_synthetic_calibration(),
        "gripper_limits_rad": read_gripper_limits_rad(env),
    }


def load_state_stats(meta: dict, unnorm_key: str, explicit_path: Path | None, starvla_dir: str) -> dict:
    stats_path = explicit_path
    if stats_path is None:
        ckpt_path = meta.get("ckpt_path")
        if not ckpt_path:
            raise SystemExit(
                "Policy server metadata did not include ckpt_path; pass --policy-state-stats."
            )
        # Server reports ckpt_path relative to the starVLA checkout it runs from; resolve it
        # against --starvla-dir so the lookup works regardless of this client's cwd.
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_absolute():
            ckpt_path = Path(starvla_dir) / ckpt_path
        stats_path = ckpt_path.parents[1] / "dataset_statistics.json"

    with stats_path.open("r", encoding="utf-8") as f:
        all_stats = json.load(f)
    try:
        return all_stats[unnorm_key]["state"]
    except KeyError as exc:
        raise SystemExit(
            f"Could not find state stats for unnorm_key={unnorm_key!r} in {stats_path}."
        ) from exc


def normalize_state_for_policy(state_rad: np.ndarray, norm: dict, state_stats: dict) -> np.ndarray:
    dataset_units = qpos_rad_to_dataset_units(
        state_rad,
        motors=norm["motors"],
        calibration=norm["calibration"],
        gripper_limits_rad=norm["gripper_limits_rad"],
    )
    min_v = np.asarray(state_stats["min"], dtype=np.float32)
    max_v = np.asarray(state_stats["max"], dtype=np.float32)
    span = max_v - min_v
    normalized = np.zeros_like(dataset_units, dtype=np.float32)
    mask = span != 0
    normalized[mask] = 2.0 * (dataset_units[mask] - min_v[mask]) / span[mask] - 1.0
    return normalized[None, :].astype(np.float32)


def dataset_action_to_sim_radians(action: np.ndarray, norm: dict, env) -> np.ndarray:
    """6-dim action (LeRobot dataset units) -> clipped sim joint-position command."""
    action_dict = {f"{name}.pos": float(v) for name, v in zip(JOINT_NAMES, action)}
    qpos_rad = leader_action_to_sim_qpos(
        action_dict,
        motors=norm["motors"],
        calibration=norm["calibration"],
        gripper_limits_rad=norm["gripper_limits_rad"],
    )
    return np.clip(qpos_rad, env.action_space.low, env.action_space.high).astype(np.float32)


def _load_imageio():
    try:
        import imageio.v2 as imageio
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        raise SystemExit(
            "Video saving requires `imageio` in the so101-nexus environment.\n"
            f"  error: {exc}"
        )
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


def _policy_image(image: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(_to_uint8_rgb(image)).resize((224, 224)), dtype=np.uint8)


def _pad_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    out = np.zeros((height, image.shape[1], image.shape[2]), dtype=image.dtype)
    out[: image.shape[0], : image.shape[1], :] = image
    return out


def _compose_video_frame(obs: dict) -> np.ndarray:
    wrist = _to_uint8_rgb(obs["wrist_camera"])
    overhead = _to_uint8_rgb(obs["overhead_camera"])
    height = max(wrist.shape[0], overhead.shape[0])
    return np.concatenate([
        _pad_to_height(wrist, height),
        _pad_to_height(overhead, height),
    ], axis=1)


def _video_paths(args, ep: int, seed: int) -> tuple[Path, Path, Path]:
    root = args.video_dir
    tmp_dir = root / "_tmp"
    success_dir = root / "success"
    failure_dir = root / "failure"
    for path in (tmp_dir, success_dir, failure_dir):
        path.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"episode_{ep:03d}_seed_{seed}.mp4"
    return tmp_path, success_dir, failure_dir


def run_episode(env, client, norm, state_stats, args, *, chunk_size: int, ep: int, seed: int) -> tuple[bool, int, float, Path | None]:
    env.reset(seed=seed)
    obs = env.unwrapped._get_obs()
    cached_chunk: np.ndarray | None = None
    success = False
    step = 0
    lift_height = 0.0
    final_video_path: Path | None = None

    writer = None
    tmp_video_path = None
    if not args.no_save_videos:
        imageio = _load_imageio()
        tmp_video_path, _, _ = _video_paths(args, ep, seed)
        writer = imageio.get_writer(tmp_video_path, fps=args.video_fps, macro_block_size=1)
        writer.append_data(_compose_video_frame(obs))

    try:
        for step in range(args.max_steps):
            if cached_chunk is None or step % chunk_size == 0:
                example = {
                    "image": [
                        _policy_image(obs["wrist_camera"]),
                        _policy_image(obs["overhead_camera"]),
                    ],
                    "lang": args.instruction,
                    "state": normalize_state_for_policy(obs["state"], norm, state_stats),
                }
                response = client.predict_action(
                    {
                        "examples": [example],
                        "unnorm_key": args.unnorm_key,
                        "do_sample": False,
                        "use_ddim": args.use_ddim,
                        "num_ddim_steps": args.num_ddim_steps,
                    }
                )
                cached_chunk = np.asarray(response["data"]["actions"])[0]  # (T, 6)

            action = cached_chunk[step % chunk_size]
            sim_action = dataset_action_to_sim_radians(action, norm, env)
            env.step(sim_action)
            obs = env.unwrapped._get_obs()
            if writer is not None:
                writer.append_data(_compose_video_frame(obs))
            info = env.unwrapped._get_info()
            lift_height = float(info.get("lift_height", 0.0))
            if bool(info.get("success", False)):
                success = True
                break
    finally:
        if writer is not None:
            writer.close()

    if tmp_video_path is not None:
        _, success_dir, failure_dir = _video_paths(args, ep, seed)
        status_dir = success_dir if success else failure_dir
        final_video_path = status_dir / (
            f"episode_{ep:03d}_seed_{seed}_steps_{step + 1:03d}"
            f"_lift_{lift_height:.3f}.mp4"
        )
        if final_video_path.exists():
            final_video_path.unlink()
        shutil.move(str(tmp_video_path), final_video_path)

    return success, step + 1, lift_height, final_video_path


def main() -> None:
    args = parse_args()
    WebsocketClientPolicy = _load_websocket_client(args.starvla_dir)

    env = make_env(
        live=False,
        n_distractors=0,
        spawn_min_radius=args.spawn_min_radius,
        spawn_max_radius=args.spawn_max_radius,
        spawn_angle_half_range_deg=args.spawn_angle_half_range_deg,
        robot_init_qpos_noise=args.robot_init_qpos_noise,
    )
    try:
        norm = build_norm_context(env)
        client = WebsocketClientPolicy(args.host, args.port)
        meta = client.get_server_metadata()
        chunk_size = int(meta.get("action_chunk_size", 8))
        available_keys = meta.get("available_unnorm_keys") or []
        if available_keys and args.unnorm_key not in available_keys:
            raise SystemExit(
                f"--unnorm-key {args.unnorm_key!r} is not available from the policy server. "
                f"Available keys: {available_keys}"
            )
        print(f"server metadata: {meta}")
        print(f"action_chunk_size={chunk_size}  unnorm_key={args.unnorm_key!r}")
        state_stats = load_state_stats(meta, args.unnorm_key, args.policy_state_stats, args.starvla_dir)

        episode_seeds = load_episode_seeds(args)
        if args.train_trials_jsonl is not None:
            print(
                f"loaded {len(episode_seeds)} seeds from {args.train_trials_jsonl} "
                f"(train_success_only={args.train_success_only})"
            )

        successes = 0
        for ep, seed in enumerate(episode_seeds):
            ok, steps, lift_height, video_path = run_episode(
                env,
                client,
                norm,
                state_stats,
                args,
                chunk_size=chunk_size,
                ep=ep,
                seed=seed,
            )
            successes += int(ok)
            print(f"episode {ep:03d} seed={seed} success={ok}  "
                  f"steps={steps} lift_height={lift_height:.3f} "
                  f"video={video_path} "
                  f"running={successes}/{ep + 1} ({100 * successes / (ep + 1):.1f}%)")

        print(f"\n=== CLOSED-LOOP SUCCESS RATE: {successes}/{len(episode_seeds)} "
              f"({100 * successes / len(episode_seeds):.1f}%) ===")
    finally:
        env.close()


if __name__ == "__main__":
    main()
