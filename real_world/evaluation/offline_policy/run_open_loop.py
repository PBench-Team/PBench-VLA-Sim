"""在真机训练数据集上进行 teacher-forced 开环动作预测评测。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DATA_ROOT = Path(os.environ.get("DATA_ROOT_DIR", REPO_ROOT / "real_world/datasets"))
DEFAULT_DATASET = DATA_ROOT / "so101_dataset_v21"
DEFAULT_STARVLA_DIR = os.environ.get("STARVLA_ROOT")
CAMERA_KEYS = (
    "observation.images.wrist",
    "observation.images.left_rear",
    "observation.images.right_rear",
)
EXPECTED_ACTION_KEYS = ["action.single_arm", "action.gripper"]
EXPECTED_STATE_KEYS = ["state.single_arm", "state.gripper"]
POLICY_IMAGE_SIZE = (224, 224)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--starvla-dir", type=Path, default=DEFAULT_STARVLA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--unnorm-key", default="new_embodiment")
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-end", type=int, default=None)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="只评测前 N 个样本，适合 smoke test；默认评测全部计划样本",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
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
    if args.stride <= 0:
        parser.error("--stride must be positive")
    if args.episode_start < 0:
        parser.error("--episode-start must be non-negative")
    if args.episode_end is not None and args.episode_end <= args.episode_start:
        parser.error("--episode-end must be greater than --episode-start")
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume 与 --overwrite 不能同时使用")
    return args


def _load_websocket_client(starvla_dir: Path):
    path = str(starvla_dir.resolve())
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        from deployment.model_server.tools.websocket_policy_client import (
            WebsocketClientPolicy,
        )
    except Exception as exc:
        raise SystemExit(
            f"无法从 {starvla_dir} 导入 WebsocketClientPolicy: {exc}"
        ) from exc
    return WebsocketClientPolicy


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def build_sample_plan(
    dataset: Path,
    *,
    stride: int,
    horizon: int,
    episode_start: int = 0,
    episode_end: int | None = None,
    max_samples: int | None = None,
) -> list[dict]:
    tasks = {
        row["task"]: int(row["task_index"])
        for row in _read_jsonl(dataset / "meta/tasks.jsonl")
    }
    episodes = _read_jsonl(dataset / "meta/episodes.jsonl")
    end = len(episodes) if episode_end is None else min(episode_end, len(episodes))
    plan: list[dict] = []
    for episode in episodes[episode_start:end]:
        if len(episode["tasks"]) != 1:
            raise ValueError(f"episode {episode['episode_index']} 不是单任务 episode")
        instruction = episode["tasks"][0]
        task_index = tasks[instruction]
        length = int(episode["length"])
        for frame_index in range(0, length - horizon + 1, stride):
            plan.append(
                {
                    "sample_id": f"{int(episode['episode_index'])}:{frame_index}",
                    "episode_index": int(episode["episode_index"]),
                    "frame_index": frame_index,
                    "task_index": task_index,
                    "instruction": instruction,
                    "episode_length": length,
                }
            )
            if max_samples is not None and len(plan) >= max_samples:
                return plan
    return plan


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
    if metadata.get("state_keys") != EXPECTED_STATE_KEYS:
        raise SystemExit(
            f"server state_keys={metadata.get('state_keys')}，期望 {EXPECTED_STATE_KEYS}"
        )
    keys = metadata.get("available_unnorm_keys", [])
    if args.unnorm_key not in keys:
        raise SystemExit(f"unnorm_key={args.unnorm_key!r} 不在 server keys={keys}")
    horizon = int(metadata.get("action_chunk_size", 0))
    if horizon <= 0:
        raise SystemExit(f"无效的 action_chunk_size={horizon}")
    server_checkpoint = metadata.get("ckpt_path")
    if not server_checkpoint:
        raise SystemExit("server metadata 缺少 ckpt_path")
    actual = _resolve_server_checkpoint(server_checkpoint, args.starvla_dir)
    expected = args.checkpoint.resolve()
    if actual != expected:
        raise SystemExit(f"server checkpoint={actual}，期望 {expected}")
    return horizon


def _prepare_policy_image(frame_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return np.asarray(Image.fromarray(rgb).resize(POLICY_IMAGE_SIZE))


def _dataset_paths(
    dataset: Path, episode_index: int, info: dict
) -> tuple[Path, list[Path]]:
    chunk_size = int(info["chunks_size"])
    episode_chunk = episode_index // chunk_size
    values = {
        "episode_chunk": episode_chunk,
        "episode_index": episode_index,
    }
    parquet = dataset / info["data_path"].format(**values)
    videos = [
        dataset / info["video_path"].format(video_key=key, **values)
        for key in CAMERA_KEYS
    ]
    return parquet, videos


def _open_videos(paths: list[Path], expected_length: int) -> list[cv2.VideoCapture]:
    captures = [cv2.VideoCapture(str(path)) for path in paths]
    for path, capture in zip(paths, captures, strict=True):
        if not capture.isOpened():
            for item in captures:
                item.release()
            raise RuntimeError(f"无法打开视频: {path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count != expected_length:
            for item in captures:
                item.release()
            raise RuntimeError(
                f"视频 {path} 有 {frame_count} 帧，期望 {expected_length}"
            )
    return captures


def _metric_block(predictions: np.ndarray, targets: np.ndarray) -> dict:
    error = predictions.astype(np.float64) - targets.astype(np.float64)
    absolute = np.abs(error)
    joint_error = error[..., :5]
    joint_absolute = absolute[..., :5]
    gripper_error = error[..., 5]
    gripper_absolute = absolute[..., 5]
    return {
        "samples": int(predictions.shape[0]),
        "action_vectors": int(predictions.shape[0] * predictions.shape[1]),
        "joint_mae_deg": float(joint_absolute.mean()),
        "joint_rmse_deg": float(np.sqrt(np.square(joint_error).mean())),
        "gripper_mae": float(gripper_absolute.mean()),
        "gripper_rmse": float(np.sqrt(np.square(gripper_error).mean())),
        "joint_within_5deg_rate": float((joint_absolute <= 5.0).mean()),
        "joint_within_10deg_rate": float((joint_absolute <= 10.0).mean()),
        "gripper_within_5_rate": float((gripper_absolute <= 5.0).mean()),
        "gripper_within_10_rate": float((gripper_absolute <= 10.0).mean()),
        "per_joint_mae_deg": joint_absolute.mean(axis=(0, 1)).tolist(),
        "per_horizon_joint_mae_deg": joint_absolute.mean(axis=(0, 2)).tolist(),
        "per_horizon_gripper_mae": gripper_absolute.mean(axis=0).tolist(),
    }


def build_summary(rows: list[dict], run_config: dict) -> dict:
    predictions = np.asarray([row["prediction"] for row in rows], dtype=np.float32)
    targets = np.asarray([row["target"] for row in rows], dtype=np.float32)
    grouped: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[int(row["task_index"])].append(index)
    per_task = {}
    for task_index, indices in sorted(grouped.items()):
        per_task[str(task_index)] = {
            "instruction": rows[indices[0]]["instruction"],
            **_metric_block(predictions[indices], targets[indices]),
        }
    latencies = [float(row["latency_ms"]) for row in rows]
    return {
        "schema": "so101_real_open_loop_summary_v1",
        "evaluation_scope": "training-set teacher-forced reconstruction; not held-out",
        "run_config": run_config,
        "overall": {
            **_metric_block(predictions, targets),
            "mean_policy_latency_ms": float(np.mean(latencies)),
            "p95_policy_latency_ms": float(np.percentile(latencies, 95)),
        },
        "per_task": per_task,
    }


def _prepare_output(
    args: argparse.Namespace, run_config: dict
) -> tuple[Path, set[str]]:
    output = args.output_dir
    if output is None:
        output = HERE / "results" / args.checkpoint.stem / f"train_stride_{args.stride}"
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "predictions.jsonl"
    summary_path = output / "summary.json"
    config_path = output / "run_config.json"
    if args.overwrite:
        results_path.unlink(missing_ok=True)
        summary_path.unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)
    if results_path.exists() and not args.resume:
        raise SystemExit(
            f"结果已存在: {results_path}；继续请传 --resume，重跑请传 --overwrite"
        )
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != run_config:
            raise SystemExit("已有 run_config.json 与本次参数不一致")
    else:
        config_path.write_text(
            json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    completed = set()
    if results_path.exists():
        completed = {row["sample_id"] for row in _read_jsonl(results_path)}
        print(f"从已有 {len(completed)} 个样本继续")
    return output, completed


def run(args: argparse.Namespace) -> Path:
    info = json.loads((args.dataset / "meta/info.json").read_text(encoding="utf-8"))
    WebsocketClientPolicy = _load_websocket_client(args.starvla_dir)
    client = WebsocketClientPolicy(args.host, args.port)
    try:
        metadata = client.get_server_metadata()
        horizon = validate_server_metadata(args, metadata)
        run_config = {
            "dataset": str(args.dataset.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "unnorm_key": args.unnorm_key,
            "stride": args.stride,
            "action_horizon": horizon,
            "episode_start": args.episode_start,
            "episode_end": args.episode_end,
            "camera_keys": list(CAMERA_KEYS),
        }
        plan = build_sample_plan(
            args.dataset,
            stride=args.stride,
            horizon=horizon,
            episode_start=args.episode_start,
            episode_end=args.episode_end,
            max_samples=args.max_samples,
        )
        output, completed = _prepare_output(args, run_config)
        pending_by_episode: dict[int, dict[int, dict]] = defaultdict(dict)
        for sample in plan:
            if sample["sample_id"] not in completed:
                pending_by_episode[sample["episode_index"]][sample["frame_index"]] = (
                    sample
                )
        results_path = output / "predictions.jsonl"
        completed_now = len(plan) - sum(
            len(value) for value in pending_by_episode.values()
        )
        print(f"计划 {len(plan)} 个样本，待评测 {len(plan) - completed_now} 个")

        with results_path.open("a", encoding="utf-8") as sink:
            for episode_index, samples in pending_by_episode.items():
                parquet_path, video_paths = _dataset_paths(
                    args.dataset, episode_index, info
                )
                table = pq.read_table(
                    parquet_path,
                    columns=[
                        "frame_index",
                        "task_index",
                        "observation.pos_state",
                        "pos_action",
                    ],
                )
                states = np.asarray(
                    table["observation.pos_state"].to_pylist(), dtype=np.float32
                )
                actions = np.asarray(table["pos_action"].to_pylist(), dtype=np.float32)
                frame_indices = np.asarray(table["frame_index"].to_numpy())
                task_indices = np.asarray(table["task_index"].to_numpy())
                expected_length = next(iter(samples.values()))["episode_length"]
                if len(table) != expected_length or not np.array_equal(
                    frame_indices, np.arange(expected_length)
                ):
                    raise RuntimeError(f"episode {episode_index} parquet 帧索引不连续")
                captures = _open_videos(video_paths, expected_length)
                try:
                    last_needed = max(samples)
                    for frame_index in range(last_needed + 1):
                        frames = []
                        for path, capture in zip(video_paths, captures, strict=True):
                            ok, frame = capture.read()
                            if not ok:
                                raise RuntimeError(
                                    f"读取 {path} 第 {frame_index} 帧失败"
                                )
                            frames.append(frame)
                        sample = samples.get(frame_index)
                        if sample is None:
                            continue
                        if int(task_indices[frame_index]) != sample["task_index"]:
                            raise RuntimeError(
                                f"sample {sample['sample_id']} task_index 不一致"
                            )
                        example = {
                            "image": [_prepare_policy_image(frame) for frame in frames],
                            "lang": sample["instruction"],
                            "state": states[frame_index][None, :],
                        }
                        started = time.perf_counter()
                        response = client.predict_action(
                            {
                                "examples": [example],
                                "unnorm_key": args.unnorm_key,
                                "do_sample": False,
                            }
                        )
                        latency_ms = (time.perf_counter() - started) * 1000.0
                        if not response.get("ok", True):
                            message = response.get("error", {}).get(
                                "message", "policy error"
                            )
                            raise RuntimeError(message)
                        prediction = np.asarray(
                            response["data"]["actions"], dtype=np.float32
                        )[0]
                        target = actions[frame_index : frame_index + horizon]
                        if prediction.shape != target.shape or prediction.shape != (
                            horizon,
                            6,
                        ):
                            raise RuntimeError(
                                f"sample {sample['sample_id']} prediction={prediction.shape}, "
                                f"target={target.shape}"
                            )
                        if not np.isfinite(prediction).all():
                            raise RuntimeError(
                                f"sample {sample['sample_id']} 出现非有限预测"
                            )
                        row = {
                            **sample,
                            "state": states[frame_index].tolist(),
                            "prediction": prediction.tolist(),
                            "target": target.tolist(),
                            "latency_ms": latency_ms,
                            "sample_metrics": _metric_block(
                                prediction[None], target[None]
                            ),
                        }
                        sink.write(
                            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                        )
                        sink.flush()
                        completed_now += 1
                        if completed_now == 1 or completed_now % 20 == 0:
                            print(
                                f"sample={completed_now}/{len(plan)} "
                                f"episode={episode_index} frame={frame_index} "
                                f"joint_mae={row['sample_metrics']['joint_mae_deg']:.3f}deg "
                                f"gripper_mae={row['sample_metrics']['gripper_mae']:.3f}"
                            )
                finally:
                    for capture in captures:
                        capture.release()

        rows = _read_jsonl(results_path)
        planned_ids = {sample["sample_id"] for sample in plan}
        selected_rows = [row for row in rows if row["sample_id"] in planned_ids]
        if len(selected_rows) != len(plan):
            raise RuntimeError(f"完成 {len(selected_rows)}/{len(plan)} 个计划样本")
        summary = build_summary(selected_rows, run_config)
        summary_path = output / "summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
        return output
    finally:
        client.close()


def main() -> None:
    output = run(parse_args())
    print(f"结果目录: {output}")


if __name__ == "__main__":
    main()
