"""Prepare current 30 Hz SO101 training data and an explicit simulation contract (CPU)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from lingbotvla.utils import normalize

SCENES = ("desk01", "microwave", "tic_tac_toe", "toaster_v2")


def read_sources(root):
    sources = [root / scene for scene in SCENES]
    infos = []
    for source in sources:
        info = json.loads((source / "meta/info.json").read_text())
        if (info["codebase_version"], info["robot_type"], info["fps"]) != (
            "v2.1",
            "sim_so101",
            30,
        ):
            raise ValueError(f"Expected 30 Hz sim_so101 v2.1: {source}")
        for key in ("pos_action", "observation.pos_state"):
            if (
                info["features"][key]["shape"] != [6]
                or info["units"][key]["unit"] != "radian"
            ):
                raise ValueError(f"Expected six radians: {source}: {key}")
        if {
            key for key, value in info["features"].items() if value["dtype"] == "video"
        } != {
            f"observation.images.{role}"
            for role in ("wrist", "left_rear", "right_rear")
        }:
            raise ValueError("Expected exactly three SO101 video roles")
        episodes = [
            json.loads(line)
            for line in (source / "meta/episodes.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if (
            len(episodes) != info["total_episodes"]
            or sum(e["length"] for e in episodes) != info["total_frames"]
        ):
            raise ValueError(f"Episode metadata mismatch: {source}")
        if [e["episode_index"] for e in episodes] != list(range(len(episodes))):
            raise ValueError("Episodes must have contiguous local indices")
        for episode in episodes:
            fields = {
                "episode_index": episode["episode_index"],
                "episode_chunk": episode["episode_index"] // info["chunks_size"],
            }
            data = source / info["data_path"].format(**fields)
            if pq.read_metadata(data).num_rows != episode["length"]:
                raise ValueError(f"Parquet length mismatch: {data}")
            for role in ("wrist", "left_rear", "right_rear"):
                video = source / info["video_path"].format(
                    video_key=f"observation.images.{role}", **fields
                )
                if not video.is_file() or video.stat().st_size == 0:
                    raise ValueError(f"Missing video: {video}")
        infos.append(info)
    return sources, infos


def compute_delta_stats(sources, output):
    keys = (
        "observation.state.arm.position",
        "observation.state.effector.position",
        "action.arm.position",
        "action.effector.position",
    )
    stats = {key: normalize.RunningStats() for key in keys}
    frames = 0
    for source in sources:
        for parquet in sorted((source / "data").glob("chunk-*/*.parquet")):
            table = pq.read_table(
                parquet, columns=["observation.pos_state", "pos_action"]
            )
            state = np.asarray(
                table["observation.pos_state"].to_pylist(), dtype=np.float64
            )
            action = np.asarray(table["pos_action"].to_pylist(), dtype=np.float64)
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Non-finite data: {parquet}")
            stats[keys[0]].update(state[:, :5])
            stats[keys[1]].update(state[:, 5:])
            stats[keys[3]].update(action[:, 5:])
            # Same a[t+k] - s[t] transform as training, excluding episode-tail padding.
            for offset in range(min(50, len(state))):
                stats[keys[2]].update(
                    action[offset:, :5] - state[: len(state) - offset, :5]
                )
            frames += len(state)
        print(f"Statistics complete: {source.name}", flush=True)
    normalize.save(
        output, {key: stat.get_statistics() for key, stat in stats.items()}, frames
    )
    return frames


def compute_chunk_delta_stats(sources, output, chunk_size=50):
    """v1 statistics for the real-robot pbenchv1_2 recipe (delta arm, meanstd).

    Mirrors lingbot-vla scripts/compute_norm.py: arm deltas a[t+k] - s[t] are flattened per
    sample and reshaped to (chunk_size, 5); steps past the episode end repeat the last frame,
    as LeRobot chunk padding does. Gripper action and states are per-frame.
    """
    keys = (
        "observation.state.arm.position",
        "observation.state.effector.position",
        "action.arm.position",
        "action.effector.position",
    )
    stats = {key: normalize.RunningStats() for key in keys}
    frames = 0
    for source in sources:
        for parquet in sorted((source / "data").glob("chunk-*/*.parquet")):
            table = pq.read_table(
                parquet, columns=["observation.pos_state", "pos_action"]
            )
            state = np.asarray(
                table["observation.pos_state"].to_pylist(), dtype=np.float64
            )
            action = np.asarray(table["pos_action"].to_pylist(), dtype=np.float64)
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Non-finite data: {parquet}")
            n = len(state)
            idx = np.minimum(np.arange(n)[:, None] + np.arange(chunk_size), n - 1)
            stats[keys[0]].update(state[:, :5])
            stats[keys[1]].update(state[:, 5:])
            stats[keys[2]].update((action[idx, :5] - state[:, None, :5]).reshape(n, -1))
            stats[keys[3]].update(action[:, 5:])
            frames += n
        print(f"Statistics complete: {source.name}", flush=True)
    normalize.save(
        output,
        {
            key: stat.get_statistics(chunk_size=chunk_size if key == keys[2] else None)
            for key, stat in stats.items()
        },
        frames,
    )
    return frames


def main(generation=None, project_root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Fresh training run directory"
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument(
        "--prepared-dataset", type=Path, help="v1 merged v3 output; must not exist"
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--generation",
        choices=["v1", "v2"],
        default=generation,
        required=generation is None,
    )
    parser.add_argument(
        "--project-root", type=Path, default=project_root, required=project_root is None
    )
    args = parser.parse_args()
    generation = args.generation
    repo = args.project_root.resolve()
    sources, infos = read_sources(args.dataset_root.resolve())
    total = sum(info["total_frames"] for info in infos)
    print(
        json.dumps(
            {
                "episodes": sum(i["total_episodes"] for i in infos),
                "frames": total,
                "fps": 30,
            }
        )
    )
    for path in (args.model_path, args.tokenizer_path):
        if not (path / "config.json").is_file():
            raise ValueError(f"Missing model config: {path}")
    tokenizer_config = json.loads((args.tokenizer_path / "config.json").read_text())
    expected_type = "qwen2_5_vl" if generation == "v1" else "qwen3_vl"
    if tokenizer_config.get("model_type") != expected_type:
        raise ValueError(
            f"Expected {expected_type} tokenizer/base config, not a VLA config"
        )
    if args.check_only:
        return
    if generation == "v1" and (
        args.prepared_dataset is None or args.prepared_dataset.exists()
    ):
        raise ValueError("v1 requires a fresh --prepared-dataset directory")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    robot_root = out / "robot_configs"
    robot_root.mkdir()
    robot = yaml.safe_load(
        (repo / "configs/robot_configs/pbench_sim_v2.yaml").read_text()
    )
    norm = out / "norm_stats.json"
    config = yaml.safe_load((repo / "configs/vla/so101_train.yaml").read_text())
    if generation == "v1":
        from lerobot.datasets.v30.convert_dataset_v21_to_v30 import convert_dataset
        from scripts.merge_lerobot_v21 import merge_datasets
        from scripts.prepare_pbench_sim_v2 import validate_sources

        if args.prepared_dataset is None:
            raise ValueError("v1 requires --prepared-dataset (new merged v3 directory)")
        prepared = args.prepared_dataset.resolve()
        if prepared.exists():
            raise FileExistsError(prepared)
        validate_sources(sources, fps=30)
        with (
            (out / "preparation.log").open("w") as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            merge_datasets([str(p) for p in sources], str(prepared), default_fps=30)
            convert_dataset(
                repo_id=prepared.name, root=prepared.parent, push_to_hub=False
            )
        # Real-robot pbenchv1_2 recipe: arm actions are deltas against the request-time
        # state; the gripper stays absolute (FeatureTransform forbids subtracting it).
        for entry in robot["actions"]:
            if "action.arm.position" in entry:
                entry["action.arm.position"]["subtract_state"] = True
        if compute_chunk_delta_stats(sources, norm) != total:
            raise ValueError("Statistics frame count mismatch")
        config["data"]["train_path"] = str(prepared)
    else:
        robot["norm_stats"] = str(norm)
        listing = out / "datasets.txt"
        listing.write_text("".join(f"so101_train {p}\n" for p in sources))
        config["data"]["train_path"] = str(listing)
        if compute_delta_stats(sources, norm) != total:
            raise ValueError("Statistics frame count mismatch")
    robot_path = robot_root / "so101_train.yaml"
    robot_path.write_text(yaml.safe_dump(robot, sort_keys=False))
    config["model"].update(
        model_path=str(args.model_path.resolve()),
        tokenizer_path=str(args.tokenizer_path.resolve()),
    )
    config["data"].update(norm_stats_file=str(norm), robot_config_root=str(robot_root))
    config["train"]["output_dir"] = str(out)
    # Enabling resume is safe only within this new data-specific run.
    config["train"]["enable_resume"] = True
    (out / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    contract = {
        "schema": "so101-lingbot-sim-v1",
        "generation": generation,
        "robot_type": "sim_so101",
        "fps": 30,
        "units": "radian",
        "action_key": "pos_action",
        "state_key": "observation.pos_state",
        "robot_profile": "so101_train",
        "chunk_size": 50,
        "norm_stats": str(norm),
        "robot_config": str(robot_path),
        "norm_stats_sha256": hashlib.sha256(norm.read_bytes()).hexdigest(),
        "robot_config_sha256": hashlib.sha256(robot_path.read_bytes()).hexdigest(),
        "dataset_info_sha256": {
            p.name: hashlib.sha256((p / "meta/info.json").read_bytes()).hexdigest()
            for p in sources
        },
        "training_data": {
            "task": "so101_train",
            "data_mix": "so101_train",
            "datasets": [
                {
                    "name": p.name,
                    "weight": i["total_frames"] / total,
                    "robot_type": "sim_so101",
                }
                for p, i in zip(sources, infos)
            ],
        },
    }
    (out / "so101_sim_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    print(f"Prepared: {out / 'train.yaml'}", flush=True)


if __name__ == "__main__":
    main()
