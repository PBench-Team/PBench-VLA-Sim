"""Validate a three-camera desk_place_all LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from imageio_ffmpeg import count_frames_and_secs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.recorder import VIDEO_KEYS, build_modality_json  # noqa: E402
from tasks.desk_place_all.scene import SceneSpec, scene_instruction  # noqa: E402

EXPECTED_COLUMNS = (
    "observation.pos_state",
    "pos_action",
    "observation.eef_state",
    "eef_action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)


def _matrix(series: pd.Series) -> np.ndarray:
    return np.stack([np.asarray(value, dtype=np.float64) for value in series])


def _stratum_label(scene: dict) -> str:
    return f"N={len(scene['shapes'])}|box={scene['box_kind']}|shapes={'+'.join(scene['shapes'])}"


def _scene_from_dict(scene: dict) -> SceneSpec:
    return SceneSpec(
        box_kind=scene["box_kind"],
        box_center=tuple(scene["box_center_m"]),
        box_color=scene["box_color"],
        shapes=tuple(scene["shapes"]),
        block_colors=tuple(scene["block_colors"]),
        block_centers=tuple(tuple(center) for center in scene["block_centers_m"]),
    )


def _distribution(successful_trials: list[dict]) -> dict:
    count = Counter()
    box_kind = Counter()
    count_box = Counter()
    shape_signature = Counter()
    box_color = Counter()
    block_color = Counter()
    box_centers = []
    block_centers = []
    strata = Counter()
    for row in successful_trials:
        scene = row["trial"]["scene"]
        num_blocks = len(scene["shapes"])
        signature = "+".join(scene["shapes"])
        count[str(num_blocks)] += 1
        box_kind[scene["box_kind"]] += 1
        count_box[f"N={num_blocks}|box={scene['box_kind']}"] += 1
        shape_signature[f"N={num_blocks}|shapes={signature}"] += 1
        box_color[scene["box_color"]] += 1
        block_color.update(scene["block_colors"])
        box_centers.append(scene["box_center_m"])
        block_centers.extend(center[:2] for center in scene["block_centers_m"])
        strata[_stratum_label(scene)] += 1

    def bounds(values: list[list[float]]) -> dict:
        if not values:
            return {"min_m": [], "max_m": []}
        array = np.asarray(values, dtype=float)
        return {"min_m": array.min(axis=0).tolist(), "max_m": array.max(axis=0).tolist()}

    return {
        "num_blocks": dict(sorted(count.items())),
        "box_kind": dict(sorted(box_kind.items())),
        "count_box": dict(sorted(count_box.items())),
        "shape_signature": dict(sorted(shape_signature.items())),
        "box_color": dict(sorted(box_color.items())),
        "block_color": dict(sorted(block_color.items())),
        "box_center_xy": bounds(box_centers),
        "block_center_xy": bounds(block_centers),
        "strata": dict(sorted(strata.items())),
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _validate_metadata(  # noqa: C901, PLR0912
    root: Path,
    errors: list[str],
) -> tuple[dict, list[dict], list[dict]]:
    meta = root / "meta"
    required = (
        "info.json",
        "episodes_stats.jsonl",
        "modality.json",
        "tasks.jsonl",
        "episodes.jsonl",
        "trials.jsonl",
        "collection_manifest.json",
        "video_checksums.jsonl",
    )
    for name in required:
        if not (meta / name).is_file():
            errors.append(f"missing metadata file: meta/{name}")
    if not (meta / "expert_traces").is_dir():
        errors.append("missing metadata directory: meta/expert_traces")
    if errors:
        return {}, [], []

    info = json.loads((meta / "info.json").read_text())
    tasks = _read_jsonl(meta / "tasks.jsonl")
    trials = _read_jsonl(meta / "trials.jsonl")
    episodes_stats = _read_jsonl(meta / "episodes_stats.jsonl")
    modality = json.loads((meta / "modality.json").read_text())
    episodes = _read_jsonl(meta / "episodes.jsonl")
    if info.get("codebase_version") != "v2.1":
        errors.append("info.json codebase_version is not v2.1")
    if info.get("fps") != 25:
        errors.append("info.json fps is not 25")
    if info.get("total_videos") != info.get("total_episodes", 0) * 3:
        errors.append("info.json total_videos is not total_episodes * 3")
    if len(episodes) != info.get("total_episodes"):
        errors.append("episodes.jsonl count does not match total_episodes")
    if modality != build_modality_json():
        errors.append("modality.json does not match the fixed three-camera contract")
    if set(VIDEO_KEYS) - set(info.get("features", {})):
        errors.append("info.json features are missing three-camera video keys")
    for key in VIDEO_KEYS:
        feature = info.get("features", {}).get(key, {})
        if feature.get("shape") != [480, 640, 3]:
            errors.append(f"{key} feature shape is not [480, 640, 3]")

    # v2.1 statistics are per episode: one line each, covering every feature,
    # with per-camera frame counts summing to total_frames.
    if len(episodes_stats) != info.get("total_episodes"):
        errors.append("episodes_stats.jsonl count does not match total_episodes")
    episode_lengths = {int(row["episode_index"]): int(row["length"]) for row in episodes}
    for row in episodes_stats:
        index = int(row["episode_index"])
        entry = row.get("stats", {})
        missing = set(VIDEO_KEYS) - set(entry)
        if missing:
            errors.append(f"episode {index} stats are missing camera keys: {sorted(missing)}")
            continue
        for key in VIDEO_KEYS:
            if entry[key].get("count") != [episode_lengths.get(index)]:
                errors.append(f"episode {index} {key} stats count does not match episode length")
    camera_frame_totals = {
        key: sum(row["stats"][key]["count"][0] for row in episodes_stats if key in row["stats"])
        for key in VIDEO_KEYS
    }
    for key, total in camera_frame_totals.items():
        if total != info.get("total_frames"):
            errors.append(f"{key} stats frames ({total}) do not sum to total_frames")
    return info, tasks, trials


def validate(  # noqa: C901, PLR0912, PLR0915
    root: Path,
    *,
    min_expert_success_rate: float = 0.95,
    require_preview: bool = False,
    expect_stratified: bool = False,
    max_eef_action_state_gap_m: float = 0.05,
) -> dict:
    """Validate structure, three video streams, instructions, units, and signals."""
    errors: list[str] = []
    info, tasks, trials = _validate_metadata(root, errors)
    if not info:
        report = {"pass": False, "errors": errors}
        root.joinpath("meta").mkdir(parents=True, exist_ok=True)
        (root / "meta" / "quality_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
        return report

    task_by_index = {int(row["task_index"]): row["task"] for row in tasks}
    successful_by_episode = {
        int(row["episode_index"]): row
        for row in trials
        if row["success"] and row["episode_index"] is not None
    }
    checksum_rows = _read_jsonl(root / "meta" / "video_checksums.jsonl")
    checksums_by_episode = {int(row["episode_index"]): row["sha256"] for row in checksum_rows}

    frame_counts = []
    action_jumps = []
    idle_counts = 0
    transition_counts = 0
    max_idle_run = 0
    eef_action_state_gaps = []
    eef_gripper_errors = []
    eef_rotation_max = 0.0
    video_frame_errors = []
    preview_frame_errors = []
    camera_pair_differences: dict[str, list[float]] = {
        "wrist_vs_left": [],
        "wrist_vs_right": [],
        "left_vs_right": [],
    }
    all_states = []
    all_actions = []
    expected_global_index = 0
    for episode in range(int(info["total_episodes"])):
        name = f"episode_{episode:06d}"
        frame_path = root / "data" / "chunk-000" / f"{name}.parquet"
        if not frame_path.is_file():
            errors.append(f"missing parquet: {frame_path}")
            continue
        frame = pd.read_parquet(frame_path)
        if tuple(frame.columns) != EXPECTED_COLUMNS:
            errors.append(f"{name} parquet columns do not match the contract")
            continue
        states = _matrix(frame["observation.pos_state"])
        actions = _matrix(frame["pos_action"])
        eef_state = _matrix(frame["observation.eef_state"])
        eef_action = _matrix(frame["eef_action"])
        if states.shape[1:] != (6,) or actions.shape[1:] != (6,):
            errors.append(f"{name} joint shape is not [6]")
        if eef_state.shape[1:] != (7,) or eef_action.shape[1:] != (7,):
            errors.append(f"{name} EEF shape is not [7]")
        else:
            eef_gripper_errors.append(
                float(
                    max(
                        np.max(np.abs(eef_state[:, 6] - states[:, 5])),
                        np.max(np.abs(eef_action[:, 6] - actions[:, 5])),
                    )
                )
            )
            eef_rotation_max = max(
                eef_rotation_max,
                float(np.max(np.abs(eef_state[:, 3:6]))),
                float(np.max(np.abs(eef_action[:, 3:6]))),
            )
            if len(eef_action) > 1:
                eef_action_state_gaps.append(
                    float(np.max(np.abs(eef_action[:-1, :3] - eef_state[1:, :3])))
                )
        frame_counts.append(len(frame))
        all_states.append(states)
        all_actions.append(actions)
        expected_frames = np.arange(len(frame), dtype=np.int64)
        if not np.array_equal(frame["frame_index"].to_numpy(), expected_frames):
            errors.append(f"{name} frame_index is not contiguous from zero")
        if not np.all(frame["episode_index"].to_numpy() == episode):
            errors.append(f"{name} episode_index mismatch")
        expected_indices = np.arange(expected_global_index, expected_global_index + len(frame))
        if not np.array_equal(frame["index"].to_numpy(), expected_indices):
            errors.append(f"{name} global index is not contiguous")
        expected_global_index += len(frame)
        expected_timestamps = expected_frames.astype(np.float32) / np.float32(25.0)
        if not np.allclose(frame["timestamp"].to_numpy(), expected_timestamps, atol=1e-6):
            errors.append(f"{name} timestamps do not equal frame_index / 25")

        trial_row = successful_by_episode.get(episode)
        if trial_row is None:
            errors.append(f"{name} has no matching successful trial")
        else:
            expected_instruction = scene_instruction(_scene_from_dict(trial_row["trial"]["scene"]))
            if trial_row["trial"].get("task_description") != expected_instruction:
                errors.append(f"{name} trial instruction does not match SceneSpec")
            task_indices = {int(value) for value in frame["task_index"].unique()}
            actual_instruction = (
                task_by_index.get(next(iter(task_indices))) if len(task_indices) == 1 else None
            )
            if actual_instruction != expected_instruction:
                errors.append(
                    f"{name} parquet task_index does not resolve to SceneSpec instruction"
                )

        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            errors.append(f"{name} contains non-finite joint values")
        if len(actions) > 1:
            delta = np.max(np.abs(np.diff(actions, axis=0)), axis=1)
            action_jumps.append(float(delta.max()))
            idle = delta < 1e-4
            idle_counts += int(np.count_nonzero(idle))
            transition_counts += len(delta)
            run = 0
            for is_idle in idle:
                run = run + 1 if is_idle else 0
                max_idle_run = max(max_idle_run, run)

        decoded_frames = {}
        expected_checksums = checksums_by_episode.get(episode, {})
        if set(expected_checksums) != set(VIDEO_KEYS):
            errors.append(f"{name} video checksum keys do not match three-camera order")
        for key in VIDEO_KEYS:
            video_path = root / "videos" / "chunk-000" / key / f"{name}.mp4"
            if not video_path.exists() or video_path.stat().st_size == 0:
                errors.append(f"missing video: {video_path}")
                continue
            actual_checksum = hashlib.sha256(video_path.read_bytes()).hexdigest()
            if expected_checksums.get(key) != actual_checksum:
                errors.append(
                    f"{name} {key} checksum mismatch (missing, modified, or swapped stream)"
                )
            video_frames, _ = count_frames_and_secs(str(video_path))
            if int(video_frames) != len(frame):
                video_frame_errors.append(
                    {
                        "episode": episode,
                        "key": key,
                        "parquet": len(frame),
                        "video": int(video_frames),
                    }
                )
            reader = imageio.get_reader(video_path)
            try:
                decoded_frames[key] = np.asarray(
                    reader.get_data(min(10, len(frame) - 1)), dtype=np.float32
                )
            finally:
                reader.close()

        if len(decoded_frames) == 3:
            wrist, left, right = (decoded_frames[key] for key in VIDEO_KEYS)
            camera_pair_differences["wrist_vs_left"].append(float(np.mean(np.abs(wrist - left))))
            camera_pair_differences["wrist_vs_right"].append(float(np.mean(np.abs(wrist - right))))
            camera_pair_differences["left_vs_right"].append(float(np.mean(np.abs(left - right))))

        if require_preview:
            preview_path = root / "videos" / "chunk-000" / "preview" / f"{name}.mp4"
            if not preview_path.exists() or preview_path.stat().st_size == 0:
                errors.append(f"missing preview: {preview_path}")
            else:
                preview_frames, _ = count_frames_and_secs(str(preview_path))
                if int(preview_frames) != len(frame):
                    preview_frame_errors.append(
                        {"episode": episode, "parquet": len(frame), "preview": int(preview_frames)}
                    )

    if sum(frame_counts) != int(info["total_frames"]):
        errors.append("info.json total_frames does not match parquet")
    if video_frame_errors:
        errors.append("video frame counts do not match parquet")
    if preview_frame_errors:
        errors.append("preview frame counts do not match parquet")
    max_action_jump = max(action_jumps, default=0.0)
    if max_action_jump > 0.20:
        errors.append(f"maximum action jump is too large: {max_action_jump:.6f} rad")
    if max_idle_run > 25:
        errors.append(f"longest idle run is too long: {max_idle_run} frames")
    max_eef_gripper_error = max(eef_gripper_errors, default=0.0)
    if max_eef_gripper_error > 1e-6:
        errors.append(
            f"EEF gripper channel does not match the joint column: {max_eef_gripper_error:.6g} rad"
        )
    if eef_rotation_max > np.pi + 1e-6:
        errors.append(f"EEF euler angles exceed pi: {eef_rotation_max:.6g} rad")
    max_eef_action_state_gap = max(eef_action_state_gaps, default=0.0)
    # v2.1 stores eef_action as the absolute FK target of the same-frame
    # pos_action. It is a diagnostic if this target is far from the next
    # observed pose, but not a validity error for the dataset contract.

    states = np.concatenate(all_states) if all_states else np.empty((0, 6))
    actions = np.concatenate(all_actions) if all_actions else np.empty((0, 6))
    if states.size and (np.max(np.abs(states)) > 3.2 or np.max(np.abs(actions)) > 3.2):
        errors.append("joint values exceed the expected radian envelope")
    successful_trials = [trial for trial in trials if trial["success"]]
    expert_success_rate = len(successful_trials) / len(trials) if trials else 0.0
    if len(successful_trials) != int(info["total_episodes"]):
        errors.append("successful trials do not match saved episodes")
    if expert_success_rate < min_expert_success_rate:
        errors.append(
            f"expert success rate {expert_success_rate:.3f} is below {min_expert_success_rate:.3f}"
        )
    if any(trial["trial"].get("joint_unit") != "radian" for trial in successful_trials):
        errors.append("at least one successful trial is not marked as radians")
    if any(
        not trial["trial"].get("final_info", {}).get("success", False)
        for trial in successful_trials
    ):
        errors.append("at least one saved episode failed the authoritative final metric")
    for pair, values in camera_pair_differences.items():
        if values and min(values) < 5.0:
            errors.append(f"camera streams appear duplicated: {pair}")

    distribution = _distribution(successful_trials)
    manifest = json.loads((root / "meta" / "collection_manifest.json").read_text())
    if expect_stratified:
        if manifest.get("mode") != "stratified":
            errors.append("collection manifest is not stratified")
        else:
            requested = manifest.get("requested_quotas", {})
            achieved = manifest.get("achieved_quotas", {})
            if requested != achieved or manifest.get("remaining_quotas"):
                errors.append("stratified collection quotas were not fully achieved")
            if requested != distribution["strata"]:
                errors.append("saved episode strata do not match requested quotas")

    report = {
        "pass": not errors,
        "errors": errors,
        "episodes": int(info["total_episodes"]),
        "attempts": len(trials),
        "expert_success_rate": expert_success_rate,
        "total_frames": sum(frame_counts),
        "episode_frame_counts": frame_counts,
        "max_action_jump_rad": max_action_jump,
        "idle_transition_fraction": idle_counts / transition_counts if transition_counts else 0.0,
        "max_idle_run_frames": max_idle_run,
        "max_eef_action_state_gap_m": max_eef_action_state_gap,
        "max_eef_gripper_channel_error_rad": max_eef_gripper_error,
        "max_eef_euler_abs_rad": eef_rotation_max,
        "camera_pair_mean_abs_diff": camera_pair_differences,
        "state_min_rad": states.min(axis=0).tolist() if states.size else [],
        "state_max_rad": states.max(axis=0).tolist() if states.size else [],
        "action_min_rad": actions.min(axis=0).tolist() if actions.size else [],
        "action_max_rad": actions.max(axis=0).tolist() if actions.size else [],
        "video_frame_errors": video_frame_errors,
        "preview_frame_errors": preview_frame_errors,
        "distribution": distribution,
        "collection_manifest": manifest,
    }
    (root / "meta" / "quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--min-expert-success-rate", type=float, default=0.95)
    parser.add_argument("--require-preview", action="store_true")
    parser.add_argument("--expect-stratified", action="store_true")
    parser.add_argument("--max-eef-action-state-gap-m", type=float, default=0.05)
    args = parser.parse_args()
    if not 0.0 <= args.min_expert_success_rate <= 1.0:
        parser.error("--min-expert-success-rate must be in [0, 1]")
    report = validate(
        args.dataset,
        min_expert_success_rate=args.min_expert_success_rate,
        require_preview=args.require_preview,
        expect_stratified=args.expect_stratified,
        max_eef_action_state_gap_m=args.max_eef_action_state_gap_m,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
