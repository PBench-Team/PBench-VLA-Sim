"""Merge completed single-task LeRobot v2.1 shards into one dataset."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from tasks.common.recorder import VIDEO_KEYS, validate_episode_files
from tasks.desk01_v2.collection.metrics import (
    reliability_status,
    summarize_timings,
    timing_rows_from_trials,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _counter_sum(
    manifests: list[dict[str, Any]],
    key: str,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for manifest in manifests:
        counts.update(manifest.get(key, {}))
    return dict(sorted(counts.items()))


def _sum(manifests: list[dict[str, Any]], key: str) -> int:
    return sum(int(manifest.get(key, 0)) for manifest in manifests)


def _same_value(
    manifests: list[dict[str, Any]],
    key: str,
    default: Any = None,
) -> Any:
    values = [manifest.get(key, default) for manifest in manifests]
    if any(value != values[0] for value in values[1:]):
        raise ValueError(f"shards disagree on manifest field {key!r}")
    return values[0]


def _required_same_value(
    manifests: list[dict[str, Any]],
    key: str,
) -> Any:
    if any(key not in manifest for manifest in manifests):
        raise ValueError(f"missing required manifest field {key!r}")
    return _same_value(manifests, key)


def _replace_integer_column(
    table: pa.Table,
    name: str,
    values: list[int],
) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise ValueError(f"missing parquet column {name!r}")
    field = table.schema.field(index)
    return table.set_column(
        index,
        field,
        pa.array(values, type=field.type),
    )


def _update_episode_stats(
    entry: dict[str, Any],
    *,
    episode_index: int,
    global_frame_offset: int,
) -> dict[str, Any]:
    entry = json.loads(json.dumps(entry))
    entry["episode_index"] = episode_index
    episode_stats = entry["stats"]["episode_index"]
    episode_stats["mean"] = [float(episode_index)]
    episode_stats["std"] = [0.0]
    episode_stats["min"] = [float(episode_index)]
    episode_stats["max"] = [float(episode_index)]

    index_stats = entry["stats"]["index"]
    old_start = float(index_stats["min"][0])
    delta = float(global_frame_offset) - old_start
    for key in ("mean", "min", "max"):
        index_stats[key] = [float(index_stats[key][0]) + delta]
    return entry


def _episode_paths(
    root: Path,
    episode_index: int,
) -> tuple[Path, dict[str, Path], Path]:
    name = f"episode_{episode_index:06d}"
    parquet = root / "data" / "chunk-000" / f"{name}.parquet"
    videos = {
        key: root / "videos" / "chunk-000" / key / f"{name}.mp4" for key in VIDEO_KEYS
    }
    trace = root / "meta" / "expert_traces" / f"{name}.json"
    return parquet, videos, trace


def _validate_shards(
    shards: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifests = []
    infos = []
    for shard in shards:
        manifest = _read_json(shard / "meta" / "collection_manifest.json")
        info = _read_json(shard / "meta" / "info.json")
        completed = int(manifest["successful_episodes"])
        if completed != int(manifest["requested_episodes"]):
            raise ValueError(f"incomplete shard {shard}: {completed} episodes")
        if completed != int(info["total_episodes"]):
            raise ValueError(f"metadata count mismatch in {shard}")
        manifests.append(manifest)
        infos.append(info)
    for key in (
        "schema",
        "task",
        "scene_catalog_sha256",
        "video_keys",
        "requested_scene_tasks",
    ):
        _required_same_value(manifests, key)
    _same_value(manifests, "object_order", "left_to_right")
    _required_same_value(manifests, "action_hold_control_ticks")
    for key in ("codebase_version", "robot_type", "fps", "features", "units"):
        values = [info[key] for info in infos]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"shards disagree on info field {key!r}")
    task_rows = [_read_jsonl(shard / "meta" / "tasks.jsonl") for shard in shards]
    if any(rows != task_rows[0] for rows in task_rows[1:]):
        raise ValueError("shards disagree on task metadata")
    return manifests, infos


def _aggregate_manifest(
    shards: list[Path],
    manifests: list[dict[str, Any]],
    selected_episodes: list[dict[str, Any]],
    trial_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    attempts = _sum(manifests, "attempts")
    physics = _sum(manifests, "physics_passes")
    planning = _sum(manifests, "planning_successes")
    dynamic = _sum(manifests, "executed_rollouts")
    dynamic_successes = _sum(manifests, "successful_dynamic_rollouts")
    prepared = _sum(manifests, "prepared_executions")
    top1 = _sum(manifests, "top1_successes")
    success_at_2 = _sum(manifests, "success_at_2")
    successes = _sum(manifests, "successful_episodes")
    policy_successes = _sum(manifests, "rollout_successes")
    target = float(_same_value(manifests, "target_expert_success_rate"))
    minimum_samples = int(_same_value(manifests, "minimum_reliability_samples"))
    expert_success_rate = success_at_2 / prepared if prepared else 0.0
    reliability_target_met, reliability_warning = reliability_status(
        success_at_2,
        prepared,
        target=target,
        minimum_samples=minimum_samples,
    )
    collection_wall_time_s = max(
        (float(item.get("collection_wall_time_s", 0.0)) for item in manifests),
        default=0.0,
    )
    return {
        "schema": _same_value(manifests, "schema"),
        "task": _same_value(manifests, "task"),
        "scene_catalog_sha256": _same_value(manifests, "scene_catalog_sha256"),
        "video_keys": _same_value(manifests, "video_keys"),
        "requested_episodes": _sum(manifests, "requested_episodes"),
        "successful_episodes": successes,
        "attempts": attempts,
        "initialization_candidates": attempts,
        "sampling_pose_proposals": _sum(
            manifests,
            "sampling_pose_proposals",
        ),
        "sampling_rejection_counts": _counter_sum(
            manifests,
            "sampling_rejection_counts",
        ),
        "requested_scene_tasks": _same_value(
            manifests,
            "requested_scene_tasks",
        ),
        "physics_passes": physics,
        "physics_pass_rate": physics / attempts if attempts else 0.0,
        "planning_successes": planning,
        "task_aware_initialization_passes": planning,
        "task_aware_initialization_pass_rate": (
            planning / attempts if attempts else 0.0
        ),
        "planning_success_rate_given_physics": (planning / physics if physics else 0.0),
        "executed_rollouts": dynamic,
        "successful_dynamic_rollouts": dynamic_successes,
        "dynamic_rollout_success_rate": (
            dynamic_successes / dynamic if dynamic else 0.0
        ),
        "prepared_executions": prepared,
        "top1_successes": top1,
        "top1_success_rate": top1 / prepared if prepared else 0.0,
        "success_at_2": success_at_2,
        "success_at_2_rate": (success_at_2 / prepared if prepared else 0.0),
        "rollout_successes": policy_successes,
        "success_at_k": policy_successes,
        "success_at_k_rate": (policy_successes / prepared if prepared else 0.0),
        "expert_success_rate": expert_success_rate,
        "reliability_successes": success_at_2,
        "reliability_attempts": prepared,
        "reliability_rate": expert_success_rate,
        "end_to_end_success_rate": (successes / attempts if attempts else 0.0),
        "outcome_counts": _counter_sum(manifests, "outcome_counts"),
        "sampling_mode_counts": _counter_sum(
            manifests,
            "sampling_mode_counts",
        ),
        "planned_sampling_mode_counts": _counter_sum(
            manifests,
            "planned_sampling_mode_counts",
        ),
        "selected_sampling_mode_counts": _counter_sum(
            manifests,
            "selected_sampling_mode_counts",
        ),
        "first_success_rank_counts": _counter_sum(
            manifests,
            "first_success_rank_counts",
        ),
        "recording_mode": _same_value(manifests, "recording_mode"),
        "observation_action_alignment": _same_value(
            manifests,
            "observation_action_alignment",
        ),
        "action_hold_control_ticks": _required_same_value(
            manifests,
            "action_hold_control_ticks",
        ),
        "eef_rotation_continuity": _same_value(
            manifests,
            "eef_rotation_continuity",
        ),
        "recording_materializations": _sum(
            manifests,
            "recording_materializations",
        ),
        "recording_materialization_failures": _sum(
            manifests,
            "recording_materialization_failures",
        ),
        "max_grasp_attempts": _same_value(
            manifests,
            "max_grasp_attempts",
        ),
        "target_expert_success_rate": target,
        "minimum_reliability_samples": minimum_samples,
        "reliability_target_met": reliability_target_met,
        "reliability_warning": reliability_warning,
        "sampling_mode": _same_value(manifests, "sampling_mode"),
        "cuboid_upright_probability": _required_same_value(
            manifests,
            "cuboid_upright_probability",
        ),
        "object_order": _same_value(manifests, "object_order", "left_to_right"),
        "layout_ids": sorted({str(row["layout_id"]) for row in selected_episodes}),
        "layout_id_counts": dict(
            sorted(Counter(str(row["layout_id"]) for row in selected_episodes).items())
        ),
        "inter_object_transition": _same_value(
            manifests,
            "inter_object_transition",
            "continuous",
        ),
        "num_shards": len(shards),
        "planning_work_totals": _counter_sum(
            manifests,
            "planning_work_totals",
        ),
        "timing_summary": summarize_timings(timing_rows_from_trials(trial_rows)),
        "collection_wall_time_s": collection_wall_time_s,
        "seconds_per_saved_episode": (
            collection_wall_time_s / successes if successes else None
        ),
        "episodes_per_hour": (
            successes * 3600.0 / collection_wall_time_s
            if collection_wall_time_s > 0.0
            else 0.0
        ),
        "funnel": {
            "initialization_candidates": attempts,
            "physics_passes": physics,
            "planning_successes": planning,
            "prepared_executions": prepared,
            "success_at_2": success_at_2,
            "saved_episodes": successes,
        },
        "selected_episodes": selected_episodes,
        "source_shards": [str(shard) for shard in shards],
    }


def merge_shards(
    shards: list[Path],
    output_dir: Path,
    *,
    expected_episodes: int | None = None,
) -> dict[str, Any]:
    if len(shards) < 2:
        raise ValueError("at least two shards are required")
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    manifests, infos = _validate_shards(shards)
    total_episodes = _sum(manifests, "successful_episodes")
    if expected_episodes is not None and total_episodes != expected_episodes:
        raise ValueError(
            f"expected {expected_episodes} episodes, found {total_episodes}"
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            dir=output_dir.parent,
        )
    )
    try:
        data_dir = temporary / "data" / "chunk-000"
        video_root = temporary / "videos" / "chunk-000"
        meta_dir = temporary / "meta"
        trace_dir = meta_dir / "expert_traces"
        data_dir.mkdir(parents=True)
        trace_dir.mkdir(parents=True)
        for key in (*VIDEO_KEYS, "preview"):
            (video_root / key).mkdir(parents=True)

        episode_rows: list[dict[str, Any]] = []
        stats_rows: list[dict[str, Any]] = []
        checksum_rows: list[dict[str, Any]] = []
        trial_rows: list[dict[str, Any]] = []
        selected_rows: list[dict[str, Any]] = []
        global_episode = 0
        global_frame = 0
        global_attempt = 0

        for shard_index, (shard, manifest) in enumerate(
            zip(shards, manifests, strict=True)
        ):
            episodes = _read_jsonl(shard / "meta" / "episodes.jsonl")
            stats = _read_jsonl(shard / "meta" / "episodes_stats.jsonl")
            checksums = _read_jsonl(shard / "meta" / "video_checksums.jsonl")
            if not len(episodes) == len(stats) == len(checksums):
                raise ValueError(f"episode metadata mismatch in {shard}")
            if len(episodes) != int(manifest["successful_episodes"]):
                raise ValueError(f"episode count mismatch in {shard}")
            episode_map: dict[int, int] = {}
            attempt_map: dict[int, int] = {}
            for local_episode, (episode, stat, checksum) in enumerate(
                zip(episodes, stats, checksums, strict=True)
            ):
                if int(episode["episode_index"]) != local_episode:
                    raise ValueError(f"non-contiguous episodes in {shard}")
                source_parquet, source_videos, source_trace = _episode_paths(
                    shard,
                    local_episode,
                )
                table = pq.read_table(source_parquet)
                frame_count = table.num_rows
                table = _replace_integer_column(
                    table,
                    "episode_index",
                    [global_episode] * frame_count,
                )
                table = _replace_integer_column(
                    table,
                    "index",
                    list(range(global_frame, global_frame + frame_count)),
                )
                target_name = f"episode_{global_episode:06d}"
                pq.write_table(table, data_dir / f"{target_name}.parquet")
                copied_checksums = {}
                for key, source in source_videos.items():
                    target = video_root / key / f"{target_name}.mp4"
                    shutil.copy2(source, target)
                    copied_checksums[key] = hashlib.sha256(
                        target.read_bytes()
                    ).hexdigest()
                    if copied_checksums[key] != checksum["sha256"][key]:
                        raise ValueError(f"video checksum mismatch: {source}")
                source_preview = (
                    shard
                    / "videos"
                    / "chunk-000"
                    / "preview"
                    / f"episode_{local_episode:06d}.mp4"
                )
                if source_preview.exists():
                    target_preview = (
                        video_root / "preview" / f"{target_name}.mp4"
                    )
                    shutil.copy2(source_preview, target_preview)
                    copied_checksums["preview"] = hashlib.sha256(
                        target_preview.read_bytes()
                    ).hexdigest()
                    if copied_checksums["preview"] != checksum["sha256"].get(
                        "preview"
                    ):
                        raise ValueError(
                            f"video checksum mismatch: {source_preview}"
                        )
                elif "preview" in checksum["sha256"]:
                    raise ValueError(f"missing preview video: {source_preview}")
                shutil.copy2(source_trace, trace_dir / f"{target_name}.json")
                validate_episode_files(
                    temporary,
                    global_episode,
                    frame_count,
                    copied_checksums,
                )

                episode_map[local_episode] = global_episode
                episode_rows.append(
                    {
                        **episode,
                        "episode_index": global_episode,
                        "length": frame_count,
                    }
                )
                stats_rows.append(
                    _update_episode_stats(
                        stat,
                        episode_index=global_episode,
                        global_frame_offset=global_frame,
                    )
                )
                checksum_rows.append(
                    {
                        "episode_index": global_episode,
                        "sha256": copied_checksums,
                    }
                )
                global_episode += 1
                global_frame += frame_count

            shard_trials = _read_jsonl(shard / "meta" / "trials.jsonl")
            if len(shard_trials) != int(manifest["attempts"]):
                raise ValueError(f"trial count mismatch in {shard}")
            for row in shard_trials:
                old_attempt = int(row["attempt_index"])
                global_attempt += 1
                row["shard_index"] = shard_index
                row["shard_attempt_index"] = old_attempt
                row["attempt_index"] = global_attempt
                attempt_map[old_attempt] = global_attempt
                if row["episode_index"] is not None:
                    row["episode_index"] = episode_map[int(row["episode_index"])]
                trial_rows.append(row)
            for row in manifest["selected_episodes"]:
                if not isinstance(row.get("layout_id"), str) or not row["layout_id"]:
                    raise ValueError(
                        f"selected episode is missing layout_id in {shard}"
                    )
                selected_rows.append(
                    {
                        **row,
                        "episode_index": episode_map[int(row["episode_index"])],
                        "attempt_index": attempt_map[int(row["attempt_index"])],
                        "shard_index": shard_index,
                    }
                )

        if global_episode != total_episodes:
            raise ValueError("merged episode count does not match manifests")
        if global_attempt != _sum(manifests, "attempts"):
            raise ValueError("merged trial count does not match manifests")
        info = json.loads(json.dumps(infos[0]))
        info["total_episodes"] = global_episode
        info["total_frames"] = global_frame
        info["total_videos"] = global_episode * len(VIDEO_KEYS)
        info["splits"] = {"train": f"0:{global_episode}"}
        (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        shutil.copy2(shards[0] / "meta" / "tasks.jsonl", meta_dir)
        shutil.copy2(shards[0] / "meta" / "modality.json", meta_dir)
        _write_jsonl(meta_dir / "episodes.jsonl", episode_rows)
        _write_jsonl(meta_dir / "episodes_stats.jsonl", stats_rows)
        _write_jsonl(meta_dir / "video_checksums.jsonl", checksum_rows)
        _write_jsonl(meta_dir / "trials.jsonl", trial_rows)
        manifest = _aggregate_manifest(
            shards,
            manifests,
            selected_rows,
            trial_rows,
        )
        (meta_dir / "collection_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        )
        temporary.rename(output_dir)
        return manifest
    except Exception:
        shutil.rmtree(temporary)
        raise


__all__ = ["merge_shards"]
