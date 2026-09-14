"""Merge completed production shards into one LeRobot v2.1 dataset."""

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

from tasks.common.cadence import cadence_from_metadata
from tasks.common.recorder import VIDEO_KEYS, validate_episode_files
from tasks.tic_tac_toe.catalog import BLACK, WHITE, instruction_for
from tasks.tic_tac_toe.expert.collection import validate_collection_dataset
from tasks.tic_tac_toe.expert.config import COLLECTION_SCHEMA
from tasks.tic_tac_toe.layout import (
    SAMPLING_MODE,
    active_zone,
    scene_config,
    scene_config_sha256,
)
from tasks.tic_tac_toe.split import board_position, load_split_manifest, production_rows


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _replace_integer_column(table: pa.Table, name: str, values: list[int]) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise ValueError(f"missing parquet column {name!r}")
    field = table.schema.field(index)
    return table.set_column(index, field, pa.array(values, type=field.type))


def _set_constant_stats(stats: dict[str, Any], name: str, value: int) -> None:
    entry = stats[name]
    entry["mean"] = [float(value)]
    entry["std"] = [0.0]
    entry["min"] = [float(value)]
    entry["max"] = [float(value)]


def _update_stats(
    row: dict[str, Any],
    *,
    episode_index: int,
    task_index: int,
    global_frame_offset: int,
) -> dict[str, Any]:
    row = json.loads(json.dumps(row))
    row["episode_index"] = episode_index
    _set_constant_stats(row["stats"], "episode_index", episode_index)
    _set_constant_stats(row["stats"], "task_index", task_index)
    index_stats = row["stats"]["index"]
    delta = float(global_frame_offset) - float(index_stats["min"][0])
    for key in ("mean", "min", "max"):
        index_stats[key] = [float(index_stats[key][0]) + delta]
    return row


def _episode_paths(
    root: Path, episode_index: int
) -> tuple[Path, dict[str, Path], Path]:
    name = f"episode_{episode_index:06d}"
    return (
        root / "data" / "chunk-000" / f"{name}.parquet",
        {
            key: root / "videos" / "chunk-000" / key / f"{name}.mp4"
            for key in VIDEO_KEYS
        },
        root / "meta" / "expert_traces" / f"{name}.json",
    )


def _validate_shards(
    shards: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifests = []
    infos = []
    expected_num_shards = len(shards)
    split_hash = None
    source_hash = None
    cadence = None
    expected_scene_hash = scene_config_sha256()
    seen_shard_indices = set()
    expected_production = None
    for expected_shard_index, shard in enumerate(shards):
        manifest = _read_json(shard / "meta" / "collection_manifest.json")
        info = _read_json(shard / "meta" / "info.json")
        if manifest.get("schema") != COLLECTION_SCHEMA:
            raise ValueError(f"collection schema mismatch: {shard}")
        if manifest.get("selection") != "production":
            raise ValueError(f"non-production shard: {shard}")
        if "version" in manifest:
            raise ValueError(f"legacy versioned shard is not supported: {shard}")
        if manifest.get("sampling_mode") != SAMPLING_MODE:
            raise ValueError(f"shard sampling mode mismatch: {shard}")
        if manifest.get("scene_config_sha256") != expected_scene_hash:
            raise ValueError(f"shard scene configuration mismatch: {shard}")
        if manifest.get("scene_config") != scene_config():
            raise ValueError(f"shard scene configuration payload mismatch: {shard}")
        if not manifest.get("automatic_checks_passed"):
            raise ValueError(f"shard gate did not pass: {shard}")
        if manifest.get("saved_episodes") != manifest.get("scheduled_instances"):
            raise ValueError(f"incomplete shard: {shard}")
        if info.get("total_episodes") != manifest.get("saved_episodes"):
            raise ValueError(f"metadata count mismatch: {shard}")
        resolved_cadence = cadence_from_metadata(
            manifest,
            fallback_dataset_fps=int(info["fps"]),
        )
        shard_cadence = resolved_cadence.to_dict()
        manifest.update(shard_cadence)
        if resolved_cadence.dataset_fps != int(info["fps"]):
            raise ValueError(f"manifest and info fps disagree: {shard}")
        if cadence is None:
            cadence = shard_cadence
        elif shard_cadence != cadence:
            raise ValueError("shards use different collection cadences")
        if manifest.get("num_shards") != expected_num_shards:
            raise ValueError(f"num_shards mismatch: {shard}")
        shard_index = int(manifest["shard_index"])
        if shard_index != expected_shard_index:
            raise ValueError("shard paths must be passed in shard_index order")
        if shard_index in seen_shard_indices:
            raise ValueError(f"duplicate shard_index {shard_index}")
        seen_shard_indices.add(shard_index)
        if split_hash is None:
            split_hash = manifest["split_manifest_sha256"]
        elif manifest["split_manifest_sha256"] != split_hash:
            raise ValueError("shards use different split manifests")
        shard_source_hash = _read_json(shard / "meta" / "source_snapshot.json")[
            "snapshot_sha256"
        ]
        if source_hash is None:
            source_hash = shard_source_hash
        elif shard_source_hash != source_hash:
            raise ValueError("shards use different source snapshots")
        split_manifest = load_split_manifest(shard / "meta" / "split_manifest.json")
        if expected_production is None:
            expected_production = production_rows(split_manifest)
        for selected in manifest["selected_episodes"]:
            expected = expected_production[int(selected["selection_index"])]
            for field in (
                "state_id",
                "layout_seed",
                "symmetry_orbit_id",
                "bucket_id",
                "tactic",
                "optimal_cell",
            ):
                if selected[field] != expected[field]:
                    raise ValueError(
                        f"selection {selected['selection_index']} "
                        f"field {field} mismatch"
                    )
            expected_position = board_position(int(expected["layout_seed"]))
            if selected.get("board_position") != expected_position:
                raise ValueError(
                    f"selection {selected['selection_index']} "
                    "field board_position mismatch"
                )
        manifests.append(manifest)
        infos.append(info)
    if seen_shard_indices != set(range(expected_num_shards)):
        raise ValueError("shard indices are not contiguous")
    for key in ("codebase_version", "robot_type", "fps", "features", "units"):
        values = [info[key] for info in infos]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"shards disagree on info field {key!r}")
    return manifests, infos


def merge_shards(
    shards: list[Path],
    output_dir: Path,
    *,
    expected_episodes: int = 150,
) -> dict[str, Any]:
    if len(shards) < 2:
        raise ValueError("at least two shards are required")
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    manifests, infos = _validate_shards(shards)
    selected_sources = []
    for shard_slot, manifest in enumerate(manifests):
        for row in manifest["selected_episodes"]:
            selected_sources.append((int(row["selection_index"]), shard_slot, row))
    selected_sources.sort()
    if [item[0] for item in selected_sources] != list(range(expected_episodes)):
        raise ValueError("shards do not cover every production selection exactly once")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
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

        task_names = [
            instruction_for(side, cell)
            for side in (BLACK, WHITE)
            for cell in range(9)
        ]
        task_to_index = {task: index for index, task in enumerate(task_names)}
        shard_episode_metadata = []
        shard_stats = []
        shard_checksums = []
        for shard in shards:
            shard_episode_metadata.append(
                _read_jsonl(shard / "meta" / "episodes.jsonl")
            )
            shard_stats.append(_read_jsonl(shard / "meta" / "episodes_stats.jsonl"))
            shard_checksums.append(
                _read_jsonl(shard / "meta" / "video_checksums.jsonl")
            )

        episode_rows = []
        stats_rows = []
        checksum_rows = []
        selected_rows = []
        episode_map: dict[tuple[int, int], int] = {}
        global_frame = 0
        for global_episode, (_, shard_slot, selected) in enumerate(selected_sources):
            shard = shards[shard_slot]
            local_episode = int(selected["episode_index"])
            source_parquet, source_videos, source_trace = _episode_paths(
                shard, local_episode
            )
            table = pq.read_table(source_parquet)
            frame_count = table.num_rows
            task = shard_episode_metadata[shard_slot][local_episode]["tasks"][0]
            task_index = task_to_index[task]
            table = _replace_integer_column(
                table, "episode_index", [global_episode] * frame_count
            )
            table = _replace_integer_column(
                table, "index", list(range(global_frame, global_frame + frame_count))
            )
            table = _replace_integer_column(
                table, "task_index", [task_index] * frame_count
            )
            target_name = f"episode_{global_episode:06d}"
            pq.write_table(table, data_dir / f"{target_name}.parquet")
            hashes = {}
            expected_hashes = shard_checksums[shard_slot][local_episode]["sha256"]
            for key, source in source_videos.items():
                target = video_root / key / f"{target_name}.mp4"
                shutil.copy2(source, target)
                hashes[key] = hashlib.sha256(target.read_bytes()).hexdigest()
                if hashes[key] != expected_hashes[key]:
                    raise ValueError(f"video checksum mismatch: {source}")
            source_preview = (
                shard
                / "videos"
                / "chunk-000"
                / "preview"
                / f"episode_{local_episode:06d}.mp4"
            )
            if source_preview.exists():
                target_preview = video_root / "preview" / f"{target_name}.mp4"
                shutil.copy2(source_preview, target_preview)
                preview_hash = hashlib.sha256(target_preview.read_bytes()).hexdigest()
                expected_preview_hash = expected_hashes.get("preview")
                if expected_preview_hash is None:
                    raise ValueError(f"shard preview has no checksum: {source_preview}")
                if preview_hash != expected_preview_hash:
                    raise ValueError(f"preview checksum mismatch: {source_preview}")
                hashes["preview"] = preview_hash
            else:
                raise ValueError(f"shard episode has no preview: {source_preview}")
            shutil.copy2(source_trace, trace_dir / f"{target_name}.json")
            validate_episode_files(
                temporary,
                global_episode,
                frame_count,
                hashes,
            )
            episode_map[(shard_slot, local_episode)] = global_episode
            episode_rows.append(
                {
                    "episode_index": global_episode,
                    "tasks": [task],
                    "length": frame_count,
                }
            )
            stats_rows.append(
                _update_stats(
                    shard_stats[shard_slot][local_episode],
                    episode_index=global_episode,
                    task_index=task_index,
                    global_frame_offset=global_frame,
                )
            )
            checksum_rows.append({"episode_index": global_episode, "sha256": hashes})
            selected_rows.append(
                {**selected, "episode_index": global_episode, "shard_index": shard_slot}
            )
            global_frame += frame_count

        trial_sources = []
        for shard_slot, shard in enumerate(shards):
            for row in _read_jsonl(shard / "meta" / "trials.jsonl"):
                trial_sources.append(
                    (
                        int(row["trial"]["selection_index"]),
                        int(row["attempt_index"]),
                        shard_slot,
                        row,
                    )
                )
        trial_sources.sort()
        trial_rows = []
        attempt_map: dict[tuple[int, int], int] = {}
        for global_attempt, (_, local_attempt, shard_slot, source) in enumerate(
            trial_sources, start=1
        ):
            row = json.loads(json.dumps(source))
            row["shard_index"] = shard_slot
            row["shard_attempt_index"] = local_attempt
            row["attempt_index"] = global_attempt
            attempt_map[(shard_slot, local_attempt)] = global_attempt
            if row["episode_index"] is not None:
                row["episode_index"] = episode_map[
                    (shard_slot, int(row["episode_index"]))
                ]
            trial_rows.append(row)
        for row in selected_rows:
            row["attempt_index"] = attempt_map[
                (int(row["shard_index"]), int(row["attempt_index"]))
            ]

        info = json.loads(json.dumps(infos[0]))
        info["total_episodes"] = expected_episodes
        info["total_frames"] = global_frame
        info["total_tasks"] = len(task_names)
        info["total_videos"] = expected_episodes * len(VIDEO_KEYS)
        info["splits"] = {"train": f"0:{expected_episodes}"}
        (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        _write_jsonl(
            meta_dir / "tasks.jsonl",
            [
                {"task_index": index, "task": task}
                for index, task in enumerate(task_names)
            ],
        )
        shutil.copy2(shards[0] / "meta" / "modality.json", meta_dir)
        shutil.copy2(shards[0] / "meta" / "split_manifest.json", meta_dir)
        shutil.copy2(shards[0] / "meta" / "source_snapshot.json", meta_dir)
        _write_jsonl(meta_dir / "episodes.jsonl", episode_rows)
        _write_jsonl(meta_dir / "episodes_stats.jsonl", stats_rows)
        _write_jsonl(meta_dir / "video_checksums.jsonl", checksum_rows)
        _write_jsonl(meta_dir / "trials.jsonl", trial_rows)

        outcome_counts: Counter[str] = Counter()
        for manifest in manifests:
            outcome_counts.update(manifest["outcome_counts"])
        top1 = sum(int(manifest["top1_successes"]) for manifest in manifests)
        attempts = sum(int(manifest["candidate_attempts"]) for manifest in manifests)
        hard_failures = [
            row for manifest in manifests for row in manifest.get("hard_failures", [])
        ]
        recovered_candidate_failures = [
            row
            for manifest in manifests
            for row in manifest.get("recovered_candidate_failures", [])
        ]
        dataset_validation = validate_collection_dataset(
            temporary,
            expected_episodes=expected_episodes,
            require_all_previews=True,
            expected_fps=int(infos[0]["fps"]),
        )
        yaw_mode_counts = Counter(row["yaw_mode"] for row in selected_rows)
        zone_counts = Counter(row["active_zone"] for row in selected_rows)
        board_position_counts = Counter(
            row["board_position"] for row in selected_rows
        )
        distribution_errors = []
        if expected_episodes == 150 and yaw_mode_counts != {"randomized": 150}:
            distribution_errors.append(
                f"yaw mode counts are {dict(yaw_mode_counts)}, expected 150 randomized"
            )
        invalid_color_zones = [
            row
            for row in selected_rows
            if row["active_zone"]
            != active_zone(row["state_id"], int(row["layout_seed"]))
        ]
        if invalid_color_zones:
            distribution_errors.append(
                f"{len(invalid_color_zones)} episodes violate color-side sampling"
            )
        expected_board_position_counts = {"left_rear": 100, "right_rear": 50}
        if expected_episodes == 150 and (
            board_position_counts != expected_board_position_counts
        ):
            distribution_errors.append(
                "board position counts are "
                f"{dict(board_position_counts)}, "
                f"expected {expected_board_position_counts}"
            )
        if expected_episodes == 150 and {
            int(row["optimal_cell"]) for row in selected_rows
        } != set(range(9)):
            distribution_errors.append("production does not cover all target cells")
        automatic_checks_passed = bool(
            not hard_failures
            and dataset_validation["passed"]
            and not distribution_errors
        )
        collection_manifest = {
            "schema": COLLECTION_SCHEMA,
            "task": "tic_tac_toe",
            "sampling_mode": SAMPLING_MODE,
            "scene_config": scene_config(),
            "scene_config_sha256": scene_config_sha256(),
            "selection": "production",
            "split_manifest_sha256": manifests[0]["split_manifest_sha256"],
            "split_version": manifests[0]["split_version"],
            "source_snapshot_sha256": manifests[0]["source_snapshot_sha256"],
            "scheduled_instances": expected_episodes,
            "attempted_instances": expected_episodes,
            "saved_episodes": expected_episodes,
            "candidate_attempts": attempts,
            "top1_successes": top1,
            "top1_success_rate": top1 / expected_episodes,
            "success_at_2": expected_episodes,
            "success_at_2_rate": 1.0,
            "hard_failures": hard_failures,
            "recovered_candidate_failures": recovered_candidate_failures,
            "outcome_counts": dict(sorted(outcome_counts.items())),
            "recording_mode": manifests[0]["recording_mode"],
            "observation_action_alignment": manifests[0][
                "observation_action_alignment"
            ],
            **{
                key: manifests[0][key]
                for key in (
                    "base_control_hz",
                    "expert_hz",
                    "dataset_fps",
                    "action_hold_control_ticks",
                    "control_ticks_per_sample",
                    "action_covers_full_sample_interval",
                )
            },
            "eef_rotation_continuity": manifests[0]["eef_rotation_continuity"],
            "collection_wall_time_s": max(
                float(manifest["collection_wall_time_s"]) for manifest in manifests
            ),
            "selected_episodes": selected_rows,
            "state_distribution": {
                field: dict(
                    sorted(Counter(str(row[field]) for row in selected_rows).items())
                )
                for field in (
                    "side_to_move",
                    "bucket_id",
                    "tactic",
                    "occupied_count",
                    "optimal_cell",
                    "board_position",
                    "active_zone",
                    "yaw_mode",
                )
            },
            "active_pose_distribution": {
                "zone_counts": dict(sorted(zone_counts.items())),
                "board_position_counts": dict(
                    sorted(board_position_counts.items())
                ),
                "yaw_mode_counts": dict(sorted(yaw_mode_counts.items())),
                "active_yaw_range_rad": [
                    min(float(row["active_yaw_rad"]) for row in selected_rows),
                    max(float(row["active_yaw_rad"]) for row in selected_rows),
                ],
                "maximum_sampling_attempt": max(
                    int(row["sampling_attempt"]) for row in selected_rows
                ),
            },
            "source_shards": [str(shard) for shard in shards],
            "dataset_validation": dataset_validation,
            "automatic_checks_passed": automatic_checks_passed,
        }
        (meta_dir / "collection_manifest.json").write_text(
            json.dumps(collection_manifest, indent=2, ensure_ascii=False) + "\n"
        )
        collection_config = {
            "task": "tic_tac_toe",
            "sampling_mode": SAMPLING_MODE,
            "scene_config": scene_config(),
            "scene_config_sha256": scene_config_sha256(),
            "selection": "production",
            "merged_shards": len(shards),
            "source_shards": [str(shard) for shard in shards],
        }
        (meta_dir / "collection_config.json").write_text(
            json.dumps(collection_config, indent=2, ensure_ascii=False) + "\n"
        )
        validation_report = {
            "gate": f"{SAMPLING_MODE}_production_collection",
            "task": "tic_tac_toe",
            "sampling_mode": SAMPLING_MODE,
            "scene_config_sha256": scene_config_sha256(),
            "automatic_checks_passed": automatic_checks_passed,
            "next_stage_allowed": automatic_checks_passed,
            "manual_review_status": "not_required",
            "summary": {
                "scheduled_instances": expected_episodes,
                "saved_episodes": expected_episodes,
                "success_at_2_rate": 1.0,
                "hard_failure_count": len(hard_failures),
                "recovered_candidate_failure_count": len(recovered_candidate_failures),
                "dataset_validation_passed": dataset_validation["passed"],
                "zone_counts": dict(sorted(zone_counts.items())),
                "board_position_counts": dict(
                    sorted(board_position_counts.items())
                ),
                "yaw_mode_counts": dict(sorted(yaw_mode_counts.items())),
            },
            "failed_samples": [*hard_failures, *distribution_errors],
            "recovered_candidate_failures": recovered_candidate_failures,
            "video_index": [
                {
                    "episode_index": row["episode_index"],
                    "state_id": row["state_id"],
                    "preview": (
                        f"videos/chunk-000/preview/episode_{row['episode_index']:06d}.mp4"
                        if (
                            video_root
                            / "preview"
                            / f"episode_{row['episode_index']:06d}.mp4"
                        ).exists()
                        else None
                    ),
                }
                for row in selected_rows
            ],
        }
        (meta_dir / "validation_report.json").write_text(
            json.dumps(validation_report, indent=2, ensure_ascii=False) + "\n"
        )
        if not automatic_checks_passed:
            raise RuntimeError("merged production dataset failed full validation")
        temporary.rename(output_dir)
        return collection_manifest
    except Exception:
        shutil.rmtree(temporary)
        raise


__all__ = ["merge_shards"]
