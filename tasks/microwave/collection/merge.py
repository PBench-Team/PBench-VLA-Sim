"""Deterministically merge the eleven formal Microwave collection shards."""

from __future__ import annotations

import hashlib
import json
import shutil
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from tasks.common.cadence import cadence_from_metadata
from tasks.common.recorder import VIDEO_KEYS
from tasks.microwave.catalog import TASKS
from tasks.microwave.collection.validation import (
    MAX_VALIDATION_WORKERS,
    MERGED_MANIFEST_SCHEMA,
    validate_collection_dataset,
)
from tasks.microwave.collection_plan import (
    PLAN_SCHEMA,
    TOTAL_EPISODES,
    TOTAL_MAX_ATTEMPTS,
    load_collection_plan,
    validate_plan_assignments,
)
from tasks.microwave.config import MicrowaveEpisodeConfig


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _replace_integer_column(
    table: pa.Table,
    name: str,
    values: Sequence[int],
) -> pa.Table:
    column_index = table.schema.get_field_index(name)
    if column_index < 0:
        raise ValueError(f"missing parquet column {name!r}")
    field = table.schema.field(column_index)
    return table.set_column(
        column_index,
        field,
        pa.array(values, type=field.type),
    )


def _set_constant_stats(stats: dict[str, Any], name: str, value: int) -> None:
    entry = stats[name]
    entry["mean"] = [float(value)]
    entry["std"] = [0.0]
    entry["min"] = [float(value)]
    entry["max"] = [float(value)]


def _update_stats(
    source: Mapping[str, Any],
    *,
    episode_index: int,
    task_index: int,
    global_frame_start: int,
) -> dict[str, Any]:
    row = json.loads(json.dumps(source))
    row["episode_index"] = episode_index
    _set_constant_stats(row["stats"], "episode_index", episode_index)
    _set_constant_stats(row["stats"], "task_index", task_index)
    index_stats = row["stats"]["index"]
    delta = float(global_frame_start) - float(index_stats["min"][0])
    for key in ("mean", "min", "max"):
        index_stats[key] = [float(index_stats[key][0]) + delta]
    return row


def _episode_paths(
    root: Path,
    episode_index: int,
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


def _rows_by_episode(
    rows: Sequence[dict[str, Any]],
    *,
    label: str,
    shard: Path,
) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        index = int(row["episode_index"])
        if index in result:
            raise ValueError(f"duplicate {label} episode {index} in {shard}")
        result[index] = row
    return result


def _manifest_count(manifest: Mapping[str, Any], key: str) -> int:
    try:
        return int(manifest[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"manifest is missing integer field {key!r}") from error


def _same_info_values(infos: Sequence[Mapping[str, Any]]) -> None:
    for key in ("codebase_version", "robot_type", "fps", "features", "units"):
        values = [info.get(key) for info in infos]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"shards disagree on info field {key!r}")


def _same_json_file(shards: Sequence[Path], relative: Path) -> Any:
    paths = [shard / relative for shard in shards]
    present = [path.exists() for path in paths]
    if any(present) and not all(present):
        raise ValueError(f"only some shards contain {relative}")
    if not any(present):
        return None
    values = [json.loads(path.read_text()) for path in paths]
    if any(value != values[0] for value in values[1:]):
        raise ValueError(f"shards disagree on {relative}")
    return values[0]


def _task_quotas() -> dict[str, int]:
    plan = load_collection_plan()
    return {task.task_id: int(task.episodes) for task in plan.tasks}


def _load_shards(shards: Sequence[Path]) -> list[dict[str, Any]]:
    if len(shards) != len(TASKS):
        raise ValueError(
            f"expected {len(TASKS)} single-task shards, found {len(shards)}"
        )
    loaded: list[dict[str, Any]] = []
    seen_task_indices: set[int] = set()
    quotas = _task_quotas()
    expected_cadence: dict[str, Any] | None = None
    for source_position, raw_shard in enumerate(shards):
        shard = Path(raw_shard)
        manifest = _read_json(shard / "meta" / "collection_manifest.json")
        info = _read_json(shard / "meta" / "info.json")
        required = {
            "schema",
            "task",
            "task_index",
            "task_id",
            "requested_episodes",
            "successful_episodes",
            "attempts",
            "max_attempts",
            "automatic_checks_passed",
            "selected_episodes",
        }
        missing = sorted(required - set(manifest))
        if missing:
            raise ValueError(f"shard {shard} manifest is missing {missing}")
        if manifest["schema"] != PLAN_SCHEMA:
            raise ValueError(f"shard {shard} schema is not the required {PLAN_SCHEMA}")
        resolved_cadence = cadence_from_metadata(
            manifest,
            fallback_dataset_fps=int(info["fps"]),
        )
        cadence = resolved_cadence.to_dict()
        manifest.update(cadence)
        if resolved_cadence.dataset_fps != int(info["fps"]):
            raise ValueError(f"shard {shard} manifest and info fps disagree")
        if expected_cadence is None:
            expected_cadence = cadence
        elif cadence != expected_cadence:
            raise ValueError("Microwave shards use different collection cadences")
        task_index = int(manifest["task_index"])
        if not 0 <= task_index < len(TASKS):
            raise ValueError(f"shard {shard} has invalid task_index {task_index}")
        spec = TASKS[task_index]
        if manifest["task"] != "microwave" or manifest["task_id"] != spec.task_id:
            raise ValueError(f"shard {shard} task identity mismatch")
        if task_index in seen_task_indices:
            raise ValueError(f"duplicate Microwave task shard {task_index}")
        seen_task_indices.add(task_index)
        quota = quotas[spec.task_id]
        task_plan = load_collection_plan().tasks[task_index]
        requested = _manifest_count(manifest, "requested_episodes")
        successful = _manifest_count(manifest, "successful_episodes")
        attempts = _manifest_count(manifest, "attempts")
        max_attempts = _manifest_count(manifest, "max_attempts")
        if requested != quota or successful != quota:
            raise ValueError(
                f"incomplete task{task_index} shard: {successful}/{requested}, expected {quota}"
            )
        if attempts > max_attempts:
            raise ValueError(f"task{task_index} shard exceeded its attempt limit")
        if max_attempts != task_plan.max_attempts:
            raise ValueError(f"task{task_index} shard attempt limit mismatch")
        if not manifest["automatic_checks_passed"]:
            raise ValueError(f"task{task_index} shard automatic checks did not pass")
        if int(info.get("total_episodes", -1)) != successful:
            raise ValueError(f"task{task_index} shard metadata count mismatch")
        selected = list(manifest["selected_episodes"])
        if len(selected) != quota:
            raise ValueError(f"task{task_index} selected_episodes count mismatch")
        for row in selected:
            if int(row["task_index"]) != task_index or row["task_id"] != spec.task_id:
                raise ValueError(f"task{task_index} selected episode identity mismatch")
            MicrowaveEpisodeConfig.from_dict(row["episode_config"])

        episodes = _rows_by_episode(
            _read_jsonl(shard / "meta" / "episodes.jsonl"),
            label="episode metadata",
            shard=shard,
        )
        stats = _rows_by_episode(
            _read_jsonl(shard / "meta" / "episodes_stats.jsonl"),
            label="episode statistics",
            shard=shard,
        )
        checksums = _rows_by_episode(
            _read_jsonl(shard / "meta" / "video_checksums.jsonl"),
            label="video checksums",
            shard=shard,
        )
        trials = _read_jsonl(shard / "meta" / "trials.jsonl")
        if not len(episodes) == len(stats) == len(checksums) == successful:
            raise ValueError(f"task{task_index} shard episode metadata counts disagree")
        if len(trials) != attempts:
            raise ValueError(f"task{task_index} shard trial count mismatch")
        selected_local_indices = {int(row["episode_index"]) for row in selected}
        if set(episodes) != selected_local_indices:
            raise ValueError(
                f"task{task_index} shard selected episode mapping mismatch"
            )
        loaded.append(
            {
                "source_position": source_position,
                "path": shard,
                "manifest": manifest,
                "info": info,
                "selected": selected,
                "episodes": episodes,
                "stats": stats,
                "checksums": checksums,
                "trials": trials,
            }
        )
    if seen_task_indices != set(range(len(TASKS))):
        raise ValueError("shards do not cover all Microwave tasks")
    loaded.sort(key=lambda item: int(item["manifest"]["task_index"]))
    _same_info_values([item["info"] for item in loaded])
    _same_json_file([item["path"] for item in loaded], Path("meta/modality.json"))
    plan_errors = validate_plan_assignments(
        [row for item in loaded for row in item["selected"]],
        require_complete=True,
    )
    if plan_errors:
        raise ValueError(
            "shard plan assignments are invalid: " + "; ".join(plan_errors)
        )
    return loaded


def _counter_sum(
    manifests: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, int]:
    result: Counter[str] = Counter()
    for manifest in manifests:
        value = manifest.get(key, {})
        if isinstance(value, dict):
            result.update({str(name): int(count) for name, count in value.items()})
    return dict(sorted(result.items()))


def _record_merge_failure(incomplete: Path, error: BaseException) -> None:
    meta = incomplete / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    _write_json(
        meta / "merge_failure.json",
        {
            "schema": "microwave_merge_failure_v2",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "incomplete_dataset_preserved": True,
        },
    )


def merge_shards(
    shards: Sequence[Path],
    output_dir: Path,
    *,
    max_workers: int = MAX_VALIDATION_WORKERS,
) -> dict[str, Any]:
    """Merge all task shards, validate in parallel, and atomically publish."""

    output_dir = Path(output_dir)
    if max_workers != MAX_VALIDATION_WORKERS:
        raise ValueError(
            f"Microwave shard merge requires {MAX_VALIDATION_WORKERS} workers"
        )
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    incomplete = output_dir.with_name(f".{output_dir.name}.incomplete")
    if incomplete.exists():
        raise FileExistsError(f"incomplete merge evidence already exists: {incomplete}")

    loaded = _load_shards(shards)
    source_paths = [item["path"] for item in loaded]
    source_snapshot = _same_json_file(source_paths, Path("meta/source_snapshot.json"))
    plan_snapshot = _same_json_file(source_paths, Path("meta/collection_plan.json"))
    if source_snapshot is None or plan_snapshot is None:
        raise ValueError(
            "all shards must contain collection_plan and source_snapshot metadata"
        )
    if plan_snapshot.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"collection plan schema is not {PLAN_SCHEMA}")
    if plan_snapshot != load_collection_plan().to_dict():
        raise ValueError("shards do not contain the frozen S3 v2 collection plan")
    expected_plan_hash = _canonical_sha256(plan_snapshot)
    expected_source_hash = source_snapshot.get("snapshot_sha256")
    for item in loaded:
        manifest = item["manifest"]
        if manifest.get("plan_sha256") != expected_plan_hash:
            raise ValueError(f"shard plan hash mismatch: {item['path']}")
        if manifest.get("source_snapshot_sha256") != expected_source_hash:
            raise ValueError(f"shard source snapshot hash mismatch: {item['path']}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    incomplete.mkdir()
    try:
        data_dir = incomplete / "data" / "chunk-000"
        video_root = incomplete / "videos" / "chunk-000"
        meta_dir = incomplete / "meta"
        trace_dir = meta_dir / "expert_traces"
        data_dir.mkdir(parents=True)
        trace_dir.mkdir(parents=True)
        for key in (*VIDEO_KEYS, "preview"):
            (video_root / key).mkdir(parents=True)

        selected_sources = [
            (int(row["task_index"]), int(row["plan_slot"]), item, row)
            for item in loaded
            for row in item["selected"]
        ]
        selected_sources.sort(key=lambda value: (value[0], value[1]))
        if len(selected_sources) != TOTAL_EPISODES:
            raise ValueError(
                f"selected shard episodes total {len(selected_sources)}, expected {TOTAL_EPISODES}"
            )

        episode_rows: list[dict[str, Any]] = []
        stats_rows: list[dict[str, Any]] = []
        checksum_rows: list[dict[str, Any]] = []
        selected_rows: list[dict[str, Any]] = []
        episode_map: dict[tuple[int, int], int] = {}
        global_frame = 0
        for global_episode, (
            task_index,
            _plan_slot,
            item,
            source_selected,
        ) in enumerate(selected_sources):
            shard = item["path"]
            source_position = int(item["source_position"])
            local_episode = int(source_selected["episode_index"])
            source_parquet, source_videos, source_trace = _episode_paths(
                shard, local_episode
            )
            table = pq.read_table(source_parquet)
            frame_count = table.num_rows
            if frame_count != int(source_selected["frame_count"]):
                raise ValueError(f"source frame count mismatch: {source_parquet}")
            table = _replace_integer_column(
                table, "episode_index", [global_episode] * frame_count
            )
            table = _replace_integer_column(
                table, "index", range(global_frame, global_frame + frame_count)
            )
            table = _replace_integer_column(
                table, "task_index", [task_index] * frame_count
            )
            target_name = f"episode_{global_episode:06d}"
            pq.write_table(table, data_dir / f"{target_name}.parquet")

            source_checksum = item["checksums"][local_episode]["sha256"]
            copied_hashes: dict[str, str] = {}
            for key, source in source_videos.items():
                target = video_root / key / f"{target_name}.mp4"
                shutil.copy2(source, target)
                copied_hashes[key] = _sha256(target)
                if copied_hashes[key] != source_checksum.get(key):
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
                copied_hashes["preview"] = _sha256(target_preview)
                if copied_hashes["preview"] != source_checksum.get("preview"):
                    raise ValueError(f"preview checksum mismatch: {source_preview}")
            elif "preview" in source_checksum:
                raise ValueError(f"missing preview video: {source_preview}")
            shutil.copy2(source_trace, trace_dir / f"{target_name}.json")

            episode_map[(source_position, local_episode)] = global_episode
            source_episode = item["episodes"][local_episode]
            episode_rows.append(
                {
                    "episode_index": global_episode,
                    "tasks": [TASKS[task_index].instruction],
                    "length": frame_count,
                }
            )
            if source_episode.get("tasks") != [TASKS[task_index].instruction]:
                raise ValueError(
                    f"source episode instruction mismatch: {source_parquet}"
                )
            stats_rows.append(
                _update_stats(
                    item["stats"][local_episode],
                    episode_index=global_episode,
                    task_index=task_index,
                    global_frame_start=global_frame,
                )
            )
            checksum_rows.append(
                {"episode_index": global_episode, "sha256": copied_hashes}
            )
            selected_rows.append(
                {
                    **json.loads(json.dumps(source_selected)),
                    "episode_index": global_episode,
                    "frame_count": frame_count,
                    "source_shard_position": source_position,
                    "source_episode_index": local_episode,
                }
            )
            global_frame += frame_count

        trial_sources: list[
            tuple[int, int, int, int, dict[str, Any], dict[str, Any]]
        ] = []
        for item in loaded:
            task_index = int(item["manifest"]["task_index"])
            for row in item["trials"]:
                trial_sources.append(
                    (
                        task_index,
                        int(row["plan_slot"]),
                        int(row["retry_index"]),
                        int(row["attempt_index"]),
                        item,
                        row,
                    )
                )
        trial_sources.sort(key=lambda value: value[:4])
        trial_rows: list[dict[str, Any]] = []
        attempt_map: dict[tuple[int, int], int] = {}
        for global_attempt, (*_, item, source) in enumerate(trial_sources, start=1):
            source_position = int(item["source_position"])
            local_attempt = int(source["attempt_index"])
            row = json.loads(json.dumps(source))
            row["attempt_index"] = global_attempt
            row["source_shard_position"] = source_position
            row["source_attempt_index"] = local_attempt
            attempt_map[(source_position, local_attempt)] = global_attempt
            if row.get("episode_index") is not None:
                row["episode_index"] = episode_map[
                    (source_position, int(row["episode_index"]))
                ]
            trial_rows.append(row)
        for row in selected_rows:
            key = (int(row["source_shard_position"]), int(row["attempt_index"]))
            if key not in attempt_map:
                raise ValueError(
                    f"selected task{row['task_index']} slot {row['plan_slot']} "
                    "does not reference a trial"
                )
            row["attempt_index"] = attempt_map[key]

        info = json.loads(json.dumps(loaded[0]["info"]))
        info.update(
            {
                "total_episodes": TOTAL_EPISODES,
                "total_frames": global_frame,
                "total_tasks": len(TASKS),
                "total_videos": TOTAL_EPISODES * len(VIDEO_KEYS),
                "splits": {"train": f"0:{TOTAL_EPISODES}"},
            }
        )
        _write_json(meta_dir / "info.json", info)
        _write_jsonl(
            meta_dir / "tasks.jsonl",
            [
                {"task_index": task.task_index, "task": task.instruction}
                for task in TASKS
            ],
        )
        shutil.copy2(source_paths[0] / "meta" / "modality.json", meta_dir)
        if source_snapshot is not None:
            _write_json(meta_dir / "source_snapshot.json", source_snapshot)
        if plan_snapshot is not None:
            _write_json(meta_dir / "collection_plan.json", plan_snapshot)
        _write_jsonl(meta_dir / "episodes.jsonl", episode_rows)
        _write_jsonl(meta_dir / "episodes_stats.jsonl", stats_rows)
        _write_jsonl(meta_dir / "video_checksums.jsonl", checksum_rows)
        _write_jsonl(meta_dir / "trials.jsonl", trial_rows)
        episode_config_rows = [
            {
                "episode_index": row["episode_index"],
                "task_index": row["task_index"],
                "task_id": row["task_id"],
                "plan_slot": row["plan_slot"],
                "global_slot": row["global_slot"],
                "retry_index": row["retry_index"],
                "seed": row["seed"],
                "path_template": row["path_template"],
                "tempo_profile": row["tempo_profile"],
                "strata": row["strata"],
                "episode_config": row["episode_config"],
            }
            for row in selected_rows
        ]
        _write_jsonl(meta_dir / "episode_configs.jsonl", episode_config_rows)

        manifests = [item["manifest"] for item in loaded]
        source_shard_rows = [
            {
                "path": str(item["path"]),
                "task_index": int(item["manifest"]["task_index"]),
                "task_id": item["manifest"]["task_id"],
                "requested_episodes": int(item["manifest"]["requested_episodes"]),
                "successful_episodes": int(item["manifest"]["successful_episodes"]),
                "attempts": int(item["manifest"]["attempts"]),
                "manifest_sha256": _sha256(
                    item["path"] / "meta" / "collection_manifest.json"
                ),
            }
            for item in loaded
        ]
        manifest: dict[str, Any] = {
            "schema": MERGED_MANIFEST_SCHEMA,
            "task": "microwave",
            "profile": "collection",
            "requested_episodes": TOTAL_EPISODES,
            "successful_episodes": TOTAL_EPISODES,
            "attempts": len(trial_rows),
            "max_attempts": TOTAL_MAX_ATTEMPTS,
            "task_quotas": _task_quotas(),
            "outcome_counts": _counter_sum(manifests, "outcome_counts"),
            "hard_failures": [
                failure
                for source_manifest in manifests
                for failure in source_manifest.get("hard_failures", [])
            ],
            "recording_mode": manifests[0].get("recording_mode"),
            "observation_action_alignment": manifests[0].get(
                "observation_action_alignment"
            ),
            "action_hold_control_ticks": manifests[0].get("action_hold_control_ticks"),
            "base_control_hz": manifests[0].get("base_control_hz"),
            "expert_hz": manifests[0].get("expert_hz"),
            "dataset_fps": manifests[0].get("dataset_fps"),
            "control_ticks_per_sample": manifests[0].get(
                "control_ticks_per_sample"
            ),
            "action_covers_full_sample_interval": manifests[0].get(
                "action_covers_full_sample_interval"
            ),
            "eef_rotation_continuity": manifests[0].get("eef_rotation_continuity"),
            "collection_wall_time_s": max(
                float(source_manifest.get("collection_wall_time_s", 0.0))
                for source_manifest in manifests
            ),
            "selected_episodes": selected_rows,
            "source_shards": source_shard_rows,
            "episode_configs_sha256": _sha256(meta_dir / "episode_configs.jsonl"),
            "source_snapshot_sha256": (
                None
                if source_snapshot is None
                else source_snapshot.get("snapshot_sha256")
                or _sha256(meta_dir / "source_snapshot.json")
            ),
            "collection_plan_sha256": (expected_plan_hash),
            "automatic_checks_passed": False,
        }
        _write_json(meta_dir / "collection_manifest.json", manifest)
        _write_json(
            meta_dir / "collection_config.json",
            {
                "schema": "microwave_merged_collection_config_v2",
                "ordering": ["task_index", "plan_slot"],
                "merged_shards": len(loaded),
                "validation_workers": max_workers,
                "source_shards": [str(path) for path in source_paths],
            },
        )

        validation = validate_collection_dataset(incomplete, max_workers=max_workers)
        _write_json(meta_dir / "validation_report.json", validation)
        manifest["dataset_validation"] = validation
        manifest["automatic_checks_passed"] = bool(validation["passed"])
        _write_json(meta_dir / "collection_manifest.json", manifest)
        if not validation["passed"]:
            raise RuntimeError("merged Microwave dataset failed full validation")
        incomplete.rename(output_dir)
        return manifest
    except Exception as error:
        _record_merge_failure(incomplete, error)
        raise


__all__ = ["MERGED_MANIFEST_SCHEMA", "merge_shards"]
