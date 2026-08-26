"""Full integrity and collection-plan validation for Microwave S3 datasets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

from tasks.common.recorder import VIDEO_KEYS, validate_episode_files
from tasks.microwave.catalog import TASKS
from tasks.microwave.collection_plan import (
    TASK_MAX_ATTEMPTS,
    TOTAL_EPISODES,
    TOTAL_MAX_ATTEMPTS,
    load_collection_plan,
    validate_plan_assignments,
)
from tasks.microwave.config import MicrowaveEpisodeConfig

MAX_VALIDATION_WORKERS = 7
VALIDATION_SCHEMA = "microwave_collection_validation_v1"
PLANNED_METADATA_FIELDS = (
    "task_index",
    "task_id",
    "plan_slot",
    "global_slot",
    "retry_index",
    "seed",
    "path_template",
    "tempo_profile",
    "strata",
    "episode_config",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _indexed_rows(
    rows: Sequence[dict[str, Any]],
    *,
    label: str,
    errors: list[str],
) -> dict[int, dict[str, Any]]:
    indexed: dict[int, dict[str, Any]] = {}
    for row in rows:
        try:
            index = int(row["episode_index"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{label} contains a row without a valid episode_index")
            continue
        if index in indexed:
            errors.append(f"{label} contains duplicate episode_index {index}")
            continue
        indexed[index] = row
    return indexed


def _expected_task_quotas() -> dict[str, int]:
    plan = load_collection_plan()
    return {task.task_id: int(task.episodes) for task in plan.tasks}


def _constant_stats_error(
    stats: Mapping[str, Any],
    name: str,
    expected: int,
) -> str | None:
    try:
        entry = stats[name]
        values = (
            float(entry["mean"][0]),
            float(entry["std"][0]),
            float(entry["min"][0]),
            float(entry["max"][0]),
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return f"invalid {name} statistics"
    wanted = (float(expected), 0.0, float(expected), float(expected))
    return None if values == wanted else f"{name} statistics {values} != {wanted}"


def _validate_episode(
    root: Path,
    episode_index: int,
    episode: Mapping[str, Any],
    stats_row: Mapping[str, Any],
    checksum_row: Mapping[str, Any],
    selected: Mapping[str, Any],
    global_frame_start: int,
) -> dict[str, Any]:
    errors: list[str] = []
    name = f"episode_{episode_index:06d}"
    expected_frames = int(episode.get("length", -1))
    expected_task_index = int(selected["task_index"])
    expected_task = TASKS[expected_task_index]
    if expected_frames <= 0:
        errors.append(f"invalid episode length {expected_frames}")
        expected_frames = 0
    if episode.get("tasks") != [expected_task.instruction]:
        errors.append("episodes.jsonl task instruction mismatch")
    if int(selected.get("frame_count", -1)) != expected_frames:
        errors.append("selected_episodes frame_count mismatch")

    parquet_path = root / "data" / "chunk-000" / f"{name}.parquet"
    try:
        table = pq.read_table(
            parquet_path,
            columns=["frame_index", "episode_index", "index", "task_index"],
        )
        if table.num_rows != expected_frames:
            errors.append(f"parquet frames {table.num_rows} != {expected_frames}")
        expected_indices = list(
            range(global_frame_start, global_frame_start + expected_frames)
        )
        if table["frame_index"].to_pylist() != list(range(expected_frames)):
            errors.append("parquet frame_index is not episode-contiguous")
        if table["episode_index"].to_pylist() != [episode_index] * expected_frames:
            errors.append("parquet episode_index mismatch")
        if table["index"].to_pylist() != expected_indices:
            errors.append("parquet global index mismatch")
        if table["task_index"].to_pylist() != [expected_task_index] * expected_frames:
            errors.append("parquet task_index mismatch")
    except Exception as error:  # noqa: BLE001 - report every corrupt episode together
        errors.append(f"parquet validation failed: {error}")

    expected_hashes = checksum_row.get("sha256")
    if not isinstance(expected_hashes, dict):
        errors.append("missing video checksum mapping")
        expected_hashes = {}
    missing_hashes = sorted(set(VIDEO_KEYS) - set(expected_hashes))
    if missing_hashes:
        errors.append(f"missing video checksums: {missing_hashes}")
    if not missing_hashes and expected_frames > 0:
        try:
            validate_episode_files(
                root,
                episode_index,
                expected_frames,
                expected_hashes,
            )
        except Exception as error:  # noqa: BLE001 - report every corrupt episode together
            errors.append(f"episode file validation failed: {error}")

    trace_path = root / "meta" / "expert_traces" / f"{name}.json"
    try:
        trace = json.loads(trace_path.read_text())
        if not isinstance(trace, list) or not trace:
            raise ValueError("trace must be a non-empty frame list")
        first = trace[0]
        for field in PLANNED_METADATA_FIELDS:
            if field not in first:
                errors.append(f"trace first frame is missing {field}")
            elif first[field] != selected[field]:
                errors.append(f"trace first-frame {field} mismatch")
        config = MicrowaveEpisodeConfig.from_dict(first["episode_config"])
        if config.task_id != expected_task.task_id:
            errors.append("trace episode_config task_id mismatch")
    except Exception as error:  # noqa: BLE001 - report every corrupt episode together
        errors.append(f"trace metadata validation failed: {error}")

    stats = stats_row.get("stats")
    if not isinstance(stats, dict):
        errors.append("missing episode statistics")
    else:
        for field, expected in (
            ("episode_index", episode_index),
            ("task_index", expected_task_index),
        ):
            error = _constant_stats_error(stats, field, expected)
            if error:
                errors.append(error)
        try:
            index_stats = stats["index"]
            actual_bounds = (
                int(index_stats["min"][0]),
                int(index_stats["max"][0]),
            )
            expected_bounds = (
                global_frame_start,
                global_frame_start + expected_frames - 1,
            )
            if actual_bounds != expected_bounds:
                errors.append(f"index statistics {actual_bounds} != {expected_bounds}")
        except (KeyError, IndexError, TypeError, ValueError):
            errors.append("invalid index statistics")
    return {
        "episode_index": episode_index,
        "task_index": expected_task_index,
        "plan_slot": int(selected["plan_slot"]),
        "frames": expected_frames,
        "errors": errors,
        "passed": not errors,
    }


def _rate_errors(
    trials: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, dict[str, dict[str, int | float]]]]:
    grouped: dict[str, dict[str, list[bool]]] = {
        "task": {},
        "path_template": {},
        "tempo_profile": {},
        "tiramisu_side": {},
    }
    for row in trials:
        config = row.get("episode_config")
        if not isinstance(config, dict):
            continue
        success = row.get("episode_index") is not None
        values = {
            "task": row.get("task_id", config.get("task_id")),
            "path_template": config.get("path_template"),
            "tempo_profile": config.get("tempo_profile"),
        }
        tiramisu = config.get("tiramisu")
        if isinstance(tiramisu, dict):
            values["tiramisu_side"] = (
                f"{config.get('task_id')}:{tiramisu.get('requested_side')}"
            )
        for group, value in values.items():
            if value is not None:
                grouped[group].setdefault(str(value), []).append(success)

    errors: list[str] = []
    summary: dict[str, dict[str, dict[str, int | float]]] = {}
    for group, buckets in grouped.items():
        summary[group] = {}
        for value, outcomes in sorted(buckets.items()):
            successes = sum(outcomes)
            attempts = len(outcomes)
            rate = successes / attempts
            summary[group][value] = {
                "successes": successes,
                "attempts": attempts,
                "rate": rate,
            }
            if rate < 0.8:
                errors.append(
                    f"{group} {value!r} attempt success rate {rate:.3f} is below 0.8"
                )
    return errors, summary


def _tiramisu_candidate_errors(
    selected_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    summary: dict[str, Any] = {}
    for task_index in (4, 10):
        rows = [row for row in selected_rows if int(row["task_index"]) == task_index]
        candidate_ids: Counter[str] = Counter()
        axes: Counter[str] = Counter()
        fixed_sides: Counter[str] = Counter()
        for row in rows:
            candidate = row.get("tiramisu_candidate")
            if not isinstance(candidate, dict):
                errors.append(
                    f"task{task_index} plan_slot {row['plan_slot']} is missing tiramisu_candidate"
                )
                continue
            candidate_id = str(candidate.get("candidate_id", ""))
            fixed_side = str(candidate.get("fixed_jaw_side", ""))
            if not candidate_id:
                errors.append(
                    f"task{task_index} plan_slot {row['plan_slot']} candidate has no id"
                )
                continue
            axis = candidate_id.split("_", 1)[0]
            candidate_ids[candidate_id] += 1
            axes[axis] += 1
            fixed_sides[fixed_side] += 1
        summary[f"task{task_index}"] = {
            "candidate_ids": dict(sorted(candidate_ids.items())),
            "axis_counts": dict(sorted(axes.items())),
            "fixed_jaw_side_counts": dict(sorted(fixed_sides.items())),
        }
        if len(candidate_ids) < 8:
            errors.append(
                f"task{task_index} covers {len(candidate_ids)} tiramisu candidates, expected >= 8"
            )
        minimum = 0.2 * len(rows)
        for label, counts, expected_values in (
            ("grasp axis", axes, ("x", "y")),
            ("fixed jaw side", fixed_sides, ("negative", "positive")),
        ):
            for value in expected_values:
                if counts[value] < minimum:
                    errors.append(
                        f"task{task_index} {label} {value!r} count {counts[value]} "
                        f"is below 20% of {len(rows)}"
                    )
    return errors, summary


def validate_collection_dataset(
    root: Path,
    *,
    max_workers: int = MAX_VALIDATION_WORKERS,
) -> dict[str, Any]:
    """Validate the complete formal 324-episode Microwave collection."""

    root = Path(root)
    if max_workers != MAX_VALIDATION_WORKERS:
        raise ValueError(
            f"Microwave collection validation requires {MAX_VALIDATION_WORKERS} workers"
        )
    metadata_errors: list[str] = []
    distribution_errors: list[str] = []
    episode_reports: list[dict[str, Any]] = []
    try:
        info = _read_json(root / "meta" / "info.json")
        manifest = _read_json(root / "meta" / "collection_manifest.json")
        tasks_rows = _read_jsonl(root / "meta" / "tasks.jsonl")
        episode_rows = _read_jsonl(root / "meta" / "episodes.jsonl")
        stats_rows = _read_jsonl(root / "meta" / "episodes_stats.jsonl")
        checksum_rows = _read_jsonl(root / "meta" / "video_checksums.jsonl")
        trial_rows = _read_jsonl(root / "meta" / "trials.jsonl")
        config_rows = _read_jsonl(root / "meta" / "episode_configs.jsonl")
        selected_rows = list(manifest["selected_episodes"])
    except Exception as error:  # noqa: BLE001 - malformed metadata is a validation result
        return {
            "schema": VALIDATION_SCHEMA,
            "root": str(root),
            "passed": False,
            "requested_max_workers": max_workers,
            "actual_workers": 0,
            "metadata_errors": [f"failed to load dataset metadata: {error}"],
            "distribution_errors": [],
            "episode_reports": [],
        }

    expected_quotas = _expected_task_quotas()
    expected_tasks = [
        {"task_index": task.task_index, "task": task.instruction} for task in TASKS
    ]
    if tasks_rows != expected_tasks:
        metadata_errors.append(
            "tasks.jsonl does not match the canonical Microwave catalog"
        )
    if int(info.get("total_episodes", -1)) != TOTAL_EPISODES:
        metadata_errors.append("info.json total_episodes is not 324")
    if int(info.get("total_videos", -1)) != TOTAL_EPISODES * len(VIDEO_KEYS):
        metadata_errors.append("info.json total_videos is not 972")
    if int(info.get("total_tasks", -1)) != len(TASKS):
        metadata_errors.append("info.json total_tasks is not 11")
    if info.get("splits") != {"train": f"0:{TOTAL_EPISODES}"}:
        metadata_errors.append("info.json train split is not 0:324")
    if len(episode_rows) != TOTAL_EPISODES:
        metadata_errors.append(
            f"episodes.jsonl has {len(episode_rows)} rows, expected {TOTAL_EPISODES}"
        )
    if len(selected_rows) != TOTAL_EPISODES:
        metadata_errors.append(
            f"manifest has {len(selected_rows)} selected episodes, expected {TOTAL_EPISODES}"
        )
    if len(trial_rows) > TOTAL_MAX_ATTEMPTS:
        metadata_errors.append(
            f"trials.jsonl has {len(trial_rows)} attempts, limit is {TOTAL_MAX_ATTEMPTS}"
        )
    if int(manifest.get("attempts", -1)) != len(trial_rows):
        metadata_errors.append("manifest attempts does not match trials.jsonl")
    if manifest.get("hard_failures"):
        metadata_errors.append("manifest contains hard failures")
    try:
        plan_payload = _read_json(root / "meta" / "collection_plan.json")
        expected_plan_hash = _canonical_sha256(plan_payload)
        if plan_payload != load_collection_plan().to_dict():
            metadata_errors.append("collection_plan.json is not the frozen plan")
        if manifest.get("collection_plan_sha256") != expected_plan_hash:
            metadata_errors.append("manifest collection_plan_sha256 mismatch")
        expected_configs_hash = _sha256(root / "meta" / "episode_configs.jsonl")
        if manifest.get("episode_configs_sha256") != expected_configs_hash:
            metadata_errors.append("manifest episode_configs_sha256 mismatch")
        source_payload = _read_json(root / "meta" / "source_snapshot.json")
        source_hash = source_payload.pop("snapshot_sha256")
        if source_hash != _canonical_sha256(source_payload):
            metadata_errors.append("source_snapshot.json self hash mismatch")
        if manifest.get("source_snapshot_sha256") != source_hash:
            metadata_errors.append("manifest source_snapshot_sha256 mismatch")
    except Exception as error:  # noqa: BLE001 - hash failures are validation results
        metadata_errors.append(f"collection metadata hash validation failed: {error}")

    episodes = _indexed_rows(
        episode_rows, label="episodes.jsonl", errors=metadata_errors
    )
    stats = _indexed_rows(
        stats_rows, label="episodes_stats.jsonl", errors=metadata_errors
    )
    checksums = _indexed_rows(
        checksum_rows, label="video_checksums.jsonl", errors=metadata_errors
    )
    selected = _indexed_rows(
        selected_rows, label="manifest selected_episodes", errors=metadata_errors
    )
    expected_indices = set(range(TOTAL_EPISODES))
    for label, rows in (
        ("episodes.jsonl", episodes),
        ("episodes_stats.jsonl", stats),
        ("video_checksums.jsonl", checksums),
        ("manifest selected_episodes", selected),
    ):
        if set(rows) != expected_indices:
            metadata_errors.append(f"{label} does not cover episode indices 0..323")

    task_counts = Counter(str(row.get("task_id")) for row in selected_rows)
    if dict(task_counts) != expected_quotas:
        distribution_errors.append(
            f"task quotas are {dict(task_counts)}, expected {expected_quotas}"
        )
    try:
        distribution_errors.extend(
            validate_plan_assignments(selected_rows, require_complete=True)
        )
    except Exception as error:  # noqa: BLE001 - malformed assignments are a gate failure
        distribution_errors.append(f"plan assignment validation failed: {error}")

    required_trial_fields = set(PLANNED_METADATA_FIELDS)
    for offset, row in enumerate(trial_rows):
        missing = sorted(required_trial_fields - set(row))
        if missing:
            metadata_errors.append(f"trial row {offset} is missing {missing}")
    trials_by_attempt: dict[int, dict[str, Any]] = {}
    for row in trial_rows:
        attempt_index = int(row.get("attempt_index", -1))
        if attempt_index in trials_by_attempt:
            metadata_errors.append(f"duplicate trial attempt_index {attempt_index}")
        trials_by_attempt[attempt_index] = row
    for row in selected_rows:
        trial = trials_by_attempt.get(int(row.get("attempt_index", -1)))
        if trial is None:
            metadata_errors.append(
                f"selected episode {row.get('episode_index')} has no matching trial"
            )
            continue
        if trial.get("episode_index") != row.get("episode_index"):
            metadata_errors.append(
                f"selected episode {row.get('episode_index')} trial episode mismatch"
            )
        for field in PLANNED_METADATA_FIELDS:
            if trial.get(field) != row.get(field):
                metadata_errors.append(
                    f"selected episode {row.get('episode_index')} trial {field} mismatch"
                )
    expected_config_rows = [
        {
            "episode_index": row["episode_index"],
            **{field: row[field] for field in PLANNED_METADATA_FIELDS},
        }
        for row in selected_rows
    ]
    if config_rows != expected_config_rows:
        metadata_errors.append("episode_configs.jsonl does not match selected episodes")
    trial_task_counts = Counter(str(row.get("task_id")) for row in trial_rows)
    for task_id, limit in TASK_MAX_ATTEMPTS.items():
        if trial_task_counts[task_id] > limit:
            metadata_errors.append(
                f"{task_id} has {trial_task_counts[task_id]} attempts, limit is {limit}"
            )
    rate_errors, attempt_rates = _rate_errors(trial_rows)
    distribution_errors.extend(rate_errors)
    candidate_errors, candidate_summary = _tiramisu_candidate_errors(selected_rows)
    distribution_errors.extend(candidate_errors)

    expected_names = {f"episode_{index:06d}" for index in expected_indices}
    file_counts = {
        "parquet": len(list((root / "data" / "chunk-000").glob("episode_*.parquet"))),
        "traces": len(list((root / "meta" / "expert_traces").glob("episode_*.json"))),
        **{
            key: len(list((root / "videos" / "chunk-000" / key).glob("episode_*.mp4")))
            for key in VIDEO_KEYS
        },
    }
    for label, count in file_counts.items():
        if count != TOTAL_EPISODES:
            metadata_errors.append(f"{label} file count {count} != {TOTAL_EPISODES}")
    for directory, suffix in (
        (root / "data" / "chunk-000", ".parquet"),
        (root / "meta" / "expert_traces", ".json"),
        *((root / "videos" / "chunk-000" / key, ".mp4") for key in VIDEO_KEYS),
    ):
        names = {path.stem for path in directory.glob(f"episode_*{suffix}")}
        if names != expected_names:
            metadata_errors.append(f"{directory} episode filenames are not canonical")

    if not metadata_errors and set(episodes) == expected_indices:
        starts: dict[int, int] = {}
        next_frame = 0
        for episode_index in range(TOTAL_EPISODES):
            starts[episode_index] = next_frame
            next_frame += int(episodes[episode_index]["length"])
        if int(info.get("total_frames", -1)) != next_frame:
            metadata_errors.append(
                f"info.json total_frames {info.get('total_frames')} != {next_frame}"
            )
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _validate_episode,
                    root,
                    index,
                    episodes[index],
                    stats[index],
                    checksums[index],
                    selected[index],
                    starts[index],
                ): index
                for index in range(TOTAL_EPISODES)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    episode_reports.append(future.result())
                except Exception as error:  # noqa: BLE001 - retain every worker failure
                    episode_reports.append(
                        {
                            "episode_index": index,
                            "passed": False,
                            "errors": [f"validation worker failed: {error}"],
                        }
                    )
        episode_reports.sort(key=lambda row: int(row["episode_index"]))

    failed_episodes = [row for row in episode_reports if not row["passed"]]
    passed = not metadata_errors and not distribution_errors and not failed_episodes
    return {
        "schema": VALIDATION_SCHEMA,
        "root": str(root),
        "passed": passed,
        "requested_max_workers": max_workers,
        "actual_workers": max_workers if episode_reports else 0,
        "counts": {
            "episodes": len(episode_rows),
            "trials": len(trial_rows),
            "training_videos": sum(file_counts[key] for key in VIDEO_KEYS),
            "files": file_counts,
        },
        "task_counts": dict(sorted(task_counts.items())),
        "attempt_success_rates": attempt_rates,
        "tiramisu_candidate_coverage": candidate_summary,
        "metadata_errors": metadata_errors,
        "distribution_errors": distribution_errors,
        "failed_episode_count": len(failed_episodes),
        "episode_reports": episode_reports,
    }


__all__ = [
    "MAX_VALIDATION_WORKERS",
    "VALIDATION_SCHEMA",
    "validate_collection_dataset",
]
