"""Parallel strategy-freeze validation for Microwave S3 v2."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from tasks.microwave.batch import (
    MAX_PARALLEL_TASKS,
    MINIMUM_SUCCESS_RATE,
    run_parallel_probes,
)
from tasks.microwave.catalog import TASKS
from tasks.microwave.collection_plan import (
    KNOB_INITIAL_MODE,
    PATH_TEMPO_CELLS,
    PLAN_SCHEMA,
    CollectionSlot,
    config_for_attempt,
    iter_task_slots,
)
from tasks.microwave.config import (
    DOOR_COLLECTION_RANGE_RAD,
    PATH_TEMPLATES,
    MicrowaveEpisodeConfig,
    sample_episode_config,
)

DOOR_BOUNDARY_REPEATS = 20
JOINT_RANDOM_CASES = 60
TIRAMISU_CASES_PER_SIDE = 80
LONG_HORIZON_CASES = 60
KNOB_REGRESSION_MODE_COUNTS = {"exact": 36, "varied": 24}

_JOINT_RANDOM_TASK_IDS = tuple(task.task_id for task in TASKS[:4]) + tuple(
    task.task_id for task in TASKS[7:9]
)
_LONG_HORIZON_TASK_IDS = tuple(task.task_id for task in TASKS if task.is_long_horizon)


def default_output_dir(now: datetime | None = None) -> Path:
    timestamp = (datetime.now() if now is None else now).strftime("%Y%m%d%H%M")
    workspace_root = Path(__file__).resolve().parents[3]
    return (
        workspace_root
        / "artifacts"
        / "tasks"
        / "microwave"
        / f"{timestamp}_diversity_s3_v2"
    )


def _balanced_slot_indices(task_id: str, count: int) -> tuple[int, ...]:
    by_cell: dict[tuple[str, str], list[int]] = defaultdict(list)
    for slot in iter_task_slots(task_id):
        by_cell[(slot.path_template, slot.tempo_profile)].append(slot.plan_slot)
    selected: list[int] = []
    while len(selected) < count:
        progressed = False
        for cell in PATH_TEMPO_CELLS:
            candidates = by_cell[cell]
            if candidates:
                selected.append(candidates.pop(0))
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            raise RuntimeError(f"{task_id}: not enough plan slots for boundary cases")
    return tuple(selected)


def _door_parameter(task_id: str) -> str | None:
    task = next(task for task in TASKS if task.task_id == task_id)
    if "open_door" in task.steps:
        return "final"
    if task.initial_pose.door_angle_rad > 0.0:
        return "initial"
    return None


def _door_boundary_cases() -> tuple[list[MicrowaveEpisodeConfig], list[str]]:
    configs: list[MicrowaveEpisodeConfig] = []
    labels: list[str] = []
    for task in TASKS:
        parameter = _door_parameter(task.task_id)
        if parameter is None:
            continue
        slots = _balanced_slot_indices(task.task_id, DOOR_BOUNDARY_REPEATS)
        for angle_rad in DOOR_COLLECTION_RANGE_RAD:
            angle_deg = int(round(np.rad2deg(angle_rad)))
            for slot_index in slots:
                config = config_for_attempt(
                    task.task_id,
                    slot_index,
                    retry_index=0,
                ).episode_config
                if parameter == "final":
                    config = replace(config, door_final_angle_rad=float(angle_rad))
                else:
                    config = replace(
                        config,
                        initial_pose=replace(
                            config.initial_pose,
                            door_angle_rad=float(angle_rad),
                        ),
                    )
                configs.append(config)
                labels.append(f"door_boundary:{task.task_id}:{parameter}:{angle_deg}")
    return configs, labels


def _balanced_mode_retry_slots(
    mode_slots: list[CollectionSlot],
    *,
    mode: str,
    required: int,
) -> tuple[CollectionSlot, ...]:
    retry_count = required - len(mode_slots)
    if retry_count < 0:
        raise RuntimeError(f"{mode}: required cases are smaller than the frozen slots")

    by_cell: dict[tuple[str, str], list[CollectionSlot]] = defaultdict(list)
    for slot in mode_slots:
        by_cell[(slot.path_template, slot.tempo_profile)].append(slot)
    if mode == "exact":
        target_per_cell, remainder = divmod(required, len(PATH_TEMPO_CELLS))
        if remainder:
            raise RuntimeError("exact knob cases cannot be balanced across cells")
        retries: list[CollectionSlot] = []
        for cell in PATH_TEMPO_CELLS:
            candidates = by_cell[cell]
            needed = target_per_cell - len(candidates)
            if not 0 <= needed <= len(candidates):
                raise RuntimeError(f"exact knob cases cannot balance cell {cell}")
            retries.extend(candidates[:needed])
        if len(retries) != retry_count:
            raise RuntimeError("exact knob retry count does not match the frozen suite")
        return tuple(retries)

    if mode != "varied":
        raise RuntimeError(f"unknown knob initial mode {mode!r}")
    target_per_bin, remainder = divmod(required, 4)
    if remainder:
        raise RuntimeError("varied knob cases cannot be balanced across four bins")
    bin_field = "initial_pose.lever_angle_rad"
    base_bins = Counter(int(slot.strata[bin_field]) for slot in mode_slots)
    retry_bins = {
        bin_index: target_per_bin - base_bins[bin_index] for bin_index in range(4)
    }
    best: tuple[CollectionSlot, ...] | None = None
    for candidates in combinations(mode_slots, retry_count):
        if Counter(int(slot.strata[bin_field]) for slot in candidates) != retry_bins:
            continue
        cell_counts = Counter(
            (slot.path_template, slot.tempo_profile) for slot in mode_slots
        )
        cell_counts.update(
            (slot.path_template, slot.tempo_profile) for slot in candidates
        )
        counts = [cell_counts[cell] for cell in PATH_TEMPO_CELLS]
        if max(counts) - min(counts) > 1:
            continue
        if best is None or tuple(slot.plan_slot for slot in candidates) < tuple(
            slot.plan_slot for slot in best
        ):
            best = candidates
    if best is None:
        raise RuntimeError(
            "varied knob retries cannot balance bins and path/tempo cells"
        )
    return best


def _mode_balanced_planned_cases(
    task_id: str,
    *,
    category: str,
) -> tuple[list[MicrowaveEpisodeConfig], list[str]]:
    slots = iter_task_slots(task_id)
    by_mode: dict[str, list[CollectionSlot]] = defaultdict(list)
    for slot in slots:
        by_mode[str(slot.strata[KNOB_INITIAL_MODE])].append(slot)
    configs: list[MicrowaveEpisodeConfig] = []
    labels: list[str] = []
    for mode, required in KNOB_REGRESSION_MODE_COUNTS.items():
        mode_slots = by_mode[mode]
        if not mode_slots:
            raise RuntimeError(f"{task_id}: no {mode} knob slots")
        retry_slots = _balanced_mode_retry_slots(
            mode_slots,
            mode=mode,
            required=required,
        )
        scheduled = [
            *((slot, 0) for slot in mode_slots),
            *((slot, 1) for slot in retry_slots),
        ]
        for slot, retry_index in scheduled:
            config = config_for_attempt(
                task_id,
                slot.plan_slot,
                retry_index=retry_index,
            ).episode_config
            configs.append(config)
            labels.append(f"{category}:{task_id}:{mode}")
    return configs, labels


def _planned_cycle_cases(
    task_id: str,
    count: int,
    *,
    category: str,
) -> tuple[list[MicrowaveEpisodeConfig], list[str]]:
    slots = iter_task_slots(task_id)
    configs = [
        config_for_attempt(
            task_id,
            slots[ordinal % len(slots)].plan_slot,
            retry_index=ordinal // len(slots),
        ).episode_config
        for ordinal in range(count)
    ]
    return configs, [f"{category}:{task_id}" for _ in configs]


def _tiramisu_cases() -> tuple[list[MicrowaveEpisodeConfig], list[str]]:
    task_id = "place_tiramisu_in_drawer"
    slots = iter_task_slots(task_id)
    by_side: dict[str, list[int]] = defaultdict(list)
    for slot in slots:
        side = str(slot.strata["tiramisu.requested_side"])
        by_side[side].append(slot.plan_slot)
    configs: list[MicrowaveEpisodeConfig] = []
    labels: list[str] = []
    for side in ("left", "right"):
        side_slots = by_side[side]
        for ordinal in range(TIRAMISU_CASES_PER_SIDE):
            slot_index = side_slots[ordinal % len(side_slots)]
            retry_index = ordinal // len(side_slots)
            config = config_for_attempt(
                task_id,
                slot_index,
                retry_index=retry_index,
            ).episode_config
            configs.append(config)
            labels.append(f"tiramisu_random:{side}")
    return configs, labels


def build_s3_v2_cases() -> tuple[tuple[MicrowaveEpisodeConfig, ...], tuple[str, ...]]:
    configs = [sample_episode_config(task.task_id, 0, "baseline") for task in TASKS]
    labels = [f"baseline:{task.task_id}" for task in TASKS]

    boundary_configs, boundary_labels = _door_boundary_cases()
    configs.extend(boundary_configs)
    labels.extend(boundary_labels)

    for task_id in _JOINT_RANDOM_TASK_IDS:
        if task_id.startswith("turn_knob_"):
            sampled, sampled_labels = _mode_balanced_planned_cases(
                task_id,
                category="joint_random",
            )
        else:
            sampled, sampled_labels = _planned_cycle_cases(
                task_id,
                JOINT_RANDOM_CASES,
                category="joint_random",
            )
        configs.extend(sampled)
        labels.extend(sampled_labels)

    tiramisu_configs, tiramisu_labels = _tiramisu_cases()
    configs.extend(tiramisu_configs)
    labels.extend(tiramisu_labels)

    for task_id in _LONG_HORIZON_TASK_IDS:
        task = next(task for task in TASKS if task.task_id == task_id)
        if any(step.startswith("turn_knob_") for step in task.steps):
            sampled, sampled_labels = _mode_balanced_planned_cases(
                task_id,
                category="long_random",
            )
        else:
            sampled, sampled_labels = _planned_cycle_cases(
                task_id,
                LONG_HORIZON_CASES,
                category="long_random",
            )
        configs.extend(sampled)
        labels.extend(sampled_labels)

    return tuple(configs), tuple(labels)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _label_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_label"])].append(row)
    result = []
    for label, members in sorted(grouped.items()):
        passed_attempts = sum(bool(member["passed"]) for member in members)
        success_rate = passed_attempts / len(members)
        minimum_rate = 1.0 if label.startswith("baseline:") else MINIMUM_SUCCESS_RATE
        safety_passed = all(bool(member["safety_passed"]) for member in members)
        result.append(
            {
                "case_label": label,
                "attempts": len(members),
                "passed_attempts": passed_attempts,
                "success_rate": success_rate,
                "minimum_success_rate": minimum_rate,
                "safety_passed": safety_passed,
                "passed": bool(success_rate >= minimum_rate and safety_passed),
            }
        )
    return result


def run_s3_v2_validation(
    output_dir: Path | None = None,
    *,
    max_workers: int = MAX_PARALLEL_TASKS,
) -> dict[str, Any]:
    if not 1 <= max_workers <= MAX_PARALLEL_TASKS:
        raise ValueError(f"max_workers must be in [1, {MAX_PARALLEL_TASKS}]")
    configs, labels = build_s3_v2_cases()
    destination = default_output_dir() if output_dir is None else Path(output_dir)
    report = run_parallel_probes(
        destination,
        max_workers=max_workers,
        profile="collection",
        episode_configs=configs,
        case_labels=labels,
        expected_path_templates=PATH_TEMPLATES,
        video_path_tempo_task_ids=("open_door",),
        stage="diversity_s3_v2",
    )
    groups = _label_groups(_read_rows(destination / "results.jsonl"))
    label_checks_passed = all(group["passed"] for group in groups)
    category_counts = Counter(label.split(":", 1)[0] for label in labels)
    report.update(
        plan_schema=PLAN_SCHEMA,
        suite_case_count=len(configs),
        suite_category_counts=dict(sorted(category_counts.items())),
        label_group_metrics=groups,
        label_checks_passed=label_checks_passed,
        automatic_checks_passed=bool(
            report["automatic_checks_passed"] and label_checks_passed
        ),
        execution_checks_passed=bool(
            report["execution_checks_passed"] and label_checks_passed
        ),
        s3_v2_freeze_status="pending_manual_video_review",
    )
    manifest = {
        "plan_schema": PLAN_SCHEMA,
        "case_count": len(configs),
        "category_counts": dict(sorted(category_counts.items())),
        "door_boundary_degrees": [
            int(round(np.rad2deg(value))) for value in DOOR_COLLECTION_RANGE_RAD
        ],
        "door_boundary_repeats_per_task_endpoint": DOOR_BOUNDARY_REPEATS,
        "joint_random_cases": JOINT_RANDOM_CASES,
        "knob_regression_mode_counts": KNOB_REGRESSION_MODE_COUNTS,
        "tiramisu_cases_per_side": TIRAMISU_CASES_PER_SIDE,
        "long_horizon_cases": LONG_HORIZON_CASES,
        "parallel_workers": max_workers,
    }
    (destination / "suite_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (destination / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


__all__ = [
    "DOOR_BOUNDARY_REPEATS",
    "JOINT_RANDOM_CASES",
    "KNOB_REGRESSION_MODE_COUNTS",
    "LONG_HORIZON_CASES",
    "TIRAMISU_CASES_PER_SIDE",
    "build_s3_v2_cases",
    "default_output_dir",
    "run_s3_v2_validation",
]
