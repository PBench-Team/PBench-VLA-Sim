"""Frozen S3 quotas and deterministic stratified Microwave episode configs."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from tasks.assets.microwave.model import (
    DRAWER_OPENING_CENTER_LOCAL_M,
    DRAWER_OPENING_HALF_XY_M,
    MICROWAVE_ROOT_POSITION_M,
    TIRAMISU_HALF_SIZE_M,
    MicrowavePose,
)
from tasks.microwave import config as microwave_config
from tasks.microwave.catalog import TASKS, get_task
from tasks.microwave.config import (
    DOOR_COLLECTION_RANGE_RAD,
    DOOR_HOOK_TRANSITION_RANGE_RAD,
    DOOR_HOOK_X_FROZEN_SCREEN_M,
    DRAWER_COLLECTION_RANGE_M,
    DRAWER_HOOK_X_COLLECTION_RANGE_M,
    KNOB_LEFT_COLLECTION_RANGE_RAD,
    KNOB_RIGHT_COLLECTION_RANGE_RAD,
    TEMPO_PROFILES,
    MicrowaveEpisodeConfig,
    PathTemplate,
    TempoProfile,
    TiramisuEpisodePose,
    sample_episode_config,
)

PLAN_PATH = Path(__file__).resolve().parent / "data" / "collection_plan.json"
PLAN_SCHEMA = "microwave_collection_plan_v2"
TOTAL_EPISODES = 324
TOTAL_MAX_ATTEMPTS = 648
CONTINUOUS_STRATUM_BINS = 4
SEED_BASE = 1_000_000
TASK_SEED_STRIDE = 10_000

PATH_TEMPO_CELLS: tuple[tuple[PathTemplate, TempoProfile], ...] = (
    ("reference", "p10"),
    ("high_clearance", "p50"),
    ("wide_standoff", "p90"),
    ("reference", "p50"),
    ("high_clearance", "p90"),
    ("wide_standoff", "p10"),
    ("reference", "p90"),
    ("high_clearance", "p10"),
    ("wide_standoff", "p50"),
)

_QUOTA_ROWS = (
    (20, 40, (3, 3, 2, 2, 2, 2, 2, 2, 2)),
    (25, 50, (2, 2, 3, 3, 3, 3, 3, 3, 3)),
    (22, 44, (2, 2, 3, 3, 3, 3, 2, 2, 2)),
    (23, 46, (3, 3, 2, 2, 2, 2, 3, 3, 3)),
    (30, 60, (3, 3, 3, 3, 4, 4, 4, 3, 3)),
    (24, 48, (3, 3, 3, 3, 2, 2, 2, 3, 3)),
    (20, 40, (2, 2, 2, 2, 2, 2, 3, 3, 2)),
    (40, 80, (5, 5, 5, 4, 4, 4, 4, 4, 5)),
    (40, 80, (4, 4, 4, 5, 5, 5, 4, 4, 5)),
    (40, 80, (5, 5, 5, 5, 4, 4, 4, 4, 4)),
    (40, 80, (4, 4, 4, 4, 5, 5, 5, 5, 4)),
)
TASK_QUOTAS: Mapping[str, int] = MappingProxyType(
    {task.task_id: _QUOTA_ROWS[task.task_index][0] for task in TASKS}
)
TASK_MAX_ATTEMPTS: Mapping[str, int] = MappingProxyType(
    {task.task_id: _QUOTA_ROWS[task.task_index][1] for task in TASKS}
)
PATH_TEMPO_QUOTAS: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {task.task_id: _QUOTA_ROWS[task.task_index][2] for task in TASKS}
)

INITIAL_DOOR = "initial_pose.door_angle_rad"
INITIAL_DRAWER = "initial_pose.drawer_extension_m"
INITIAL_KNOB = "initial_pose.lever_angle_rad"
KNOB_INITIAL_MODE = "knob_initial_mode"
DOOR_HOOK_X = "door_hook_x_offset_m"
DOOR_PULL_DIRECTION = "door_pull_direction_offset_rad"
DOOR_TRANSITION = "door_hook_transition_rad"
DOOR_FINAL = "door_final_angle_rad"
DRAWER_HOOK_X = "drawer_hook_x_offset_m"
DRAWER_FINAL = "drawer_final_extension_m"
TIRAMISU_YAW = "tiramisu.initial_yaw_rad"
TIRAMISU_INITIAL_X = "tiramisu.initial_x_norm"
TIRAMISU_INITIAL_Y = "tiramisu.initial_y_norm"
TIRAMISU_RELEASE_X = "tiramisu.release_x_norm"
TIRAMISU_RELEASE_Y = "tiramisu.release_y_norm"
TIRAMISU_SIDE = "tiramisu.requested_side"
TIRAMISU_RELEASE_X_SIGN = "tiramisu.release_x_sign"

KNOB_INITIAL_MODE_QUOTAS: Mapping[str, int] = MappingProxyType(
    {"exact": 24, "varied": 16}
)
_KNOB_TASK_INDEXES = frozenset((7, 8, 9, 10))

_EXPECTED_CONTINUOUS_FIELDS = (
    (DOOR_HOOK_X, DOOR_PULL_DIRECTION, DOOR_TRANSITION, DOOR_FINAL),
    (INITIAL_DOOR,),
    (INITIAL_DOOR, DRAWER_HOOK_X, DRAWER_FINAL),
    (INITIAL_DOOR, INITIAL_DRAWER),
    (
        INITIAL_DOOR,
        INITIAL_DRAWER,
        TIRAMISU_YAW,
        TIRAMISU_INITIAL_X,
        TIRAMISU_INITIAL_Y,
        TIRAMISU_RELEASE_X,
        TIRAMISU_RELEASE_Y,
    ),
    (
        DOOR_HOOK_X,
        DOOR_PULL_DIRECTION,
        DOOR_TRANSITION,
        DOOR_FINAL,
        DRAWER_HOOK_X,
        DRAWER_FINAL,
    ),
    (INITIAL_DOOR, INITIAL_DRAWER),
    (INITIAL_KNOB,),
    (INITIAL_KNOB,),
    (
        INITIAL_KNOB,
        DOOR_HOOK_X,
        DOOR_PULL_DIRECTION,
        DOOR_TRANSITION,
        DOOR_FINAL,
        DRAWER_HOOK_X,
        DRAWER_FINAL,
    ),
    (
        INITIAL_DOOR,
        INITIAL_DRAWER,
        INITIAL_KNOB,
        TIRAMISU_YAW,
        TIRAMISU_INITIAL_X,
        TIRAMISU_INITIAL_Y,
        TIRAMISU_RELEASE_X,
        TIRAMISU_RELEASE_Y,
    ),
)


@dataclass(frozen=True)
class MicrowaveCollectionTaskPlan:
    task_index: int
    task_id: str
    instruction: str
    episodes: int
    max_attempts: int
    seed_start: int
    path_tempo_quotas: tuple[int, ...]
    continuous_fields: tuple[str, ...]
    knob_initial_mode_quotas: Mapping[str, int]
    tiramisu_side_quotas: Mapping[str, int]
    tiramisu_yaw_bins: int | None
    tiramisu_release_x_sign_quotas: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "task_index": self.task_index,
            "task_id": self.task_id,
            "episodes": self.episodes,
            "max_attempts": self.max_attempts,
            "path_tempo_quotas": list(self.path_tempo_quotas),
            "continuous_fields": list(self.continuous_fields),
        }
        if self.knob_initial_mode_quotas:
            result["knob_initial_mode_quotas"] = dict(self.knob_initial_mode_quotas)
        if self.tiramisu_side_quotas:
            result["tiramisu"] = {
                "side_quotas": dict(self.tiramisu_side_quotas),
                "yaw_bins": self.tiramisu_yaw_bins,
                "release_x_sign_quotas": dict(self.tiramisu_release_x_sign_quotas),
            }
        return result


@dataclass(frozen=True)
class MicrowaveCollectionPlan:
    schema: str
    profile: str
    total_episodes: int
    total_max_attempts: int
    continuous_stratum_bins: int
    tasks: tuple[MicrowaveCollectionTaskPlan, ...]
    tiramisu_acceptance: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task": "microwave",
            "profile": self.profile,
            "total_episodes": self.total_episodes,
            "total_max_attempts": self.total_max_attempts,
            "continuous_stratum_bins": self.continuous_stratum_bins,
            "seed": {
                "base": SEED_BASE,
                "task_stride": TASK_SEED_STRIDE,
                "retry_formula": ("seed_start + plan_slot + retry_index * task_quota"),
            },
            "path_tempo_cells": [
                {"path_template": path, "tempo_profile": tempo}
                for path, tempo in PATH_TEMPO_CELLS
            ],
            "tasks": [task.to_dict() for task in self.tasks],
            "tiramisu_acceptance": dict(self.tiramisu_acceptance),
        }


@dataclass(frozen=True)
class CollectionSlot:
    task_index: int
    task_id: str
    plan_slot: int
    global_slot: int
    path_template: PathTemplate
    tempo_profile: TempoProfile
    strata: Mapping[str, int | str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_index": self.task_index,
            "task_id": self.task_id,
            "plan_slot": self.plan_slot,
            "global_slot": self.global_slot,
            "path_template": self.path_template,
            "tempo_profile": self.tempo_profile,
            "strata": dict(self.strata),
        }


@dataclass(frozen=True)
class PlannedEpisodeConfig:
    task_index: int
    task_id: str
    plan_slot: int
    global_slot: int
    retry_index: int
    seed: int
    path_template: PathTemplate
    tempo_profile: TempoProfile
    strata: Mapping[str, int | str]
    episode_config: MicrowaveEpisodeConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_index": self.task_index,
            "task_id": self.task_id,
            "plan_slot": self.plan_slot,
            "global_slot": self.global_slot,
            "retry_index": self.retry_index,
            "seed": self.seed,
            "path_template": self.path_template,
            "tempo_profile": self.tempo_profile,
            "strata": dict(self.strata),
            "episode_config": self.episode_config.to_dict(),
        }


def _validate_raw_plan(raw: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    expected_header = {
        "schema": PLAN_SCHEMA,
        "task": "microwave",
        "profile": "collection",
        "total_episodes": TOTAL_EPISODES,
        "total_max_attempts": TOTAL_MAX_ATTEMPTS,
        "continuous_stratum_bins": CONTINUOUS_STRATUM_BINS,
    }
    for name, expected in expected_header.items():
        if raw.get(name) != expected:
            errors.append(f"{name} must be {expected!r}")

    seed = raw.get("seed")
    expected_seed = {
        "base": SEED_BASE,
        "task_stride": TASK_SEED_STRIDE,
        "retry_formula": "seed_start + plan_slot + retry_index * task_quota",
    }
    if seed != expected_seed:
        errors.append(f"seed contract does not match {PLAN_SCHEMA}")

    cells = raw.get("path_tempo_cells")
    actual_cells = (
        tuple((row.get("path_template"), row.get("tempo_profile")) for row in cells)
        if isinstance(cells, list) and all(isinstance(row, dict) for row in cells)
        else ()
    )
    if actual_cells != PATH_TEMPO_CELLS:
        errors.append("path_tempo_cells must match the frozen nine-cell order")

    rows = raw.get("tasks")
    if not isinstance(rows, list):
        return [*errors, "tasks must be a list"]
    if [row.get("task_id") for row in rows if isinstance(row, dict)] != [
        task.task_id for task in TASKS
    ]:
        errors.append("tasks must match the canonical eleven-task catalog in order")
    if len(rows) != len(TASKS):
        return errors

    for task, row in zip(TASKS, rows, strict=True):
        if not isinstance(row, dict):
            errors.append(f"task{task.task_index} must be an object")
            continue
        tag = task.task_id
        expected_quota, expected_attempts, expected_cells = _QUOTA_ROWS[task.task_index]
        if row.get("task_index") != task.task_index:
            errors.append(f"{tag}: task_index must be {task.task_index}")
        if row.get("episodes") != expected_quota:
            errors.append(f"{tag}: episodes must be {expected_quota}")
        if row.get("max_attempts") != expected_attempts:
            errors.append(f"{tag}: max_attempts must be {expected_attempts}")
        if tuple(row.get("path_tempo_quotas", ())) != expected_cells:
            errors.append(f"{tag}: path_tempo_quotas do not match the frozen plan")
        if (
            tuple(row.get("continuous_fields", ()))
            != _EXPECTED_CONTINUOUS_FIELDS[task.task_index]
        ):
            errors.append(f"{tag}: continuous_fields do not match task semantics")
        expected_knob_modes = (
            dict(KNOB_INITIAL_MODE_QUOTAS)
            if task.task_index in _KNOB_TASK_INDEXES
            else None
        )
        if row.get("knob_initial_mode_quotas") != expected_knob_modes:
            errors.append(
                f"{tag}: knob initial mode quotas do not match the frozen plan"
            )
        tiramisu = row.get("tiramisu")
        if task.task_index in (4, 10):
            half = expected_quota // 2
            expected_tiramisu = {
                "side_quotas": {"left": half, "right": half},
                "yaw_bins": 8,
                "release_x_sign_quotas": {"negative": half, "positive": half},
            }
            if tiramisu != expected_tiramisu:
                errors.append(f"{tag}: tiramisu quotas do not match the frozen plan")
        elif tiramisu is not None:
            errors.append(f"{tag}: tiramisu quotas are not allowed")

    expected_acceptance = {
        "minimum_distinct_candidate_ids": 8,
        "minimum_axis_fraction": 0.2,
        "minimum_fixed_jaw_side_fraction": 0.2,
        "episode_regrasp_allowed": False,
    }
    if raw.get("tiramisu_acceptance") != expected_acceptance:
        errors.append("tiramisu_acceptance does not match the frozen plan")
    return errors


def load_collection_plan(path: Path = PLAN_PATH) -> MicrowaveCollectionPlan:
    """Load and strictly validate the frozen S3 collection contract."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    errors = _validate_raw_plan(raw)
    if errors:
        raise ValueError("; ".join(errors))
    tasks: list[MicrowaveCollectionTaskPlan] = []
    for row, spec in zip(raw["tasks"], TASKS, strict=True):
        tiramisu = row.get("tiramisu") or {}
        tasks.append(
            MicrowaveCollectionTaskPlan(
                task_index=spec.task_index,
                task_id=spec.task_id,
                instruction=spec.instruction,
                episodes=int(row["episodes"]),
                max_attempts=int(row["max_attempts"]),
                seed_start=SEED_BASE + spec.task_index * TASK_SEED_STRIDE,
                path_tempo_quotas=tuple(
                    int(value) for value in row["path_tempo_quotas"]
                ),
                continuous_fields=tuple(
                    str(value) for value in row["continuous_fields"]
                ),
                knob_initial_mode_quotas=MappingProxyType(
                    {
                        str(key): int(value)
                        for key, value in row.get(
                            "knob_initial_mode_quotas", {}
                        ).items()
                    }
                ),
                tiramisu_side_quotas=MappingProxyType(
                    {
                        str(key): int(value)
                        for key, value in tiramisu.get("side_quotas", {}).items()
                    }
                ),
                tiramisu_yaw_bins=(
                    None if "yaw_bins" not in tiramisu else int(tiramisu["yaw_bins"])
                ),
                tiramisu_release_x_sign_quotas=MappingProxyType(
                    {
                        str(key): int(value)
                        for key, value in tiramisu.get(
                            "release_x_sign_quotas", {}
                        ).items()
                    }
                ),
            )
        )
    plan = MicrowaveCollectionPlan(
        schema=str(raw["schema"]),
        profile=str(raw["profile"]),
        total_episodes=int(raw["total_episodes"]),
        total_max_attempts=int(raw["total_max_attempts"]),
        continuous_stratum_bins=int(raw["continuous_stratum_bins"]),
        tasks=tuple(tasks),
        tiramisu_acceptance=MappingProxyType(dict(raw["tiramisu_acceptance"])),
    )
    distribution_errors = _validate_slot_distributions(plan)
    if distribution_errors:
        raise ValueError("; ".join(distribution_errors))
    return plan


def get_task_plan(
    task_id: str | int,
    plan: MicrowaveCollectionPlan | None = None,
) -> MicrowaveCollectionTaskPlan:
    active_plan = load_collection_plan() if plan is None else plan
    canonical = get_task(task_id).task_id
    for task in active_plan.tasks:
        if task.task_id == canonical:
            return task
    raise ValueError(f"collection plan has no microwave task {task_id!r}")


def _entropy(*parts: object) -> int:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


@cache
def _slot_ranks(task_id: str, episodes: int, stream: str) -> tuple[int, ...]:
    permutation = np.random.default_rng(
        _entropy(PLAN_SCHEMA, task_id, stream)
    ).permutation(episodes)
    ranks = [0] * episodes
    for rank, plan_slot in enumerate(permutation):
        ranks[int(plan_slot)] = rank
    return tuple(ranks)


def _stratum_for_slot(
    task: MicrowaveCollectionTaskPlan,
    plan_slot: int,
    stream: str,
    bins: int,
) -> int:
    return _slot_ranks(task.task_id, task.episodes, stream)[plan_slot] % bins


def _category_for_slot(
    task: MicrowaveCollectionTaskPlan,
    plan_slot: int,
    stream: str,
    quotas: Mapping[str, int],
) -> str:
    rank = _slot_ranks(task.task_id, task.episodes, stream)[plan_slot]
    cursor = 0
    for name, quota in quotas.items():
        cursor += quota
        if rank < cursor:
            return name
    raise RuntimeError(f"{task.task_id}: categorical quotas do not cover all slots")


def _knob_assignments_for_slots(
    task: MicrowaveCollectionTaskPlan,
) -> dict[int, tuple[str, int | None]]:
    if not task.knob_initial_mode_quotas:
        return {}
    exact_quota = task.knob_initial_mode_quotas["exact"]
    varied_quota = task.knob_initial_mode_quotas["varied"]
    if exact_quota + varied_quota != task.episodes:
        raise RuntimeError(f"{task.task_id}: knob mode quotas do not cover all slots")
    if (
        not len(task.path_tempo_quotas)
        <= varied_quota
        <= sum(quota - 1 for quota in task.path_tempo_quotas)
    ):
        raise RuntimeError(
            f"{task.task_id}: knob modes cannot cover every path/tempo cell"
        )

    varied_per_cell = [1] * len(task.path_tempo_quotas)
    extra_varied = varied_quota - len(varied_per_cell)
    balanced_cell_order = sorted(
        range(len(task.path_tempo_quotas)),
        key=lambda cell_index: (
            -task.path_tempo_quotas[cell_index],
            _entropy(PLAN_SCHEMA, task.task_id, KNOB_INITIAL_MODE, cell_index),
        ),
    )
    for cell_index in balanced_cell_order[:extra_varied]:
        varied_per_cell[cell_index] += 1

    assignments: dict[int, tuple[str, int | None]] = {}
    cursor = 0
    for cell_index, (cell_quota, cell_varied) in enumerate(
        zip(task.path_tempo_quotas, varied_per_cell, strict=True)
    ):
        cell_slots = range(cursor, cursor + cell_quota)
        varied_slots = set(
            sorted(
                cell_slots,
                key=lambda plan_slot: _entropy(
                    PLAN_SCHEMA,
                    task.task_id,
                    KNOB_INITIAL_MODE,
                    cell_index,
                    plan_slot,
                ),
            )[:cell_varied]
        )
        for plan_slot in cell_slots:
            assignments[plan_slot] = (
                ("varied", None) if plan_slot in varied_slots else ("exact", None)
            )
        cursor += cell_quota

    varied_slots = sorted(
        (plan_slot for plan_slot, (mode, _) in assignments.items() if mode == "varied"),
        key=lambda plan_slot: _entropy(
            PLAN_SCHEMA, task.task_id, INITIAL_KNOB, plan_slot
        ),
    )
    for rank, plan_slot in enumerate(varied_slots):
        assignments[plan_slot] = ("varied", rank % CONTINUOUS_STRATUM_BINS)
    return assignments


def iter_task_slots(
    task_id: str | int,
    plan: MicrowaveCollectionPlan | None = None,
) -> tuple[CollectionSlot, ...]:
    """Return all zero-based plan slots for one task in merge order."""

    active_plan = load_collection_plan() if plan is None else plan
    task = get_task_plan(task_id, active_plan)
    global_start = sum(row.episodes for row in active_plan.tasks[: task.task_index])
    cell_by_slot: list[int] = []
    for cell_index, quota in enumerate(task.path_tempo_quotas):
        cell_by_slot.extend([cell_index] * quota)
    knob_assignments = _knob_assignments_for_slots(task)
    slots = []
    for plan_slot, cell_index in enumerate(cell_by_slot):
        strata: dict[str, int | str] = {}
        knob_mode, knob_stratum = knob_assignments.get(plan_slot, ("", None))
        if knob_mode:
            strata[KNOB_INITIAL_MODE] = knob_mode
        for field in task.continuous_fields:
            if field == INITIAL_KNOB:
                if knob_mode == "exact":
                    continue
                if knob_stratum is None:
                    raise RuntimeError(
                        f"{task.task_id}: varied knob slot is missing a stratum"
                    )
                strata[field] = knob_stratum
                continue
            bins = (
                task.tiramisu_yaw_bins
                if field == TIRAMISU_YAW
                else CONTINUOUS_STRATUM_BINS
            )
            if bins is None:
                raise RuntimeError(f"{task.task_id}: missing yaw-bin contract")
            strata[field] = _stratum_for_slot(task, plan_slot, field, bins)
        if task.tiramisu_side_quotas:
            strata[TIRAMISU_SIDE] = _category_for_slot(
                task,
                plan_slot,
                TIRAMISU_SIDE,
                task.tiramisu_side_quotas,
            )
            strata[TIRAMISU_RELEASE_X_SIGN] = _category_for_slot(
                task,
                plan_slot,
                TIRAMISU_RELEASE_X_SIGN,
                task.tiramisu_release_x_sign_quotas,
            )
        path_template, tempo_profile = PATH_TEMPO_CELLS[cell_index]
        slots.append(
            CollectionSlot(
                task_index=task.task_index,
                task_id=task.task_id,
                plan_slot=plan_slot,
                global_slot=global_start + plan_slot,
                path_template=path_template,
                tempo_profile=tempo_profile,
                strata=MappingProxyType(strata),
            )
        )
    return tuple(slots)


def _validate_slot_distributions(plan: MicrowaveCollectionPlan) -> list[str]:
    errors: list[str] = []
    aggregate_cells: Counter[tuple[str, str]] = Counter()
    for task in plan.tasks:
        slots = iter_task_slots(task.task_id, plan)
        if len(slots) != task.episodes:
            errors.append(f"{task.task_id}: slot count does not match quota")
            continue
        actual_cells = Counter(
            (slot.path_template, slot.tempo_profile) for slot in slots
        )
        expected_cells = {
            cell: quota
            for cell, quota in zip(
                PATH_TEMPO_CELLS, task.path_tempo_quotas, strict=True
            )
        }
        if actual_cells != expected_cells:
            errors.append(f"{task.task_id}: path/tempo distribution is invalid")
        aggregate_cells.update(actual_cells)
        for field in task.continuous_fields:
            if field == INITIAL_KNOB and task.knob_initial_mode_quotas:
                slots_with_field = [slot for slot in slots if field in slot.strata]
                counts = Counter(int(slot.strata[field]) for slot in slots_with_field)
                if counts != Counter({0: 4, 1: 4, 2: 4, 3: 4}):
                    errors.append(
                        f"{task.task_id}: varied knob strata must contain four per bin"
                    )
                continue
            bins = (
                task.tiramisu_yaw_bins
                if field == TIRAMISU_YAW
                else CONTINUOUS_STRATUM_BINS
            )
            counts = Counter(int(slot.strata[field]) for slot in slots)
            if bins is None or set(counts) != set(range(bins)):
                errors.append(f"{task.task_id}: {field} does not cover every stratum")
            elif max(counts.values()) - min(counts.values()) > 1:
                errors.append(f"{task.task_id}: {field} strata differ by more than one")
        if task.knob_initial_mode_quotas:
            mode_counts = Counter(str(slot.strata[KNOB_INITIAL_MODE]) for slot in slots)
            if mode_counts != task.knob_initial_mode_quotas:
                errors.append(f"{task.task_id}: knob initial mode quotas are invalid")
            for cell in PATH_TEMPO_CELLS:
                cell_modes = Counter(
                    str(slot.strata[KNOB_INITIAL_MODE])
                    for slot in slots
                    if (slot.path_template, slot.tempo_profile) == cell
                )
                if not (
                    cell_modes["exact"] in (2, 3) and cell_modes["varied"] in (1, 2)
                ):
                    errors.append(
                        f"{task.task_id}: knob modes are not balanced in {cell}"
                    )
        for field, quotas in (
            (TIRAMISU_SIDE, task.tiramisu_side_quotas),
            (TIRAMISU_RELEASE_X_SIGN, task.tiramisu_release_x_sign_quotas),
        ):
            if quotas and Counter(str(slot.strata[field]) for slot in slots) != quotas:
                errors.append(f"{task.task_id}: {field} quotas are invalid")
    if any(aggregate_cells[cell] != 36 for cell in PATH_TEMPO_CELLS):
        errors.append("each global path/tempo cell must contain exactly 36 episodes")
    return errors


def _stable_unit(task_id: str, seed: int, field: str) -> float:
    value = _entropy(PLAN_SCHEMA, task_id, seed, field, "jitter")
    return (value + 0.5) / 2**64


def _sample_stratum(
    task_id: str,
    seed: int,
    field: str,
    stratum: int,
    bins: int,
    bounds: tuple[float, float],
) -> float:
    unit = (stratum + _stable_unit(task_id, seed, field)) / bins
    return float(bounds[0] + unit * (bounds[1] - bounds[0]))


def _field_bounds(task_id: str, field: str) -> tuple[float, float]:
    spec = get_task(task_id)
    starts_right = spec.steps[0] == "turn_knob_right_to_left"
    if field == INITIAL_DOOR or field == DOOR_FINAL:
        return DOOR_COLLECTION_RANGE_RAD
    if field == INITIAL_DRAWER or field == DRAWER_FINAL:
        return DRAWER_COLLECTION_RANGE_M
    if field == INITIAL_KNOB:
        return (
            KNOB_RIGHT_COLLECTION_RANGE_RAD
            if starts_right
            else KNOB_LEFT_COLLECTION_RANGE_RAD
        )
    if field == DOOR_HOOK_X:
        return (DOOR_HOOK_X_FROZEN_SCREEN_M[0], DOOR_HOOK_X_FROZEN_SCREEN_M[-1])
    if field == DOOR_PULL_DIRECTION:
        return (float(np.deg2rad(-5.0)), float(np.deg2rad(5.0)))
    if field == DOOR_TRANSITION:
        return DOOR_HOOK_TRANSITION_RANGE_RAD
    if field == DRAWER_HOOK_X:
        return DRAWER_HOOK_X_COLLECTION_RANGE_M
    raise ValueError(f"{task_id}: no scalar bounds for {field!r}")


def _sample_tiramisu_for_slot(
    task: MicrowaveCollectionTaskPlan,
    slot: CollectionSlot,
    seed: int,
    pose: MicrowavePose,
) -> TiramisuEpisodePose:
    yaw = _sample_stratum(
        task.task_id,
        seed,
        TIRAMISU_YAW,
        int(slot.strata[TIRAMISU_YAW]),
        int(task.tiramisu_yaw_bins or 0),
        (-math.pi, math.pi),
    )
    side = str(slot.strata[TIRAMISU_SIDE])
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    projected_half_x = c * TIRAMISU_HALF_SIZE_M[0] + s * TIRAMISU_HALF_SIZE_M[1]
    projected_half_y = s * TIRAMISU_HALF_SIZE_M[0] + c * TIRAMISU_HALF_SIZE_M[1]
    initial_x_bounds, initial_y_bounds = microwave_config.tiramisu_initial_xy_bounds(
        pose,
        yaw,
        side,  # type: ignore[arg-type]
    )
    initial_x_norm = _sample_stratum(
        task.task_id,
        seed,
        TIRAMISU_INITIAL_X,
        int(slot.strata[TIRAMISU_INITIAL_X]),
        CONTINUOUS_STRATUM_BINS,
        (0.0, 1.0),
    )
    initial_y_norm = _sample_stratum(
        task.task_id,
        seed,
        TIRAMISU_INITIAL_Y,
        int(slot.strata[TIRAMISU_INITIAL_Y]),
        CONTINUOUS_STRATUM_BINS,
        (0.0, 1.0),
    )
    initial_center = (
        float(initial_x_bounds[0] + initial_x_norm * np.ptp(initial_x_bounds)),
        float(initial_y_bounds[0] + initial_y_norm * np.ptp(initial_y_bounds)),
        float(TIRAMISU_HALF_SIZE_M[2] + 0.0005),
    )

    available_x = (
        DRAWER_OPENING_HALF_XY_M[0]
        - projected_half_x
        - microwave_config.TIRAMISU_RELEASE_MARGIN_M
    )
    available_y = (
        DRAWER_OPENING_HALF_XY_M[1]
        - projected_half_y
        - microwave_config.TIRAMISU_RELEASE_MARGIN_M
    )
    if available_x <= 0.0 or available_y <= 0.0:
        raise ValueError("tiramisu cannot fit in the drawer with the requested yaw")
    release_x_norm = _sample_stratum(
        task.task_id,
        seed,
        TIRAMISU_RELEASE_X,
        int(slot.strata[TIRAMISU_RELEASE_X]),
        CONTINUOUS_STRATUM_BINS,
        (0.0, 1.0),
    )
    release_y_norm = _sample_stratum(
        task.task_id,
        seed,
        TIRAMISU_RELEASE_Y,
        int(slot.strata[TIRAMISU_RELEASE_Y]),
        CONTINUOUS_STRATUM_BINS,
        (0.0, 1.0),
    )
    release_x_magnitude_bounds = (
        microwave_config.TIRAMISU_RELEASE_CENTER_EXCLUSION_M,
        0.35 * available_x,
    )
    release_y_bounds = (-0.85 * available_y, -0.35 * available_y)
    release_x_magnitude = float(
        release_x_magnitude_bounds[0]
        + release_x_norm * np.ptp(release_x_magnitude_bounds)
    )
    release_y_offset = float(
        release_y_bounds[0] + release_y_norm * np.ptp(release_y_bounds)
    )
    release_sign = -1.0 if slot.strata[TIRAMISU_RELEASE_X_SIGN] == "negative" else 1.0
    drawer_center = np.asarray(MICROWAVE_ROOT_POSITION_M[:2], dtype=float) + np.array(
        [
            DRAWER_OPENING_CENTER_LOCAL_M[0],
            DRAWER_OPENING_CENTER_LOCAL_M[1] - pose.drawer_extension_m,
        ]
    )
    return TiramisuEpisodePose(
        initial_center_m=initial_center,
        initial_yaw_rad=yaw,
        release_center_xy_m=(
            float(drawer_center[0] + release_sign * release_x_magnitude),
            float(drawer_center[1] + release_y_offset),
        ),
        requested_side=side,  # type: ignore[arg-type]
    )


def config_for_attempt(
    task_id: str | int,
    slot_index: int,
    retry_index: int = 0,
    plan: MicrowaveCollectionPlan | None = None,
) -> PlannedEpisodeConfig:
    """Materialize one collection config while preserving its slot strata."""

    if not isinstance(slot_index, int) or isinstance(slot_index, bool):
        raise TypeError("slot_index must be an integer")
    if not isinstance(retry_index, int) or isinstance(retry_index, bool):
        raise TypeError("retry_index must be an integer")
    if retry_index < 0:
        raise ValueError("retry_index must be non-negative")
    active_plan = load_collection_plan() if plan is None else plan
    task = get_task_plan(task_id, active_plan)
    if not 0 <= slot_index < task.episodes:
        raise ValueError(
            f"slot_index must be in [0, {task.episodes}) for {task.task_id}"
        )
    slot = iter_task_slots(task.task_id, active_plan)[slot_index]
    seed = task.seed_start + slot_index + retry_index * task.episodes
    baseline = sample_episode_config(task.task_id, seed, "baseline")
    pose = baseline.initial_pose
    scalar_updates: dict[str, float] = {}
    pose_updates: dict[str, float] = {}
    for field in task.continuous_fields:
        if field.startswith("tiramisu."):
            continue
        if field == INITIAL_KNOB and slot.strata[KNOB_INITIAL_MODE] == "exact":
            continue
        value = _sample_stratum(
            task.task_id,
            seed,
            field,
            int(slot.strata[field]),
            CONTINUOUS_STRATUM_BINS,
            _field_bounds(task.task_id, field),
        )
        if field.startswith("initial_pose."):
            pose_updates[field.removeprefix("initial_pose.")] = value
        else:
            scalar_updates[field] = value
    if pose_updates:
        pose = replace(pose, **pose_updates)
    tiramisu = (
        _sample_tiramisu_for_slot(task, slot, seed, pose)
        if task.tiramisu_side_quotas
        else None
    )
    tempo_index = TEMPO_PROFILES.index(slot.tempo_profile)
    tempo_scale = microwave_config._TEMPO_SCALE_BY_TASK[task.task_id][tempo_index]
    episode_config = replace(
        baseline,
        seed=seed,
        profile="collection",
        initial_pose=pose,
        path_template=slot.path_template,
        tempo_profile=slot.tempo_profile,
        tempo_scale=tempo_scale,
        tiramisu=tiramisu,
        **scalar_updates,
    )
    return PlannedEpisodeConfig(
        task_index=task.task_index,
        task_id=task.task_id,
        plan_slot=slot.plan_slot,
        global_slot=slot.global_slot,
        retry_index=retry_index,
        seed=seed,
        path_template=slot.path_template,
        tempo_profile=slot.tempo_profile,
        strata=slot.strata,
        episode_config=episode_config,
    )


def validate_plan_assignments(
    assignments: Iterable[PlannedEpisodeConfig | Mapping[str, Any]],
    *,
    require_complete: bool = True,
    plan: MicrowaveCollectionPlan | None = None,
) -> list[str]:
    """Validate persisted slot records against their deterministic configs."""

    active_plan = load_collection_plan() if plan is None else plan
    expected_keys = {
        (task.task_id, slot.plan_slot)
        for task in active_plan.tasks
        for slot in iter_task_slots(task.task_id, active_plan)
    }
    seen: set[tuple[str, int]] = set()
    errors: list[str] = []
    for index, value in enumerate(assignments):
        row = (
            value.to_dict() if isinstance(value, PlannedEpisodeConfig) else dict(value)
        )
        try:
            task_id = get_task(row["task_id"]).task_id
            plan_slot = int(row["plan_slot"])
            retry_index = int(row["retry_index"])
            expected = config_for_attempt(
                task_id,
                plan_slot,
                retry_index,
                active_plan,
            ).to_dict()
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"assignment {index}: {error}")
            continue
        key = (task_id, plan_slot)
        if key in seen:
            errors.append(f"assignment {index}: duplicate slot {task_id}/{plan_slot}")
        seen.add(key)
        for field in (
            "task_index",
            "task_id",
            "plan_slot",
            "global_slot",
            "retry_index",
            "seed",
            "path_template",
            "tempo_profile",
            "strata",
        ):
            raw_value = row.get(field)
            actual = (
                dict(raw_value)
                if field == "strata" and isinstance(raw_value, Mapping)
                else raw_value
            )
            if actual != expected[field]:
                errors.append(f"assignment {index}: {field} does not match the plan")
        episode_config = row.get("episode_config")
        if isinstance(episode_config, MicrowaveEpisodeConfig):
            episode_config = episode_config.to_dict()
        if episode_config != expected["episode_config"]:
            errors.append(f"assignment {index}: episode_config does not match the plan")
    if require_complete:
        missing = expected_keys - seen
        unexpected = seen - expected_keys
        if missing:
            errors.append(f"collection is missing {len(missing)} planned slots")
        if unexpected:
            errors.append(f"collection contains {len(unexpected)} unknown slots")
    return errors


__all__ = [
    "CONTINUOUS_STRATUM_BINS",
    "KNOB_INITIAL_MODE",
    "KNOB_INITIAL_MODE_QUOTAS",
    "PATH_TEMPO_CELLS",
    "PATH_TEMPO_QUOTAS",
    "PLAN_PATH",
    "PLAN_SCHEMA",
    "SEED_BASE",
    "TASK_MAX_ATTEMPTS",
    "TASK_QUOTAS",
    "TASK_SEED_STRIDE",
    "TOTAL_EPISODES",
    "TOTAL_MAX_ATTEMPTS",
    "CollectionSlot",
    "MicrowaveCollectionPlan",
    "MicrowaveCollectionTaskPlan",
    "PlannedEpisodeConfig",
    "config_for_attempt",
    "get_task_plan",
    "iter_task_slots",
    "load_collection_plan",
    "validate_plan_assignments",
]
