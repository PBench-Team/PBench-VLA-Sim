"""Frozen-case construction and aggregation for Microwave diversity S2."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from tasks.microwave.batch import (
    DEFAULT_MAX_WORKERS,
    MINIMUM_SUCCESS_RATE,
    default_output_dir,
    run_parallel_probes,
)
from tasks.microwave.catalog import TASKS
from tasks.microwave.config import (
    DOOR_HOOK_X_FROZEN_SCREEN_M,
    DOOR_HOOK_X_SCREEN_M,
    DOOR_PULL_ANGLE_SCREEN_RAD,
    PATH_TEMPLATES,
    MicrowaveEpisodeConfig,
    sample_episode_config,
)

SCREEN_REPEATS = 20
JOINT_RANDOM_CASES = 60
TIRAMISU_CASES_PER_SIDE = 80
LONG_HORIZON_CASES = 60
DRAWER_HOOK_X_SCREEN_M = tuple(value / 1000.0 for value in (-10, -5, 0, 5, 10))
DRAWER_HOOK_X_FROZEN_SCREEN_M = tuple(value / 1000.0 for value in (-5, 0))
JOINT_RANDOM_ATOMS = (
    "open_door",
    "close_door",
    "pull_drawer",
    "push_drawer",
    "turn_knob_left_to_right",
    "turn_knob_right_to_left",
)
LONG_HORIZON_TASK_IDS = tuple(task.task_id for task in TASKS if task.is_long_horizon)


def _single_factor(
    task_id: str,
    seed: int,
    **updates: Any,
) -> MicrowaveEpisodeConfig:
    baseline = sample_episode_config(task_id, seed, "baseline")
    return replace(baseline, seed=seed, profile="robustness", **updates)


def _build_cases(
    *,
    include_rejected_screen_candidates: bool,
    screening_only: bool,
) -> tuple[tuple[MicrowaveEpisodeConfig, ...], tuple[str, ...]]:

    configs: list[MicrowaveEpisodeConfig] = []
    labels: list[str] = []

    def add(config: MicrowaveEpisodeConfig, label: str) -> None:
        configs.append(config)
        labels.append(label)

    for task in TASKS:
        add(
            sample_episode_config(task.task_id, 0, "baseline"),
            f"baseline:{task.task_id}",
        )

    seed = 100_000
    door_hook_offsets = (
        DOOR_HOOK_X_SCREEN_M
        if include_rejected_screen_candidates
        else DOOR_HOOK_X_FROZEN_SCREEN_M
    )
    for offset_m in door_hook_offsets:
        offset_mm = int(round(offset_m * 1000.0))
        for _ in range(SCREEN_REPEATS):
            add(
                _single_factor(
                    "open_door",
                    seed,
                    door_hook_x_offset_m=offset_m,
                ),
                f"screen:open_hook_x_mm:{offset_mm}",
            )
            seed += 1
    for angle_rad in DOOR_PULL_ANGLE_SCREEN_RAD:
        angle_deg = int(round(np.rad2deg(angle_rad)))
        for _ in range(SCREEN_REPEATS):
            add(
                _single_factor(
                    "open_door",
                    seed,
                    door_pull_direction_offset_rad=float(angle_rad),
                ),
                f"screen:open_pull_angle_deg:{angle_deg}",
            )
            seed += 1
    drawer_hook_offsets = (
        DRAWER_HOOK_X_SCREEN_M
        if include_rejected_screen_candidates
        else DRAWER_HOOK_X_FROZEN_SCREEN_M
    )
    for offset_m in drawer_hook_offsets:
        offset_mm = int(round(offset_m * 1000.0))
        for _ in range(SCREEN_REPEATS):
            add(
                _single_factor(
                    "pull_drawer",
                    seed,
                    drawer_hook_x_offset_m=offset_m,
                ),
                f"screen:drawer_hook_x_mm:{offset_mm}",
            )
            seed += 1

    for angle_deg in (20, 35):
        add(
            _single_factor(
                "open_door",
                seed,
                door_hook_transition_rad=float(np.deg2rad(angle_deg)),
            ),
            f"boundary:open_transition_deg:{angle_deg}",
        )
        seed += 1
    for angle_deg in (100, 120):
        add(
            _single_factor(
                "open_door",
                seed,
                door_final_angle_rad=float(np.deg2rad(angle_deg)),
            ),
            f"boundary:open_final_deg:{angle_deg}",
        )
        seed += 1
    for angle_deg in (10, 99, 100, 110, 120, 150):
        baseline = sample_episode_config("close_door", seed, "baseline")
        pose = replace(
            baseline.initial_pose,
            door_angle_rad=float(np.deg2rad(angle_deg)),
        )
        add(
            replace(baseline, seed=seed, profile="robustness", initial_pose=pose),
            f"boundary:close_initial_deg:{angle_deg}",
        )
        seed += 1
    for extension_mm in (95, 108):
        add(
            _single_factor(
                "pull_drawer",
                seed,
                drawer_final_extension_m=extension_mm / 1000.0,
            ),
            f"boundary:pull_final_mm:{extension_mm}",
        )
        seed += 1
    for extension_mm in (15, 95, 108, 110):
        baseline = sample_episode_config("push_drawer", seed, "baseline")
        pose = replace(
            baseline.initial_pose,
            drawer_extension_m=extension_mm / 1000.0,
        )
        add(
            replace(baseline, seed=seed, profile="robustness", initial_pose=pose),
            f"boundary:push_initial_mm:{extension_mm}",
        )
        seed += 1
    for task_id, endpoints in (
        ("turn_knob_left_to_right", (-90, -80)),
        ("turn_knob_right_to_left", (-10, 0)),
    ):
        for angle_deg in endpoints:
            baseline = sample_episode_config(task_id, seed, "baseline")
            pose = replace(
                baseline.initial_pose,
                lever_angle_rad=float(np.deg2rad(angle_deg)),
            )
            add(
                replace(baseline, seed=seed, profile="robustness", initial_pose=pose),
                f"boundary:{task_id}_initial_deg:{angle_deg}",
            )
            seed += 1
    for task_id, endpoints in (
        ("turn_knob_left_to_right", (-10, 0)),
        ("turn_knob_right_to_left", (-90, -80)),
    ):
        for angle_deg in endpoints:
            add(
                _single_factor(
                    task_id,
                    seed,
                    knob_final_angle_rad=float(np.deg2rad(angle_deg)),
                ),
                f"boundary:{task_id}_final_deg:{angle_deg}",
            )
            seed += 1

    if screening_only:
        return tuple(configs), tuple(labels)

    for task_id in JOINT_RANDOM_ATOMS:
        for episode_seed in range(JOINT_RANDOM_CASES):
            add(
                sample_episode_config(task_id, episode_seed, "collection"),
                f"joint_random:{task_id}",
            )

    side_counts: Counter[str] = Counter()
    episode_seed = 0
    while any(
        side_counts[side] < TIRAMISU_CASES_PER_SIDE for side in ("left", "right")
    ):
        config = sample_episode_config(
            "place_tiramisu_in_drawer", episode_seed, "collection"
        )
        assert config.tiramisu is not None
        side = config.tiramisu.requested_side
        if side_counts[side] < TIRAMISU_CASES_PER_SIDE:
            add(config, f"tiramisu_random:{side}")
            side_counts[side] += 1
        episode_seed += 1

    for task_id in LONG_HORIZON_TASK_IDS:
        for episode_seed in range(LONG_HORIZON_CASES):
            add(
                sample_episode_config(task_id, episode_seed, "collection"),
                f"long_random:{task_id}",
            )

    return tuple(configs), tuple(labels)


def build_s2_screen_cases() -> tuple[
    tuple[MicrowaveEpisodeConfig, ...], tuple[str, ...]
]:
    """Build the full candidate screen used to freeze collection intervals."""

    return _build_cases(
        include_rejected_screen_candidates=True,
        screening_only=True,
    )


def build_s2_cases() -> tuple[tuple[MicrowaveEpisodeConfig, ...], tuple[str, ...]]:
    """Build the frozen S2 matrix; rejected screen candidates stay excluded."""

    return _build_cases(
        include_rejected_screen_candidates=False,
        screening_only=False,
    )


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _label_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["case_label"]].append(row)
    result = []
    for label, members in sorted(groups.items()):
        passed = sum(bool(member["passed"]) for member in members)
        rate = passed / len(members)
        minimum = (
            1.0
            if label.startswith(("baseline:", "boundary:"))
            else MINIMUM_SUCCESS_RATE
        )
        result.append(
            {
                "case_label": label,
                "attempts": len(members),
                "passed_attempts": passed,
                "success_rate": rate,
                "minimum_success_rate": minimum,
                "safety_passed": all(member["safety_passed"] for member in members),
                "passed": bool(
                    rate >= minimum
                    and all(member["safety_passed"] for member in members)
                ),
            }
        )
    return result


def _frozen_screen_interval(
    groups: list[dict[str, Any]],
    *,
    label_prefix: str,
    candidate_values_m: tuple[float, ...],
) -> dict[str, Any]:
    rates = {
        int(group["case_label"].rsplit(":", 1)[1]): group
        for group in groups
        if group["case_label"].startswith(label_prefix)
    }
    ordered = sorted(rates)
    baseline_index = ordered.index(0)
    low = high = baseline_index
    while low > 0 and rates[ordered[low - 1]]["passed"]:
        low -= 1
    while high + 1 < len(ordered) and rates[ordered[high + 1]]["passed"]:
        high += 1
    baseline_passed = rates[0]["passed"]
    return {
        "candidate_offsets_mm": [
            int(round(value * 1000.0)) for value in candidate_values_m
        ],
        "validated_offsets_mm": ordered,
        "candidate_results": [rates[value] for value in ordered],
        "baseline_passed": baseline_passed,
        "frozen_interval_mm": (
            [ordered[low], ordered[high]] if baseline_passed else None
        ),
    }


def run_s2_validation(
    output_dir: Path | None = None,
    *,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict[str, Any]:
    configs, labels = build_s2_cases()
    destination = default_output_dir() if output_dir is None else Path(output_dir)
    suite_counts = Counter(label.split(":", 1)[0] for label in labels)
    report = run_parallel_probes(
        destination,
        max_workers=max_workers,
        profile="collection",
        episode_configs=configs,
        case_labels=labels,
        expected_path_templates=PATH_TEMPLATES,
    )
    rows = _read_rows(destination / "results.jsonl")
    groups = _label_groups(rows)
    open_hook_screen = _frozen_screen_interval(
        groups,
        label_prefix="screen:open_hook_x_mm:",
        candidate_values_m=DOOR_HOOK_X_SCREEN_M,
    )
    drawer_hook_screen = _frozen_screen_interval(
        groups,
        label_prefix="screen:drawer_hook_x_mm:",
        candidate_values_m=DRAWER_HOOK_X_SCREEN_M,
    )
    label_checks_passed = all(group["passed"] for group in groups)
    report.update(
        suite_case_count=len(configs),
        suite_category_counts=dict(sorted(suite_counts.items())),
        label_group_metrics=groups,
        open_hook_x_screen=open_hook_screen,
        drawer_hook_x_screen=drawer_hook_screen,
        label_checks_passed=label_checks_passed,
        automatic_checks_passed=bool(
            report["automatic_checks_passed"] and label_checks_passed
        ),
        execution_checks_passed=bool(
            report["automatic_checks_passed"] and label_checks_passed
        ),
        s2_freeze_status="pending_manual_video_review",
    )
    (destination / "suite_manifest.json").write_text(
        json.dumps(
            {
                "case_count": len(configs),
                "category_counts": dict(sorted(suite_counts.items())),
                "screen_repeats": SCREEN_REPEATS,
                "joint_random_cases": JOINT_RANDOM_CASES,
                "tiramisu_cases_per_side": TIRAMISU_CASES_PER_SIDE,
                "long_horizon_cases": LONG_HORIZON_CASES,
                "full_screening_case_count": len(build_s2_screen_cases()[0]),
                "frozen_open_hook_offsets_mm": [
                    int(round(value * 1000.0)) for value in DOOR_HOOK_X_FROZEN_SCREEN_M
                ],
                "frozen_drawer_hook_offsets_mm": [
                    int(round(value * 1000.0))
                    for value in DRAWER_HOOK_X_FROZEN_SCREEN_M
                ],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (destination / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


__all__ = [
    "DRAWER_HOOK_X_SCREEN_M",
    "DRAWER_HOOK_X_FROZEN_SCREEN_M",
    "JOINT_RANDOM_CASES",
    "LONG_HORIZON_CASES",
    "SCREEN_REPEATS",
    "TIRAMISU_CASES_PER_SIDE",
    "build_s2_cases",
    "build_s2_screen_cases",
    "run_s2_validation",
]
