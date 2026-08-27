from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tasks.assets.microwave.model import (
    DRAWER_HANDLE_LOCAL_Y_M,
    DRAWER_OPENING_CENTER_LOCAL_M,
    DRAWER_OPENING_HALF_XY_M,
    MICROWAVE_ROOT_POSITION_M,
    TIRAMISU_HALF_SIZE_M,
)
from tasks.microwave import config as microwave_config
from tasks.microwave.catalog import TASKS
from tasks.microwave.collection_plan import (
    KNOB_INITIAL_MODE,
    PATH_TEMPO_CELLS,
    PATH_TEMPO_QUOTAS,
    PLAN_PATH,
    TASK_MAX_ATTEMPTS,
    TASK_QUOTAS,
    TOTAL_EPISODES,
    TOTAL_MAX_ATTEMPTS,
    config_for_attempt,
    iter_task_slots,
    load_collection_plan,
    validate_plan_assignments,
)
from tasks.microwave.config import (
    DOOR_COLLECTION_RANGE_RAD,
    DOOR_HOOK_TRANSITION_RANGE_RAD,
    DOOR_HOOK_X_FROZEN_SCREEN_M,
    DRAWER_COLLECTION_RANGE_M,
    DRAWER_HOOK_X_COLLECTION_RANGE_M,
    KNOB_LEFT_COLLECTION_RANGE_RAD,
    KNOB_RIGHT_COLLECTION_RANGE_RAD,
    sample_episode_config,
)

EXPECTED_QUOTAS = (20, 25, 22, 23, 30, 24, 20, 40, 40, 40, 40)
EXPECTED_MAX_ATTEMPTS = (40, 50, 44, 46, 60, 48, 40, 80, 80, 80, 80)
EXPECTED_CELL_QUOTAS = (
    (3, 3, 2, 2, 2, 2, 2, 2, 2),
    (2, 2, 3, 3, 3, 3, 3, 3, 3),
    (2, 2, 3, 3, 3, 3, 2, 2, 2),
    (3, 3, 2, 2, 2, 2, 3, 3, 3),
    (3, 3, 3, 3, 4, 4, 4, 3, 3),
    (3, 3, 3, 3, 2, 2, 2, 3, 3),
    (2, 2, 2, 2, 2, 2, 3, 3, 2),
    (5, 5, 5, 4, 4, 4, 4, 4, 5),
    (4, 4, 4, 5, 5, 5, 4, 4, 5),
    (5, 5, 5, 5, 4, 4, 4, 4, 4),
    (4, 4, 4, 4, 5, 5, 5, 5, 4),
)


def _bin_for(value: float, bounds: tuple[float, float], bins: int = 4) -> int:
    normalized = (value - bounds[0]) / (bounds[1] - bounds[0])
    return min(bins - 1, int(normalized * bins))


def test_frozen_plan_has_exact_real_quota_contract() -> None:
    plan = load_collection_plan()
    raw = json.loads(PLAN_PATH.read_text(encoding="utf-8"))

    assert plan.schema == "microwave_collection_plan_v2"
    assert plan.to_dict() == raw
    assert plan.total_episodes == TOTAL_EPISODES == sum(EXPECTED_QUOTAS) == 324
    assert (
        plan.total_max_attempts
        == TOTAL_MAX_ATTEMPTS
        == sum(EXPECTED_MAX_ATTEMPTS)
        == 648
    )
    assert [task.task_id for task in plan.tasks] == [task.task_id for task in TASKS]
    assert tuple(task.episodes for task in plan.tasks) == EXPECTED_QUOTAS
    assert tuple(task.max_attempts for task in plan.tasks) == EXPECTED_MAX_ATTEMPTS
    assert tuple(task.path_tempo_quotas for task in plan.tasks) == EXPECTED_CELL_QUOTAS
    assert tuple(TASK_QUOTAS.values()) == EXPECTED_QUOTAS
    assert tuple(TASK_MAX_ATTEMPTS.values()) == EXPECTED_MAX_ATTEMPTS
    assert tuple(PATH_TEMPO_QUOTAS.values()) == EXPECTED_CELL_QUOTAS
    assert [task.seed_start for task in plan.tasks] == [
        1_000_000 + task.task_index * 10_000 for task in TASKS
    ]


def test_path_tempo_cells_are_exact_per_task_and_globally_balanced() -> None:
    plan = load_collection_plan()
    aggregate: Counter[tuple[str, str]] = Counter()

    for task in plan.tasks:
        slots = iter_task_slots(task.task_id, plan)
        counts = Counter((slot.path_template, slot.tempo_profile) for slot in slots)
        assert [counts[cell] for cell in PATH_TEMPO_CELLS] == list(
            task.path_tempo_quotas
        )
        aggregate.update(counts)

    assert [aggregate[cell] for cell in PATH_TEMPO_CELLS] == [36] * 9
    assert Counter(cell[0] for cell in aggregate.elements()) == {
        "reference": 108,
        "high_clearance": 108,
        "wide_standoff": 108,
    }
    assert Counter(cell[1] for cell in aggregate.elements()) == {
        "p10": 108,
        "p50": 108,
        "p90": 108,
    }


def test_attempt_config_is_deterministic_and_retry_stays_in_the_slot() -> None:
    plan = load_collection_plan()
    first = config_for_attempt("task9", 17, 0, plan)
    repeated = config_for_attempt("task9", 17, 0, plan)
    retry = config_for_attempt("task9", 17, 1, plan)

    assert first == repeated
    assert first.seed == 1_090_017
    assert retry.seed == first.seed + TASK_QUOTAS[first.task_id]
    assert retry.strata == first.strata
    assert retry.path_template == first.path_template
    assert retry.tempo_profile == first.tempo_profile
    assert retry.episode_config != first.episode_config
    assert json.loads(json.dumps(first.to_dict())) == first.to_dict()

    with pytest.raises(ValueError, match="slot_index"):
        config_for_attempt("task9", TASK_QUOTAS[first.task_id], 0, plan)
    with pytest.raises(ValueError, match="retry_index"):
        config_for_attempt("task9", 0, -1, plan)


def test_all_continuous_fields_cover_balanced_strata_and_stay_in_bin() -> None:
    plan = load_collection_plan()
    scalar_bounds = {
        "initial_pose.door_angle_rad": DOOR_COLLECTION_RANGE_RAD,
        "initial_pose.drawer_extension_m": DRAWER_COLLECTION_RANGE_M,
        "door_hook_x_offset_m": (
            DOOR_HOOK_X_FROZEN_SCREEN_M[0],
            DOOR_HOOK_X_FROZEN_SCREEN_M[-1],
        ),
        "door_pull_direction_offset_rad": (
            float(np.deg2rad(-5.0)),
            float(np.deg2rad(5.0)),
        ),
        "door_hook_transition_rad": DOOR_HOOK_TRANSITION_RANGE_RAD,
        "door_final_angle_rad": DOOR_COLLECTION_RANGE_RAD,
        "drawer_hook_x_offset_m": DRAWER_HOOK_X_COLLECTION_RANGE_M,
        "drawer_final_extension_m": DRAWER_COLLECTION_RANGE_M,
    }

    for task in plan.tasks:
        attempts = [
            config_for_attempt(task.task_id, slot.plan_slot, 0, plan)
            for slot in iter_task_slots(task.task_id, plan)
        ]
        for field in task.continuous_fields:
            bins = 8 if field == "tiramisu.initial_yaw_rad" else 4
            field_attempts = [
                attempt for attempt in attempts if field in attempt.strata
            ]
            counts = Counter(int(attempt.strata[field]) for attempt in field_attempts)
            assert set(counts) == set(range(bins))
            assert max(counts.values()) - min(counts.values()) <= 1
            if field == "initial_pose.lever_angle_rad":
                assert len(field_attempts) == 16
                assert counts == {0: 4, 1: 4, 2: 4, 3: 4}
            if field.startswith("tiramisu."):
                continue
            for attempt in field_attempts:
                config = attempt.episode_config
                if field.startswith("initial_pose."):
                    value = getattr(
                        config.initial_pose, field.removeprefix("initial_pose.")
                    )
                else:
                    value = getattr(config, field)
                if field == "initial_pose.lever_angle_rad":
                    bounds = (
                        KNOB_RIGHT_COLLECTION_RANGE_RAD
                        if task.task_index in (8, 9)
                        else KNOB_LEFT_COLLECTION_RANGE_RAD
                    )
                else:
                    bounds = scalar_bounds[field]
                assert _bin_for(value, bounds) == attempt.strata[field]


@pytest.mark.parametrize("task_index", [7, 8, 9, 10])
def test_knob_initial_modes_are_exactly_balanced_and_retry_stable(
    task_index: int,
) -> None:
    plan = load_collection_plan()
    task = plan.tasks[task_index]
    slots = iter_task_slots(task.task_id, plan)

    assert task.knob_initial_mode_quotas == {"exact": 24, "varied": 16}
    assert Counter(slot.strata[KNOB_INITIAL_MODE] for slot in slots) == {
        "exact": 24,
        "varied": 16,
    }
    varied_slots = [
        slot for slot in slots if slot.strata[KNOB_INITIAL_MODE] == "varied"
    ]
    assert Counter(
        slot.strata["initial_pose.lever_angle_rad"] for slot in varied_slots
    ) == {0: 4, 1: 4, 2: 4, 3: 4}

    for cell in PATH_TEMPO_CELLS:
        modes = Counter(
            slot.strata[KNOB_INITIAL_MODE]
            for slot in slots
            if (slot.path_template, slot.tempo_profile) == cell
        )
        assert modes["exact"] in (2, 3)
        assert modes["varied"] in (1, 2)

    starts_right = task_index in (8, 9)
    initial_endpoint = 0.0 if starts_right else -np.pi / 2.0
    final_endpoint = -np.pi / 2.0 if starts_right else 0.0
    varied_bounds = (
        KNOB_RIGHT_COLLECTION_RANGE_RAD
        if starts_right
        else KNOB_LEFT_COLLECTION_RANGE_RAD
    )
    for slot in slots:
        first = config_for_attempt(task.task_id, slot.plan_slot, 0, plan)
        retry = config_for_attempt(task.task_id, slot.plan_slot, 1, plan)
        assert retry.strata == first.strata
        assert first.episode_config.knob_final_angle_rad == pytest.approx(
            final_endpoint
        )
        assert retry.episode_config.knob_final_angle_rad == pytest.approx(
            final_endpoint
        )
        if slot.strata[KNOB_INITIAL_MODE] == "exact":
            assert "initial_pose.lever_angle_rad" not in slot.strata
            assert first.episode_config.initial_pose.lever_angle_rad == pytest.approx(
                initial_endpoint
            )
            assert retry.episode_config.initial_pose.lever_angle_rad == pytest.approx(
                initial_endpoint
            )
        else:
            stratum = int(slot.strata["initial_pose.lever_angle_rad"])
            assert (
                _bin_for(
                    first.episode_config.initial_pose.lever_angle_rad,
                    varied_bounds,
                )
                == stratum
            )
            assert (
                _bin_for(
                    retry.episode_config.initial_pose.lever_angle_rad,
                    varied_bounds,
                )
                == stratum
            )
            assert (
                retry.episode_config.initial_pose.lever_angle_rad
                != first.episode_config.initial_pose.lever_angle_rad
            )
        assert KNOB_INITIAL_MODE not in first.episode_config.to_dict()


def test_inactive_scene_and_action_fields_remain_at_baseline() -> None:
    plan = load_collection_plan()
    scalar_fields = (
        "door_hook_x_offset_m",
        "door_pull_direction_offset_rad",
        "door_hook_transition_rad",
        "door_final_angle_rad",
        "drawer_hook_x_offset_m",
        "drawer_final_extension_m",
        "knob_final_angle_rad",
    )
    pose_fields = (
        "drawer_extension_m",
        "door_angle_rad",
        "lever_angle_rad",
    )

    for task in plan.tasks:
        attempt = config_for_attempt(task.task_id, 0, 0, plan)
        config = attempt.episode_config
        baseline = sample_episode_config(task.task_id, attempt.seed, "baseline")
        active = set(task.continuous_fields)
        assert config.profile == "collection"
        for field in scalar_fields:
            if field not in active:
                assert getattr(config, field) == getattr(baseline, field)
        for field in pose_fields:
            if f"initial_pose.{field}" not in active:
                assert getattr(config.initial_pose, field) == getattr(
                    baseline.initial_pose, field
                )
        if not task.tiramisu_side_quotas:
            assert config.tiramisu is None


@pytest.mark.parametrize("task_index,side_quota", [(4, 15), (10, 20)])
def test_tiramisu_slots_have_exact_categorical_and_geometric_strata(
    task_index: int,
    side_quota: int,
) -> None:
    plan = load_collection_plan()
    task = plan.tasks[task_index]
    attempts = [
        config_for_attempt(task.task_id, slot.plan_slot, 0, plan)
        for slot in iter_task_slots(task.task_id, plan)
    ]

    assert Counter(
        attempt.strata["tiramisu.requested_side"] for attempt in attempts
    ) == {"left": side_quota, "right": side_quota}
    assert Counter(
        attempt.strata["tiramisu.release_x_sign"] for attempt in attempts
    ) == {"negative": side_quota, "positive": side_quota}
    yaw_counts = Counter(
        int(attempt.strata["tiramisu.initial_yaw_rad"]) for attempt in attempts
    )
    assert set(yaw_counts) == set(range(8))
    assert max(yaw_counts.values()) - min(yaw_counts.values()) <= 1

    for attempt in attempts:
        config = attempt.episode_config
        assert config.tiramisu is not None
        tiramisu = config.tiramisu
        yaw = tiramisu.initial_yaw_rad
        assert (
            _bin_for(yaw, (-math.pi, math.pi), 8)
            == attempt.strata["tiramisu.initial_yaw_rad"]
        )
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        half_x = c * TIRAMISU_HALF_SIZE_M[0] + s * TIRAMISU_HALF_SIZE_M[1]
        half_y = s * TIRAMISU_HALF_SIZE_M[0] + c * TIRAMISU_HALF_SIZE_M[1]
        x_bounds, y_bounds = microwave_config.tiramisu_initial_xy_bounds(
            config.initial_pose,
            yaw,
            tiramisu.requested_side,
        )
        assert (
            _bin_for(tiramisu.initial_center_m[0], x_bounds)
            == attempt.strata["tiramisu.initial_x_norm"]
        )
        assert (
            _bin_for(tiramisu.initial_center_m[1], y_bounds)
            == attempt.strata["tiramisu.initial_y_norm"]
        )
        if tiramisu.requested_side == "right":
            drawer_front_y = (
                MICROWAVE_ROOT_POSITION_M[1]
                + DRAWER_HANDLE_LOCAL_Y_M
                - config.initial_pose.drawer_extension_m
            )
            assert (
                drawer_front_y - (tiramisu.initial_center_m[1] + half_y)
                >= microwave_config.TIRAMISU_RIGHT_DRAWER_CLEARANCE_M - 1e-9
            )

        available_x = (
            DRAWER_OPENING_HALF_XY_M[0]
            - half_x
            - microwave_config.TIRAMISU_RELEASE_MARGIN_M
        )
        available_y = (
            DRAWER_OPENING_HALF_XY_M[1]
            - half_y
            - microwave_config.TIRAMISU_RELEASE_MARGIN_M
        )
        drawer_center = np.asarray(MICROWAVE_ROOT_POSITION_M[:2]) + np.array(
            [
                DRAWER_OPENING_CENTER_LOCAL_M[0],
                DRAWER_OPENING_CENTER_LOCAL_M[1]
                - config.initial_pose.drawer_extension_m,
            ]
        )
        release_delta = np.asarray(tiramisu.release_center_xy_m) - drawer_center
        expected_sign = "negative" if release_delta[0] < 0.0 else "positive"
        assert expected_sign == attempt.strata["tiramisu.release_x_sign"]
        assert (
            _bin_for(
                abs(float(release_delta[0])),
                (
                    microwave_config.TIRAMISU_RELEASE_CENTER_EXCLUSION_M,
                    0.35 * available_x,
                ),
            )
            == attempt.strata["tiramisu.release_x_norm"]
        )
        assert (
            _bin_for(
                float(release_delta[1]),
                (-0.85 * available_y, -0.35 * available_y),
            )
            == attempt.strata["tiramisu.release_y_norm"]
        )


def test_plan_loader_rejects_a_quota_change(tmp_path: Path) -> None:
    raw = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    raw["tasks"][0]["max_attempts"] = 41
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="max_attempts must be 40"):
        load_collection_plan(changed)


def test_plan_loader_rejects_a_knob_mode_quota_change(tmp_path: Path) -> None:
    raw = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    raw["tasks"][7]["knob_initial_mode_quotas"] = {"exact": 23, "varied": 17}
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="knob initial mode quotas"):
        load_collection_plan(changed)


def test_assignment_validator_requires_exact_complete_slot_records() -> None:
    plan = load_collection_plan()
    records = [
        config_for_attempt(task.task_id, slot.plan_slot, 0, plan).to_dict()
        for task in plan.tasks
        for slot in iter_task_slots(task.task_id, plan)
    ]
    assert validate_plan_assignments(records, plan=plan) == []

    records[0]["seed"] += 1
    errors = validate_plan_assignments(records[:-1], plan=plan)
    assert "assignment 0: seed does not match the plan" in errors
    assert "collection is missing 1 planned slots" in errors
