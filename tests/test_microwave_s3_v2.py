from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from tasks.microwave.collection_plan import (
    KNOB_INITIAL_MODE,
    PATH_TEMPO_CELLS,
    config_for_attempt,
    get_task_plan,
    iter_task_slots,
)
from tasks.microwave.config import MicrowaveEpisodeConfig
from tasks.microwave.s3_v2 import (
    KNOB_REGRESSION_MODE_COUNTS,
    build_s3_v2_cases,
    default_output_dir,
    run_s3_v2_validation,
)


def test_default_output_dir_uses_versioned_iteration_contract() -> None:
    output = default_output_dir(datetime(2026, 8, 26, 12, 34))

    assert output.name == "202608261234_diversity_s3_v2"
    assert output.parts[-4:-1] == ("artifacts", "tasks", "microwave")


def test_v2_suite_has_frozen_parallel_case_counts() -> None:
    configs, labels = build_s3_v2_cases()

    assert len(configs) == len(labels) == 1131
    assert Counter(label.split(":", 1)[0] for label in labels) == {
        "baseline": 11,
        "door_boundary": 360,
        "joint_random": 360,
        "tiramisu_random": 160,
        "long_random": 240,
    }
    assert Counter(
        label for label in labels if label.startswith("tiramisu_random:")
    ) == {
        "tiramisu_random:left": 80,
        "tiramisu_random:right": 80,
    }


def test_every_door_task_covers_both_endpoints_as_single_factor_pairs() -> None:
    configs, labels = build_s3_v2_cases()
    boundary_counts = Counter(
        label for label in labels if label.startswith("door_boundary:")
    )

    assert len(boundary_counts) == 18
    assert set(boundary_counts.values()) == {20}
    paths_by_task: dict[str, set[tuple[str, str]]] = defaultdict(set)
    paired_configs: dict[
        tuple[str, int], dict[str, tuple[str, MicrowaveEpisodeConfig]]
    ] = defaultdict(dict)
    for config, label in zip(configs, labels, strict=True):
        if not label.startswith("door_boundary:"):
            continue
        _, task_id, parameter, angle = label.split(":")
        expected = np.deg2rad(float(angle))
        observed = (
            config.door_final_angle_rad
            if parameter == "final"
            else config.initial_pose.door_angle_rad
        )
        assert observed == pytest.approx(expected)
        paths_by_task[task_id].add((config.path_template, config.tempo_profile))
        paired_configs[(task_id, config.seed)][angle] = (parameter, config)
    assert all(cells == set(PATH_TEMPO_CELLS) for cells in paths_by_task.values())
    assert len(paired_configs) == 9 * 20
    for endpoints in paired_configs.values():
        assert set(endpoints) == {"95", "125"}
        parameter, lower = endpoints["95"]
        upper_parameter, upper = endpoints["125"]
        assert upper_parameter == parameter
        if parameter == "final":
            assert (
                replace(
                    upper,
                    door_final_angle_rad=lower.door_final_angle_rad,
                )
                == lower
            )
        else:
            assert (
                replace(
                    upper,
                    initial_pose=replace(
                        upper.initial_pose,
                        door_angle_rad=lower.initial_pose.door_angle_rad,
                    ),
                )
                == lower
            )


def test_knob_regressions_are_exactly_mode_balanced_with_fixed_targets() -> None:
    configs, labels = build_s3_v2_cases()
    mode_counts = Counter()
    cell_mode_counts = Counter()
    varied_bin_counts = Counter()
    retry_counts = Counter()
    retried_slots = Counter()
    slots_by_task = {
        task_id: {slot.plan_slot: slot for slot in iter_task_slots(task_id)}
        for task_id in (
            "turn_knob_left_to_right",
            "turn_knob_right_to_left",
            "turn_knob_right_to_left_then_open_door_then_pull_drawer",
            "place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_"
            "turn_knob_left_to_right",
        )
    }
    for config, label in zip(configs, labels, strict=True):
        parts = label.split(":")
        if len(parts) != 3 or parts[2] not in KNOB_REGRESSION_MODE_COUNTS:
            continue
        category, task_id, mode = parts
        assert category in {"joint_random", "long_random"}
        mode_counts[(task_id, mode)] += 1
        task_plan = get_task_plan(task_id)
        retry_index, plan_slot = divmod(
            config.seed - task_plan.seed_start,
            task_plan.episodes,
        )
        slot = slots_by_task[task_id][plan_slot]
        assert slot.strata[KNOB_INITIAL_MODE] == mode
        assert retry_index in (0, 1)
        retry_counts[(task_id, mode, retry_index)] += 1
        retried_slots[(task_id, plan_slot, retry_index)] += 1
        planned = config_for_attempt(task_id, plan_slot, retry_index)
        assert planned.episode_config == config
        if retry_index == 1:
            assert planned.strata == config_for_attempt(task_id, plan_slot, 0).strata
        cell = (config.path_template, config.tempo_profile)
        cell_mode_counts[(task_id, mode, cell)] += 1
        starts_right = task_id in {
            "turn_knob_right_to_left",
            "turn_knob_right_to_left_then_open_door_then_pull_drawer",
        }
        initial_endpoint = 0.0 if starts_right else np.deg2rad(-90.0)
        final_endpoint = np.deg2rad(-90.0) if starts_right else 0.0
        if mode == "exact":
            assert config.initial_pose.lever_angle_rad == pytest.approx(
                initial_endpoint
            )
        else:
            assert config.initial_pose.lever_angle_rad != pytest.approx(
                initial_endpoint
            )
            varied_bin_counts[
                (task_id, slot.strata["initial_pose.lever_angle_rad"])
            ] += 1
        assert config.knob_final_angle_rad == pytest.approx(final_endpoint)

    for task_id in slots_by_task:
        assert mode_counts[(task_id, "exact")] == 36
        assert mode_counts[(task_id, "varied")] == 24
        assert retry_counts[(task_id, "exact", 0)] == 24
        assert retry_counts[(task_id, "exact", 1)] == 12
        assert retry_counts[(task_id, "varied", 0)] == 16
        assert retry_counts[(task_id, "varied", 1)] == 8
        assert all(
            retried_slots[(task_id, slot.plan_slot, 0)] == 1
            for slot in slots_by_task[task_id].values()
        )
        assert all(
            count == 1
            for (observed_task, _slot, retry), count in retried_slots.items()
            if observed_task == task_id and retry == 1
        )
        assert [
            cell_mode_counts[(task_id, "exact", cell)] for cell in PATH_TEMPO_CELLS
        ] == [4] * 9
        varied_cells = [
            cell_mode_counts[(task_id, "varied", cell)] for cell in PATH_TEMPO_CELLS
        ]
        assert Counter(varied_cells) == {2: 3, 3: 6}
        assert [varied_bin_counts[(task_id, bin_index)] for bin_index in range(4)] == [
            6
        ] * 4


def test_v2_validation_rejects_invalid_parallelism(tmp_path) -> None:
    with pytest.raises(ValueError, match="max_workers must be in"):
        run_s3_v2_validation(tmp_path / "evidence", max_workers=0)


@pytest.mark.parametrize("workers", [1, 2, 7])
def test_v2_validation_requests_all_task0_path_tempo_videos(
    workers,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    def fake_parallel(output_dir, **kwargs):
        captured.update(output_dir=output_dir, **kwargs)
        output_dir.mkdir(parents=True)
        rows = [
            {
                "case_label": label,
                "passed": True,
                "safety_passed": True,
            }
            for label in kwargs["case_labels"]
        ]
        (output_dir / "results.jsonl").write_text(
            "".join(f"{json.dumps(row)}\n" for row in rows)
        )
        return {
            "automatic_checks_passed": True,
            "execution_checks_passed": True,
        }

    monkeypatch.setattr("tasks.microwave.s3_v2.run_parallel_probes", fake_parallel)
    report = run_s3_v2_validation(tmp_path / "evidence", max_workers=workers)
    assert captured["max_workers"] == workers
    manifest = json.loads((tmp_path / "evidence/suite_manifest.json").read_text())
    assert manifest["parallel_workers"] == workers

    assert report["automatic_checks_passed"] is True
    assert captured["video_path_tempo_task_ids"] == ("open_door",)
