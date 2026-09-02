from __future__ import annotations

import pytest

from so101_sim_robot.cli import parse_args

BASE = [
    "benchmark",
    "--suite",
    "pbench_v1",
    "--layout-file",
    "/tmp/pbench.json",
    "--provider",
    "openpi",
    "--checkpoint",
    "/tmp/checkpoint",
    "--egl-device",
    "0",
]


def test_pbench_defaults_to_all_27_trials() -> None:
    args = parse_args(BASE)
    assert len(args.selected_trials) == 27
    assert args.home_tolerances_rad == (0.04,) * 6
    assert args.inference_seed == 42
    assert args.model_gpu == [0]


def test_task_and_round_selection_use_intersection() -> None:
    args = parse_args([*BASE, "--task-id", "2-1", "--task-id", "3-3", "--round", "2"])
    assert args.selected_trials == (("2-1", 2), ("3-3", 2))


def test_home_tolerance_accepts_names_and_rejects_duplicates() -> None:
    args = parse_args([*BASE, "--home-tolerance", "gripper=0.02"])
    assert args.home_tolerances_rad[-1] == 0.02
    with pytest.raises(SystemExit):
        parse_args(
            [
                *BASE,
                "--home-tolerance",
                "gripper=0.02",
                "--home-tolerance",
                "gripper=0.03",
            ]
        )


def test_legacy_run_and_seed_arguments_are_removed() -> None:
    with pytest.raises(SystemExit):
        parse_args(["run"])
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--selection-seed", "1"])
