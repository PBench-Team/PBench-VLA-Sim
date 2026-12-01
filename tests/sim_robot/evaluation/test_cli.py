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
    assert args.inference_seeds is None
    assert args.model_gpu == [0]
    assert args.egl_device == [0]
    assert args.parallel_trials == 1
    assert args.inference_batch_size == 1
    assert args.inference_batch_wait_ms == 2.0
    assert args.control_hz is None


@pytest.mark.parametrize("control_hz", (25, 30, 50))
def test_pbench_accepts_explicit_control_hz(control_hz: int) -> None:
    args = parse_args([*BASE, "--control-hz", str(control_hz)])
    assert args.control_hz == control_hz


def test_pbench_rejects_unsupported_control_hz() -> None:
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--control-hz", "40"])


def test_parallel_pbench_accepts_multiple_egl_devices_and_fixed_batch() -> None:
    args = parse_args(
        [
            *BASE,
            "--egl-device",
            "2",
            "--parallel-trials",
            "9",
            "--inference-batch-size",
            "4",
            "--inference-batch-wait-ms",
            "3.5",
        ]
    )
    assert args.egl_device == [0, 2]
    assert args.model_gpu == [0]
    assert args.parallel_trials == 9
    assert args.inference_batch_size == 4
    assert args.inference_batch_wait_ms == 3.5


@pytest.mark.parametrize(
    "arguments",
    (["--parallel-trials", "0"], ["--inference-batch-wait-ms", "-1"]),
)
def test_parallel_pbench_rejects_invalid_limits(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args([*BASE, *arguments])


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


def test_obsolete_arm_dynamics_option_is_rejected() -> None:
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--arm-dynamics", "collect"])


@pytest.mark.parametrize("mode", ["hold", "linear"])
def test_removed_action_interpolation_option_is_rejected(mode: str) -> None:
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--action-interpolation", mode])
