from __future__ import annotations

import pytest

from so101_sim_robot.cli import parse_args

BASE = [
    "run",
    "--provider",
    "openpi",
    "--checkpoint",
    "/tmp/checkpoint",
    "--egl-device",
    "0",
    "--control",
    "8:1.0",
    "--parallel-runs",
    "1",
]


def test_run_parses_explicit_control_pairs() -> None:
    args = parse_args([*BASE, "--control", "4:0.8", "--egl-device", "1"])
    assert args.controls == ((8, 1.0), (4, 0.8))
    assert args.egl_device == [0, 1]
    assert args.inference_batch_size == 1
    assert args.inference_batch_wait_ms == 2.0


def test_run_parses_and_validates_inference_batching() -> None:
    args = parse_args(
        [
            *BASE,
            "--inference-batch-size",
            "4",
            "--inference-batch-wait-ms",
            "0.5",
        ]
    )
    assert args.inference_batch_size == 4
    assert args.inference_batch_wait_ms == 0.5
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--inference-batch-wait-ms", "nan"])


def test_run_parses_tic_tac_toe_train_only_split() -> None:
    args = parse_args([*BASE, "--task", "tic_tac_toe", "--split", "train_seen"])
    assert args.task == "tic_tac_toe"
    assert args.splits == ("train_seen",)
    assert args.max_policy_steps == 500
    assert args.final_settle_steps == 25
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--split", "heldout", "--split", "heldout"])


def test_run_applies_task_specific_control_limits() -> None:
    desk = parse_args(BASE)
    assert desk.max_policy_steps == 1000
    assert desk.final_settle_steps == 100
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--task", "tic_tac_toe", "--max-policy-steps", "501"])
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--task", "tic_tac_toe", "--final-settle-steps", "26"])


def test_run_rejects_duplicate_or_suite_controls() -> None:
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--control", "8:1.0"])
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--suite", "desk01_v2_task_layout_smoke_v1"])


def test_benchmark_retains_suite_interface() -> None:
    args = parse_args(
        [
            "benchmark",
            "--suite",
            "desk01_v2_task_layout_smoke_v1",
            "--provider",
            "openpi",
            "--checkpoint",
            "/tmp/checkpoint",
            "--egl-device",
            "0",
        ]
    )
    assert args.command == "benchmark"
    assert args.suite == "desk01_v2_task_layout_smoke_v1"
