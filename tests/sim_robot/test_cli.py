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


def test_run_rejects_duplicate_or_suite_controls() -> None:
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--control", "8:1.0"])
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--suite", "desk01_guided_v1"])


def test_benchmark_retains_suite_interface() -> None:
    args = parse_args(
        [
            "benchmark",
            "--suite",
            "desk01_guided_smoke_v1",
            "--provider",
            "openpi",
            "--checkpoint",
            "/tmp/checkpoint",
            "--egl-device",
            "0",
        ]
    )
    assert args.command == "benchmark"
    assert args.suite == "desk01_guided_smoke_v1"
