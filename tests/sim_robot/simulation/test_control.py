from __future__ import annotations

import numpy as np
import pytest

from so101_sim_robot.simulation.control import (
    PHYSICS_STEPS_PER_ACTION,
    PHYSICS_STEPS_PER_CONTROL_TICK,
    apply_action_ema,
    command_segments,
    derive_inference_seed,
)


def test_action_ema_smooths_arm_joints_but_not_gripper() -> None:
    previous = np.zeros(6, dtype=np.float64)
    action = np.ones(6, dtype=np.float64)
    result = apply_action_ema(action, previous, 0.25)
    np.testing.assert_allclose(result[:5], 0.25)
    assert result[5] == 1.0


def test_inference_seed_is_reproducible_and_chunk_scoped() -> None:
    first = derive_inference_seed(42, "episode", 0)
    assert derive_inference_seed(42, "episode", 0) == first
    assert derive_inference_seed(42, "episode", 1) != first
    assert derive_inference_seed(42, "other", 0) != first


def test_hold_keeps_one_command_for_the_whole_40_ms_window() -> None:
    command = np.full(6, 0.3)
    follower = np.full(6, 0.5)
    segments = command_segments(command, follower, "hold")
    assert len(segments) == 1
    ctrl, steps = segments[0]
    np.testing.assert_array_equal(ctrl, command)
    assert steps == PHYSICS_STEPS_PER_ACTION


def test_linear_replays_the_collection_side_50_hz_staircase() -> None:
    command = np.full(6, 0.3)
    follower = np.full(6, 0.5)
    first, second = command_segments(command, follower, "linear")
    np.testing.assert_array_equal(first[0], command)
    np.testing.assert_allclose(second[0], 0.4)
    assert first[1] == second[1] == PHYSICS_STEPS_PER_CONTROL_TICK
    assert first[1] + second[1] == PHYSICS_STEPS_PER_ACTION


def test_linear_falls_back_to_hold_without_a_successor() -> None:
    command = np.full(6, 0.3)
    segments = command_segments(command, None, "linear")
    assert len(segments) == 1
    assert segments[0][1] == PHYSICS_STEPS_PER_ACTION


def test_unknown_interpolation_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        command_segments(np.zeros(6), np.ones(6), "spline")
