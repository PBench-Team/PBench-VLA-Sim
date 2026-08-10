from __future__ import annotations

import numpy as np

from so101_sim_robot.simulation.control import (
    apply_action_ema,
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
