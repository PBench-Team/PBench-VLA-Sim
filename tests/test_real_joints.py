import numpy as np
import pytest

from tasks.common.real_joints import (
    FOLLOWER_CALIBRATION,
    arm_joints_rad,
    delayed_commands,
    real_to_sim_rad,
)


def test_arm_joints_match_the_action_spec_exporter_table() -> None:
    # ACTION_SPEC section 2: q_deg = a * v + b per joint.
    a = np.array([1.193994, 1.050293, 0.985254, 1.050732, 1.799561])
    b = np.array([6.899414, -3.164062, -4.218750, -1.274414, -0.043945])
    v = np.array([[0.0] * 5, [100.0, -100.0, 50.0, -50.0, 10.0]])
    np.testing.assert_allclose(np.degrees(arm_joints_rad(v)), a * v + b, atol=1e-3)


def test_real_to_sim_applies_calibration_zero_offsets_and_gripper_span() -> None:
    raw = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [100.0, -100.0, 50.0, -50.0, 10.0, 100.0]])
    deg = np.degrees(real_to_sim_rad(raw))
    # ACTION_SPEC section 2 at v = 0, then minus the zero offsets (lift -1.9, elbow +2.3).
    np.testing.assert_allclose(deg[0], [6.899414, -3.164062 + 1.9, -4.218750 - 2.3, -1.274414, -0.043945, -10.0], atol=1e-4)
    np.testing.assert_allclose(deg[1, [0, 5]], [1.193994 * 100 + 6.899414, 100.0], atol=1e-3)


def test_real_to_sim_follows_a_passed_calibration() -> None:
    calibration = {**FOLLOWER_CALIBRATION, "shoulder_pan": {"range_min": 1024, "range_max": 3072}}
    deg = np.degrees(real_to_sim_rad(np.zeros(6), calibration))
    np.testing.assert_allclose(deg[0], 0.0, atol=1e-9)


@pytest.mark.parametrize("shape", [(5,), (2, 7), ()])
def test_real_to_sim_rejects_rows_that_are_not_six_wide(shape) -> None:
    with pytest.raises(ValueError, match="6"):
        real_to_sim_rad(np.zeros(shape))


def test_delayed_commands_hold_the_first_row() -> None:
    command = np.arange(5.0)[:, None] * np.ones((1, 6))
    np.testing.assert_array_equal(delayed_commands(command)[:, 0], [0, 0, 0, 1, 2])
    np.testing.assert_array_equal(delayed_commands(command, 0), command)


@pytest.mark.parametrize("delay", [-1, 1.5, True])
def test_delayed_commands_reject_invalid_delay(delay) -> None:
    with pytest.raises(ValueError, match="delay"):
        delayed_commands(np.zeros((5, 6)), delay)
