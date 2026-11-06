import numpy as np
import pytest

from tasks.common.real_joints import (
    FOLLOWER_CALIBRATION,
    SAG_COMMAND_SHIFT_DEG,
    arm_joints_rad,
    delayed_commands,
    real_to_sim_rad,
    sag_shift_weight,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD


def test_arm_joints_match_the_action_spec_exporter_table() -> None:
    # REAL_DATA section 2: q_deg = a * v + b per joint.
    a = np.array([1.193994, 1.050293, 0.985254, 1.050732, 1.799561])
    b = np.array([6.899414, -3.164062, -4.218750, -1.274414, -0.043945])
    v = np.array([[0.0] * 5, [100.0, -100.0, 50.0, -50.0, 10.0]])
    np.testing.assert_allclose(np.degrees(arm_joints_rad(v)), a * v + b, atol=1e-3)


def test_real_to_sim_applies_calibration_zero_offsets_and_gripper_span() -> None:
    raw = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [100.0, -100.0, 50.0, -50.0, 10.0, 100.0]])
    deg = np.degrees(real_to_sim_rad(raw))
    # REAL_DATA section 2 at v = 0, then minus the zero offsets (lift -1.9, elbow +2.3); far from home,
    # so the full sag shift is added.
    expected = np.array([6.899414, -3.164062 + 1.9, -4.218750 - 2.3, -1.274414, -0.043945, -10.0])
    expected[:5] += SAG_COMMAND_SHIFT_DEG
    np.testing.assert_allclose(deg[0], expected, atol=1e-4)
    np.testing.assert_allclose(deg[1, [0, 5]], [1.193994 * 100 + 6.899414, 100.0], atol=1e-3)


def test_real_to_sim_follows_a_passed_calibration() -> None:
    calibration = {**FOLLOWER_CALIBRATION, "shoulder_pan": {"range_min": 1024, "range_max": 3072}}
    deg = np.degrees(real_to_sim_rad(np.zeros(6), calibration))
    np.testing.assert_allclose(deg[0], 0.0, atol=1e-9)


def test_real_to_sim_can_skip_the_sag_shift() -> None:
    raw = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 50.0])
    diff = np.degrees(real_to_sim_rad(raw) - real_to_sim_rad(raw, sag_shift=False))
    np.testing.assert_allclose(diff, np.r_[SAG_COMMAND_SHIFT_DEG, 0.0], atol=1e-9)


def test_sag_shift_fades_out_near_home() -> None:
    home = ROBOT_INITIAL_QPOS_RAD[:5]
    np.testing.assert_allclose(sag_shift_weight(home), 0.0)
    np.testing.assert_allclose(sag_shift_weight(home + np.radians([0.0, 5.0, -2.0, 0.0, 30.0])), 0.5)
    np.testing.assert_allclose(sag_shift_weight(np.stack([home, home + np.radians([0.0, 0.0, 0.0, 12.0, 0.0])])), [0.0, 1.0])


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
