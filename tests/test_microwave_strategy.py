from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasks.assets.microwave.model import TIRAMISU_HALF_SIZE_M
from tasks.microwave.catalog import ATOMIC_TASK_IDS
from tasks.microwave.environment import make_env
from tasks.microwave.strategy import REQUIRED_SITES, STRATEGY, strategy_for_task


def test_every_atomic_task_has_a_layout_owned_route() -> None:
    expected = {
        "open_door": "moving_jaw_hook_then_closed_jaw_panel_sweep",
        "close_door": "upper_free_edge_arc_push_close",
        "pull_drawer": "top_down_moving_jaw_hook_pull",
        "push_drawer": "top_down_fingertip_front_face_push",
        "turn_knob_left_to_right": "data_aligned_bilateral_single_stage_clockwise",
        "turn_knob_right_to_left": (
            "camera_safe_right_side_single_stage_counterclockwise"
        ),
        "place_tiramisu_in_drawer": "top_down_pinch_then_drawer_place",
    }
    assert set(expected) == set(ATOMIC_TASK_IDS)
    for task_id, route in expected.items():
        policy = strategy_for_task(task_id)
        assert policy.route == route


def test_knob_atoms_use_data_aligned_single_stage_wrist_turns() -> None:
    left = STRATEGY.knob_left_to_right
    right = STRATEGY.knob_right_to_left
    assert left.grasp_half_width_m == right.grasp_half_width_m
    assert left.grasp_grip_pct == right.grasp_grip_pct
    assert left.pregrasp_wrist_roll_rad == pytest.approx(np.deg2rad(-43.3))
    assert right.pregrasp_wrist_roll_rad == pytest.approx(np.deg2rad(-127.0))
    assert left.wrist_delta_rad == pytest.approx(np.deg2rad(-96.0))
    assert right.wrist_delta_rad == pytest.approx(np.deg2rad(98.0))
    assert np.sign(left.wrist_delta_rad) == -np.sign(right.wrist_delta_rad)
    diagonal = 2.0**-0.5
    assert left.pinch_axis == pytest.approx((diagonal, 0.0, diagonal))
    assert right.pinch_axis == pytest.approx((-diagonal, 0.0, diagonal))
    assert np.rad2deg(left.data_grasp_seed_qpos_rad) == pytest.approx(
        (-3.3, 10.9, 65.7, -72.9, -43.3)
    )
    assert np.rad2deg(right.data_grasp_seed_qpos_rad) == pytest.approx(
        (0.5, 16.8, 66.6, -82.9, -127.0)
    )
    assert right.data_closure_offset_m == pytest.approx(-0.010)
    assert right.data_radial_offset_m == pytest.approx(-0.006)
    assert left.data_closure_offset_m == pytest.approx(-0.002)
    assert left.data_radial_offset_m == pytest.approx(-0.006)
    assert left.contact_squeeze_pct == 0.0
    assert right.contact_squeeze_pct == 0.0
    assert left.approach_grip_pct <= 30.0
    assert right.approach_grip_pct <= 30.0
    assert left.approach_grip_pct == pytest.approx(29.0)
    assert right.approach_grip_pct == pytest.approx(29.0)
    assert left.release_grip_pct <= 30.0
    assert right.release_grip_pct <= 30.0
    assert left is not right


def test_drawer_atoms_are_not_coupled_to_the_door_expert() -> None:
    assert STRATEGY.pull_drawer.route != STRATEGY.open_door.route
    assert STRATEGY.push_drawer.route != STRATEGY.pull_drawer.route
    assert STRATEGY.pull_drawer.pull_m == pytest.approx(0.130)
    assert STRATEGY.pull_drawer.feedback_step_m == pytest.approx(0.002)
    assert STRATEGY.push_drawer.push_m == pytest.approx(0.100)
    assert STRATEGY.push_drawer.feedback_step_m == pytest.approx(0.001)
    assert STRATEGY.push_drawer.closed_target_m == pytest.approx(0.006)
    assert STRATEGY.push_drawer.closed_settle_frames == 12  # 0.4 s at 30 Hz
    assert STRATEGY.push_drawer.left_knob_clearance_offset_x_m == pytest.approx(0.015)


def test_door_open_uses_open_hook_then_closed_panel_sweep() -> None:
    policy = STRATEGY.open_door
    assert policy.hook_reference_geom == "moving_jaw_box2"
    assert policy.sweep_reference_geom == "fixed_jaw_box4"
    assert policy.interaction_wrist_roll_rad == 0.0
    assert policy.hook_approach_axis[2] < -0.8
    assert policy.sweep_approach_axis[2] < -0.8
    assert policy.hook_grip_pct == policy.approach_grip_pct
    assert policy.hook_grip_pct == pytest.approx(30.0)
    assert policy.sweep_grip_pct <= 10.0
    assert np.deg2rad(20.0) <= policy.hook_target_rad <= np.deg2rad(35.0)
    assert policy.minimum_hook_angle_rad < policy.hook_target_rad
    assert policy.sweep_target_rad == pytest.approx(np.deg2rad(110.0))
    assert policy.minimum_sweep_angle_rad == pytest.approx(np.deg2rad(95.0))
    assert policy.sweep_waypoints >= 28


def test_drawer_pull_keeps_the_gripper_open_for_single_finger_hooking() -> None:
    policy = STRATEGY.pull_drawer
    assert policy.hook_reference_geom == "moving_jaw_box2"
    assert policy.hook_contact_offset_m == pytest.approx((0.050, 0.010, 0.005))
    assert policy.interaction_wrist_roll_rad == 0.0
    assert policy.approach_axis[2] < -0.8
    assert policy.approach_grip_pct == pytest.approx(36.0)
    assert policy.hook_grip_pct == policy.approach_grip_pct


def test_close_door_and_push_drawer_use_downward_closed_fingertips() -> None:
    close = STRATEGY.close_door
    push = STRATEGY.push_drawer
    assert close.reference_geom == "fixed_jaw_box4"
    assert push.reference_geom == "fixed_jaw_box4"
    assert close.interaction_wrist_roll_rad == 0.0
    assert push.interaction_wrist_roll_rad == 0.0
    assert close.approach_axis[2] < -0.65
    assert close.transfer_approach_axis == push.approach_axis
    assert close.transfer_closure_axis == push.closure_axis
    assert close.transfer_outward_clearance_m == pytest.approx(0.047)
    assert close.transfer_inboard_m == pytest.approx(0.050)
    assert close.transfer_lift_m == pytest.approx(0.030)
    assert close.waypoint_standoff_m == pytest.approx(0.020)
    assert push.approach_axis[2] < -0.65
    assert close.approach_grip_pct <= 5.0
    assert push.push_grip_pct <= 5.0
    assert close.sweep_target_rad == pytest.approx(np.deg2rad(2.0))
    assert close.maximum_sweep_step_rad <= np.deg2rad(3.5)


def test_tiramisu_grasp_approaches_vertically_from_above() -> None:
    assert STRATEGY.place_tiramisu.approach_axis == (0.0, 0.0, -1.0)
    assert STRATEGY.place_tiramisu.approach_grip_pct == 35.0
    assert STRATEGY.place_tiramisu.grasp_half_width_m == pytest.approx(
        TIRAMISU_HALF_SIZE_M[0] + 0.003
    )
    assert STRATEGY.place_tiramisu.release_front_offset_m == pytest.approx(0.004)
    assert STRATEGY.place_tiramisu.maximum_release_height_above_handle_top_m == (
        pytest.approx(0.048)
    )


def test_required_contact_sites_exist_on_the_compiled_model() -> None:
    env = make_env()
    try:
        for name in REQUIRED_SITES:
            site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, name)
            assert site >= 0, name
    finally:
        env.close()


def test_unknown_task_has_no_strategy() -> None:
    with pytest.raises(ValueError, match="unknown microwave task"):
        strategy_for_task("turn_knob")
