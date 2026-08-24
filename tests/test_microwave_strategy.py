from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasks.assets.microwave.model import TIRAMISU_HALF_SIZE_M
from tasks.microwave.catalog import TASKS
from tasks.microwave.environment import make_env
from tasks.microwave.strategy import REQUIRED_SITES, STRATEGY, strategy_for_task


def test_every_catalog_task_has_a_layout_owned_route() -> None:
    expected = {
        "open_door": "open_jaw_handle_straddle_arc_pull",
        "close_door": "outer_panel_push_close",
        "pull_drawer": "inner_handle_hook_pull",
        "push_drawer": "front_face_push",
        "turn_knob_left_to_right": "grasp_then_wrist_only_clockwise_90",
        "turn_knob_right_to_left": "grasp_then_wrist_only_counterclockwise_90",
        "place_tiramisu_in_drawer": "top_down_pinch_then_drawer_place",
    }
    assert [task.task_id for task in TASKS] == list(expected)
    for task_id, route in expected.items():
        policy = strategy_for_task(task_id)
        assert policy.route == route


def test_knob_atoms_share_grasp_geometry_and_opposite_wrist_turns() -> None:
    left = STRATEGY.knob_left_to_right
    right = STRATEGY.knob_right_to_left
    assert left.grasp_half_width_m == right.grasp_half_width_m
    assert left.grasp_grip_pct == right.grasp_grip_pct
    assert np.isclose(left.wrist_delta_rad, np.deg2rad(90.0))
    assert np.isclose(right.wrist_delta_rad, np.deg2rad(90.0))
    assert left.pinch_axis == (-1.0, 0.0, 0.0)
    assert right.pinch_axis == (1.0, 0.0, 0.0)
    assert left is not right


def test_drawer_atoms_are_not_coupled_to_the_door_expert() -> None:
    assert STRATEGY.pull_drawer.route != STRATEGY.open_door.route
    assert STRATEGY.push_drawer.route != STRATEGY.pull_drawer.route
    assert STRATEGY.pull_drawer.pull_m >= 0.100
    assert STRATEGY.push_drawer.push_m == pytest.approx(0.100)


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
