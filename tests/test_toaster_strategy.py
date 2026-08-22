from __future__ import annotations

import pytest

from tasks.toaster.layout import LAYOUT_IDS, scene_for_layout
from tasks.toaster.strategy import strategy_for_layout, strategy_for_scene


def test_every_layout_has_all_four_subtask_strategies() -> None:
    for layout_id in LAYOUT_IDS:
        strategy = strategy_for_layout(layout_id)
        assert strategy_for_scene(scene_for_layout(layout_id)) is strategy
        assert strategy.button.press_travel_m == pytest.approx(0.012)
        assert strategy.slider.up_fixed_wrist_roll_rad < 0.0
        assert strategy.slot_to_container.release_for("rear_container") == (
            "gravity_drop"
        )
        assert strategy.container_to_slot.leading_point_right_offset_m == (
            pytest.approx(0.012)
        )


def test_layout2_owns_the_only_special_container_transport_and_release() -> None:
    for layout_id in LAYOUT_IDS:
        strategy = strategy_for_layout(layout_id).slot_to_container
        if layout_id == 2:
            assert strategy.transport == "cartesian_escape_then_direct_joint"
            assert strategy.front_release == "guided_insertion"
        else:
            assert strategy.transport == "direct_joint_to_reachable_placement"
            assert strategy.front_release == "gravity_drop"
