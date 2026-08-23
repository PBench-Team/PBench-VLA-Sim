from __future__ import annotations

import pytest

from tasks.toaster.catalog import BreadTransfer, get_task
from tasks.toaster.layout import LAYOUT_IDS, scene_for_layout
from tasks.toaster.strategy import (
    BREAD_SOURCES,
    strategy_for_layout,
    strategy_for_scene,
)


def test_every_layout_has_all_four_subtask_strategies() -> None:
    for layout_id in LAYOUT_IDS:
        strategy = strategy_for_layout(layout_id)
        assert strategy_for_scene(scene_for_layout(layout_id)) is strategy
        assert strategy.button.press_travel_m == pytest.approx(0.012)
        assert strategy.slider.up_fixed_wrist_roll_rad < 0.0
        assert (
            strategy.slot_to_container.release_for(
                "toaster_left_slot", "rear_container"
            )
            == "gravity_drop"
        )
        assert strategy.container_to_slot.leading_point_right_offset_m == (
            pytest.approx(0.012)
        )
        assert all(strategy.bread_source(source) for source in BREAD_SOURCES)


def test_layouts_own_independent_subtask_strategy_objects() -> None:
    strategies = [strategy_for_layout(layout_id) for layout_id in LAYOUT_IDS]
    for left, right in zip(strategies, strategies[1:]):
        assert left.button is not right.button
        assert left.slider is not right.slider
        assert left.slot_to_container is not right.slot_to_container
        assert left.container_to_slot is not right.container_to_slot
        for source in BREAD_SOURCES:
            assert left.bread_source(source) is not right.bread_source(source)


def test_task1_and_task7_resolve_the_same_layout_owned_left_slot_strategy() -> None:
    task1_step = get_task("task1").steps[0]
    task7_step = get_task("task7").steps[-1]
    assert isinstance(task1_step, BreadTransfer)
    assert isinstance(task7_step, BreadTransfer)
    assert (task1_step.source, task1_step.target) == (
        task7_step.source,
        task7_step.target,
    )
    for layout_id in LAYOUT_IDS:
        strategy = strategy_for_layout(layout_id)
        assert strategy.bread_source(task1_step.source) is strategy.bread_source(
            task7_step.source
        )


def test_layouts_own_their_special_container_transport_and_release() -> None:
    for layout_id in LAYOUT_IDS:
        strategy = strategy_for_layout(layout_id).slot_to_container
        if layout_id == 2:
            assert strategy.transport == "cartesian_escape_then_direct_joint"
            assert strategy.front_release == "guided_insertion"
            assert strategy.rear_release == "gravity_drop"
            assert (
                strategy.release_for(
                    "toaster_left_slot",
                    "rear_container",
                    slider_raised=True,
                )
                == "guided_insertion"
            )
            assert (
                strategy.release_for(
                    "toaster_right_slot",
                    "rear_container",
                    slider_raised=True,
                )
                == "gravity_drop"
            )
        else:
            assert strategy.transport == "direct_joint_to_reachable_placement"
            assert strategy.front_release == "gravity_drop"
            assert strategy.rear_release == "gravity_drop"
            assert (
                strategy.release_for(
                    "toaster_left_slot",
                    "rear_container",
                    slider_raised=True,
                )
                == ("guided_insertion" if layout_id == 0 else "gravity_drop")
            )


def test_task9_departure_override_is_layout_owned() -> None:
    for layout_id in LAYOUT_IDS:
        strategy = strategy_for_layout(layout_id).slot_to_container
        expected_departure_m = 0.025 if layout_id == 0 else 0.030
        assert strategy.source_departure_for(
            "toaster_right_slot",
            "rear_container",
            default_m=0.030,
        ) == pytest.approx(expected_departure_m)
        assert strategy.source_departure_for(
            "toaster_right_slot",
            "front_container",
            default_m=0.030,
        ) == pytest.approx(0.030)


def test_layout0_and_layout2_own_adaptive_task7_settle_windows() -> None:
    for layout_id in LAYOUT_IDS:
        strategy = strategy_for_layout(layout_id)
        has_adaptive_settle = layout_id in {0, 2}
        expected_settle_max = 150 if has_adaptive_settle else 50
        assert strategy.slot_to_container.left_source.grasp_seating_offset_m is None
        assert strategy.slot_to_container.left_source.grasp_squeeze_pct == 10.0
        assert (
            strategy.slot_to_container.left_source.seating_offset(
                slider_raised=True
            )
            == (pytest.approx(0.0004) if layout_id == 0 else None)
        )
        assert strategy.slot_to_container.post_retreat_settle_frames == 50
        assert strategy.slot_to_container.post_retreat_settle_max_frames == (
            expected_settle_max
        )
        assert strategy.slot_to_container.post_retreat_stable_checks == (
            3 if has_adaptive_settle else 1
        )
        assert strategy.slot_to_container.adaptive_settle_after_slider_raise_only is (
            has_adaptive_settle
        )
