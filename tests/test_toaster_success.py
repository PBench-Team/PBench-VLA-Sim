from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from tasks.toaster import success
from tasks.toaster.catalog import BreadTransfer, get_task
from tasks.toaster.environment import make_env
from tasks.toaster.expert.quality import (
    AcquisitionObservation,
    PreReleaseContactTracker,
    RetentionQualityTracker,
    acquisition_failure_reason,
    intended_contact_allowlist,
    intended_pad_geoms,
    opposing_contact_alignment,
    pad_axis_alignment,
)
from tasks.toaster.instance import (
    BREAD_GEOM_BY_ID,
    SWITCH_GEOM_BY_COLOR,
    instance_from_profile,
)
from tasks.toaster.success import (
    MAX_INSERTION_UPWARD_REBOUND_M,
    SwitchEventTracker,
    bread_target_metrics,
    insertion_orientation_metrics,
    insertion_path_metrics,
    slider_transition_succeeded,
    step_sequence_matches,
    switch_events_from_trace,
    switch_transition_succeeded,
)


def _observation(**overrides) -> AcquisitionObservation:
    values = {
        "contact_close_succeeded": True,
        "fixed_contact_valid": True,
        "moving_contact_valid": True,
        "fixed_force_n": 3.0,
        "moving_force_n": 3.0,
        "fixed_normal_alignment": 0.8,
        "moving_normal_alignment": 0.8,
        "maximum_penetration_m": 0.005,
        "pad_axis_alignment": 0.9,
    }
    values.update(overrides)
    return AcquisitionObservation(**values)


def test_insertion_orientation_requires_each_named_bread_axis() -> None:
    identity = insertion_orientation_metrics((1.0, 0.0, 0.0, 0.0))
    assert identity["orientation_constrained"] is True
    assert identity["maximum_axis_error_deg"] == pytest.approx(0.0)

    half = math.radians(11.0) / 2.0
    yawed = insertion_orientation_metrics((math.cos(half), 0.0, 0.0, math.sin(half)))
    assert yawed["long_axis_error_deg"] == pytest.approx(11.0)
    assert yawed["thickness_axis_error_deg"] == pytest.approx(11.0)
    assert yawed["orientation_constrained"] is False

    # A 90-degree rotation swaps the long and thickness axes.  Their signs are
    # irrelevant, but their semantic roles are not interchangeable.
    swapped = insertion_orientation_metrics((math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)))
    assert swapped["orientation_constrained"] is False
    assert swapped["long_axis_error_deg"] == pytest.approx(90.0)


def test_switch_success_requires_crossing_from_the_opposite_endpoint() -> None:
    assert switch_transition_succeeded(0.16, 0.0, "black")
    assert switch_transition_succeeded(0.0, 0.16, "white")
    assert not switch_transition_succeeded(0.0, 0.0, "black")
    assert not switch_transition_succeeded(0.16, 0.08, "black")
    assert not switch_transition_succeeded(0.08, 0.16, "white")


def _preservation_state(
    *,
    left_position=(0.0, 0.0, 0.0),
    left_quaternion=(1.0, 0.0, 0.0, 0.0),
    left_location="toaster_left_slot",
    right_position=(0.0, 0.0, 0.0),
    right_quaternion=(1.0, 0.0, 0.0, 0.0),
    right_location="toaster_right_slot",
) -> success.TaskState:
    return success.TaskState(
        bread_positions_m={"left": left_position, "right": right_position},
        bread_quaternions_wxyz={
            "left": left_quaternion,
            "right": right_quaternion,
        },
        bread_locations={
            "left": left_location,
            "right": right_location,
        },
        bread_location_diagnostics={"left": {}, "right": {}},
        rocker_qpos_rad=0.0,
        switch_qpos_m={"black": 0.0, "white": 0.0},
        slider_qpos_m=-0.026,
    )


def test_slider_motion_preserves_non_target_bread_by_same_slot_not_exact_pose() -> None:
    initial = _preservation_state()
    half_angle = math.radians(9.0) / 2.0
    final = _preservation_state(
        right_position=(0.0035, 0.0, 0.0),
        right_quaternion=(math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)),
    )

    metrics = success.preservation_metrics(initial, final, get_task("task7"))

    assert metrics["success"] is True
    assert metrics["bread"]["right"]["preserved"] is True
    assert metrics["bread"]["right"]["authority"] == ("same_slot_after_slider_motion")


def test_slider_motion_does_not_allow_non_target_bread_to_leave_its_slot() -> None:
    initial = _preservation_state()
    final = _preservation_state(
        right_position=(0.0035, 0.0, 0.0),
        right_location=None,
    )

    metrics = success.preservation_metrics(initial, final, get_task("task7"))

    assert metrics["success"] is False
    assert metrics["bread"]["right"]["preserved"] is False
    assert metrics["bread"]["right"]["authority"] == "strict_pose"


def test_same_slot_does_not_relax_pose_for_a_task_without_slider_motion() -> None:
    initial = _preservation_state()
    final = _preservation_state(right_position=(0.0035, 0.0, 0.0))

    metrics = success.preservation_metrics(initial, final, get_task("task3"))

    assert metrics["success"] is False
    assert metrics["bread"]["right"]["preserved"] is False


def test_adjacent_slot_extraction_allows_non_target_bread_to_reseat() -> None:
    initial = _preservation_state()
    half_angle = math.radians(9.0) / 2.0
    final = _preservation_state(
        left_position=(0.0035, 0.0, 0.0),
        left_quaternion=(math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)),
    )

    metrics = success.preservation_metrics(initial, final, get_task("task9"))

    assert metrics["success"] is True
    assert metrics["bread"]["left"]["preserved"] is True
    assert metrics["bread"]["left"]["authority"] == (
        "same_slot_after_adjacent_extraction"
    )


def test_adjacent_slot_extraction_does_not_allow_non_target_bread_to_leave() -> None:
    initial = _preservation_state()
    final = _preservation_state(
        left_position=(0.0035, 0.0, 0.0),
        left_location=None,
    )

    metrics = success.preservation_metrics(initial, final, get_task("task9"))

    assert metrics["success"] is False
    assert metrics["bread"]["left"]["preserved"] is False
    assert metrics["bread"]["left"]["authority"] == "strict_pose"


def test_insertion_path_is_downward_vertical_and_limited_to_four_mm() -> None:
    rotations = [(1.0, 0.0, 0.0, 0.0)] * 3
    valid = insertion_path_metrics(
        [[0.0, 0.0, 0.108], [0.0, 0.0, 0.104], [0.0, 0.0, 0.100]],
        rotations,
    )
    assert valid["success"] is True
    assert valid["maximum_step_m"] == pytest.approx(0.004)
    assert (
        insertion_path_metrics(
            [[0.0, 0.0, 0.108], [0.0, 0.0, 0.103]],
            rotations[:2],
        )["step_limited"]
        is False
    )
    assert (
        insertion_path_metrics(
            [[0.0, 0.0, 0.100], [0.0, 0.0, 0.104]],
            rotations[:2],
        )["downward"]
        is False
    )


def test_guided_insertion_allows_intermediate_tilt_but_requires_final_alignment():
    guided = (
        math.cos(math.radians(40.0) / 2.0),
        math.sin(math.radians(40.0) / 2.0),
        0.0,
        0.0,
    )
    identity = (1.0, 0.0, 0.0, 0.0)
    positions = [[0.0, 0.0, 0.108], [0.0, 0.0, 0.104], [0.0, 0.0, 0.100]]

    accepted = insertion_path_metrics(
        positions,
        [guided, guided, identity],
        max_intermediate_axis_error_deg=50.0,
    )
    rejected = insertion_path_metrics(
        positions,
        [guided, guided, guided],
        max_intermediate_axis_error_deg=50.0,
    )

    assert accepted["success"] is True
    assert accepted["final_orientation"]["axis_error_limit_deg"] == pytest.approx(10.0)
    assert rejected["success"] is False
    assert rejected["orientation_constrained"] is False


def test_insertion_path_reports_provisional_upward_rebound_boundary() -> None:
    rotations = [(1.0, 0.0, 0.0, 0.0)] * 4
    accepted_rebound = MAX_INSERTION_UPWARD_REBOUND_M * 0.5
    accepted = insertion_path_metrics(
        [
            [0.0, 0.0, 0.108],
            [0.0, 0.0, 0.105],
            [0.0, 0.0, 0.105 + accepted_rebound],
            [0.0, 0.0, 0.102],
        ],
        rotations,
    )
    assert accepted["downward"] is True
    assert accepted["maximum_upward_step_m"] == pytest.approx(accepted_rebound)
    assert accepted["upward_rebound_limit_m"] == MAX_INSERTION_UPWARD_REBOUND_M

    rejected = insertion_path_metrics(
        [
            [0.0, 0.0, 0.108],
            [0.0, 0.0, 0.105],
            [0.0, 0.0, 0.105 + 2.0 * MAX_INSERTION_UPWARD_REBOUND_M],
            [0.0, 0.0, 0.102],
        ],
        rotations,
    )
    assert rejected["downward"] is False
    assert rejected["maximum_upward_step_m"] > rejected["upward_rebound_limit_m"]


def test_slider_success_requires_a_full_endpoint_to_endpoint_move() -> None:
    assert slider_transition_succeeded(0.0, -0.026, "down")
    assert slider_transition_succeeded(-0.026, 0.0, "up")
    assert not slider_transition_succeeded(-0.026, -0.026, "down")
    assert not slider_transition_succeeded(0.0, -0.020, "down")


def test_switch_event_tracker_debounces_and_counts_real_alternation() -> None:
    tracker = SwitchEventTracker(debounce_frames=3)
    trace = [
        0.0,
        0.0,
        0.0,  # establish black baseline
        0.04,
        0.151,
        0.149,  # endpoint noise interrupts white debounce
        0.151,
        0.152,
        0.153,  # white event
        0.12,
        0.009,
        0.008,
        0.007,  # black event
    ]
    emitted = [event for value in trace if (event := tracker.observe(value))]
    assert emitted == ["white", "black"]
    assert tracker.events == ["white", "black"]
    assert tracker.event_count == 2
    assert switch_events_from_trace(trace, debounce_frames=3) == (
        "white",
        "black",
    )


def test_bread_grasp_quality_rejects_top_or_edge_contacts_and_bad_pad_axis() -> None:
    assert acquisition_failure_reason(_observation()) is None
    assert (
        acquisition_failure_reason(_observation(fixed_normal_alignment=0.79))
        == "non_face_contact"
    )
    assert (
        acquisition_failure_reason(_observation(pad_axis_alignment=0.89))
        == "misaligned_pad_axis"
    )
    assert (
        acquisition_failure_reason(_observation(maximum_penetration_m=0.0051))
        == "excessive_penetration"
    )
    assert pad_axis_alignment([0, 1, 0], [0, -1, 0]) == pytest.approx(1.0)
    assert pad_axis_alignment([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)
    assert opposing_contact_alignment(
        [0, 1, 0], [0, -1, 0], [0, 1, 0]
    ) == pytest.approx(1.0)
    assert opposing_contact_alignment([0, 1, 0], [0, 1, 0], [0, 1, 0]) == pytest.approx(
        0.0
    )
    assert (
        acquisition_failure_reason(_observation(opposing_normal_alignment=0.0))
        == "non_antipodal_face_contact"
    )


def test_pre_release_tracker_tolerates_only_short_contact_gaps() -> None:
    tracker = PreReleaseContactTracker(loss_gap_frames=3)
    tracker.observe(has_robot_contact=False, stage="carry")
    tracker.observe(has_robot_contact=False, stage="carry")
    tracker.observe(has_robot_contact=True, stage="carry")
    assert not tracker.pre_release_loss
    for _ in range(3):
        tracker.observe(has_robot_contact=False, stage="insert")
    assert tracker.pre_release_loss
    assert tracker.failure_stage == "insert"


def test_retention_quality_debounces_two_bad_frames_and_locks_the_third() -> None:
    tracker = RetentionQualityTracker(loss_gap_frames=3)
    bad = _observation(pad_axis_alignment=0.69)
    tracker.observe(bad, stage="bread_carry_1")
    tracker.observe(bad, stage="bread_carry_1")
    assert tracker.failure_reason is None

    tracker.observe(_observation(), stage="bread_carry_1")
    assert tracker.current_invalid_frames == 0
    for _ in range(3):
        tracker.observe(bad, stage="bread_insertion_1")

    summary = tracker.to_dict()
    assert summary["success"] is False
    assert summary["failure_reason"] == "misaligned_pad_axis"
    assert summary["failure_stage"] == "bread_insertion_1"
    assert summary["maximum_invalid_frames"] == 3


def test_transport_retention_uses_relaxed_axis_without_relaxing_acquisition() -> None:
    observation = _observation(pad_axis_alignment=0.885)

    assert acquisition_failure_reason(observation) == "misaligned_pad_axis"
    tracker = RetentionQualityTracker(loss_gap_frames=3)
    tracker.observe(observation, stage="bread_lift")

    assert tracker.failure_reason is None
    assert tracker.to_dict()["minimum_pad_axis_threshold"] == pytest.approx(0.70)


def test_retention_quality_locks_excessive_penetration_immediately() -> None:
    tracker = RetentionQualityTracker(loss_gap_frames=3)
    tracker.observe(
        _observation(maximum_penetration_m=0.0051),
        stage="bread_lift",
    )
    tracker.observe(_observation(), stage="bread_carry_1")

    assert tracker.failure_reason == "excessive_penetration"
    assert tracker.failure_stage == "bread_lift"
    assert tracker.to_dict()["maximum_penetration_m"] == pytest.approx(0.0051)


def test_step_sequence_rejects_wrong_order_and_successful_prefix() -> None:
    expected = get_task("task1").steps
    assert step_sequence_matches(expected, expected)
    assert not step_sequence_matches(expected, expected[:1])
    assert not step_sequence_matches(expected, tuple(reversed(expected)))


def test_slot_metrics_distinguish_the_two_supports() -> None:
    env = make_env(instance=instance_from_profile("toaster_inserted_white_up"))
    try:
        # Generate settled contacts without moving the assembly appreciably.
        for _ in range(3):
            mujoco.mj_step(env.model, env.data)
        left = bread_target_metrics(env, "left", "toaster_left_slot")
        wrong = bread_target_metrics(env, "left", "toaster_right_slot")
        assert left["success"] is True
        assert left["target_reference_site"].endswith("left_reference")
        assert wrong["success"] is False
        assert wrong["center_xy_inside"] is False
        assert wrong["supported_by_target"] is False
    finally:
        env.close()


def test_tilted_slot_breads_have_semantic_locations_without_full_footprint() -> None:
    env = make_env(instance=instance_from_profile("toaster_tilted_black_down"))
    try:
        state = success.capture_task_state(env)
        left = bread_target_metrics(env, "left", "toaster_left_slot")

        assert left["footprint_xy_inside"] is False
        assert left["center_target_frame_m"][2] == pytest.approx(0.03503936)
        assert left["center_half_bounds_xy_m"] == pytest.approx([0.028, 0.0127])
        assert state.bread_locations == {
            "left": "toaster_left_slot",
            "right": "toaster_right_slot",
        }
        assert state.bread_location_diagnostics["left"]["toaster_left_slot"][
            "within_preservation_envelope"
        ]
    finally:
        env.close()


def test_container_metrics_use_semantic_opening_bounds() -> None:
    env = make_env()
    try:
        front = bread_target_metrics(env, "left", "front_container")
        rear = bread_target_metrics(env, "right", "rear_container")

        assert front["bounds"]["half_opening_xy_m"] == pytest.approx([0.0225, 0.039])
        assert rear["bounds"]["half_opening_xy_m"] == pytest.approx([0.0209605, 0.039])
    finally:
        env.close()


def test_container_metrics_register_both_boxes_and_breads_as_task_entities(
    monkeypatch,
) -> None:
    env = make_env()
    captured = {}
    real_containment_metrics = success.containment_metrics

    def capture_context(model, data, containers, items, **kwargs):
        captured["containers"] = set(containers)
        captured["items"] = set(items)
        return real_containment_metrics(model, data, containers, items, **kwargs)

    monkeypatch.setattr(success, "containment_metrics", capture_context)
    try:
        result = success.bread_target_metrics(env, "left", "front_container")
    finally:
        env.close()

    assert captured["containers"] == {
        "toaster_bread_box_left",
        "toaster_bread_box_right",
    }
    assert captured["items"] == {"toaster_bread_left", "toaster_bread_right"}
    assert result["robot_contact"] == bool(result["robot_contact_details"])


def test_contact_allowlist_is_stage_and_semantic_target_specific() -> None:
    env = make_env()
    try:
        pads = intended_pad_geoms(env.model)
        entry = intended_contact_allowlist(
            env.model, stage="bread_grasp_entry", target="left"
        )
        bread_geom = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, BREAD_GEOM_BY_ID["left"]
        )
        assert {robot for robot, _ in entry} == pads["static"]
        assert {other for _, other in entry} == {bread_geom}
        assert not intended_contact_allowlist(
            env.model, stage="bread_grasp_entry_1", target="left"
        )
        closed = intended_contact_allowlist(
            env.model, stage="bread_grasp_close", target="left"
        )
        assert {robot for robot, _ in closed} == (pads["static"] | pads["moving"])
        retained_bread = intended_contact_allowlist(
            env.model, stage="bread_carry_1", target="left"
        )
        assert {other for _, other in retained_bread} == {bread_geom}
        assert retained_bread == closed
        assert not intended_contact_allowlist(
            env.model, stage="approach", target="left"
        )

        switch = intended_contact_allowlist(
            env.model, stage="press_switch", target="black"
        )
        switch_geom = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, SWITCH_GEOM_BY_COLOR["black"]
        )
        assert switch
        assert {other for _, other in switch} == {switch_geom}
        assert not intended_contact_allowlist(
            env.model, stage="press_switch", target="left"
        )
    finally:
        env.close()


def test_bread_target_input_and_quality_vectors_are_validated() -> None:
    with pytest.raises(ValueError, match="unknown bread"):
        env = make_env()
        try:
            bread_target_metrics(env, "middle", "toaster_left_slot")
        finally:
            env.close()
    with pytest.raises(ValueError, match="non-zero"):
        pad_axis_alignment(np.zeros(3), np.ones(3))

    step = BreadTransfer("left", "toaster_left_slot", "rear_container")
    assert step.target == "rear_container"
