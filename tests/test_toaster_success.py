from __future__ import annotations

import math

import mujoco
import pytest

from tasks.toaster import success
from tasks.toaster.catalog import get_task
from tasks.toaster.environment import make_env
from tasks.toaster.instance import (
    BREAD_COLLISION_HALF_Z_M,
    BREAD_COLLISION_LOCAL_Z_M,
    BREAD_FREE_JOINT_BY_ID,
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


def test_slot_supported_insertion_still_enforces_the_projected_long_axis() -> None:
    positions = [[0.0, 0.0, 0.108], [0.0, 0.0, 0.104], [0.0, 0.0, 0.100]]
    tilt = math.radians(20.0) / 2.0
    supported_tilt = (math.cos(tilt), math.sin(tilt), 0.0, 0.0)
    yaw = math.radians(6.0) / 2.0
    wrong_long_axis = (math.cos(yaw), 0.0, 0.0, math.sin(yaw))

    accepted = insertion_path_metrics(
        positions,
        [supported_tilt] * 3,
        max_intermediate_axis_error_deg=50.0,
        long_axis_only=True,
    )
    rejected = insertion_path_metrics(
        positions,
        [wrong_long_axis] * 3,
        max_intermediate_axis_error_deg=50.0,
        long_axis_only=True,
    )

    assert accepted["success"] is True
    assert accepted["orientation_authority"] == "runtime_projected_long_axis_gate"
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
        for _ in range(3):
            mujoco.mj_step(env.model, env.data)
        left = bread_target_metrics(env, "left", "toaster_left_slot")

        assert left["success"] is True
        assert left["footprint_xy_inside"] is False
        assert left["slot_supported_low_release"] is True
        assert left["slot_supported_tilt_constrained"] is True
        assert left["slot_supported_tilt_limit_deg"] == pytest.approx(25.0)
        assert left["placement_orientation_authority"] == (
            "slot_supported_tilt_and_runtime_projected_long_axis_gate"
        )
        assert left["center_target_frame_m"][2] == pytest.approx(0.035, abs=0.001)
        assert left["center_z_low_enough"] is True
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


def test_container_low_release_depth_uses_the_actual_bread_lowest_point() -> None:
    env = make_env()
    try:
        bounds = success.container_bounds(env.model, env.data, "front")
        joint = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            BREAD_FREE_JOINT_BY_ID["left"],
        )
        qadr = int(env.model.jnt_qposadr[joint])
        dadr = int(env.model.jnt_dofadr[joint])
        lowest_local_z = BREAD_COLLISION_LOCAL_Z_M - BREAD_COLLISION_HALF_Z_M
        env.data.qpos[qadr : qadr + 3] = [
            *bounds["center_xy_m"],
            bounds["rim_z"] - 0.010 - lowest_local_z,
        ]
        env.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[dadr : dadr + 6] = 0.0
        mujoco.mj_forward(env.model, env.data)

        metrics = success.bread_container_release_metrics(
            env,
            "left",
            "front_container",
        )

        assert metrics["projected_contained"] is True
        assert metrics["insertion_depth_below_rim_m"] == pytest.approx(
            0.010,
            abs=1e-6,
        )
        assert metrics["depth_in_range"] is True
        assert metrics["success"] is True
    finally:
        env.close()
