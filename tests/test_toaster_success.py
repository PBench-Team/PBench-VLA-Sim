from __future__ import annotations

import math

import mujoco
import pytest

from tasks.common.scene_base import ROBOT_JOINT_NAMES
from tasks.toaster import success
from tasks.toaster.catalog import get_task
from tasks.toaster.environment import make_env
from tasks.toaster.instance import (
    BREAD_COLLISION_HALF_Z_M,
    BREAD_COLLISION_LOCAL_Z_M,
    BREAD_FREE_JOINT_BY_ID,
    instance_from_profile,
)
from tasks.assets.toaster.model import SLIDER_RANGE_M
from tasks.toaster.success import (
    MIN_FLOOR_SUPPORT_FRACTION,
    SwitchEventTracker,
    bread_target_metrics,
    slider_transition_succeeded,
    step_sequence_matches,
    switch_events_from_trace,
    switch_transition_succeeded,
)


def test_switch_success_requires_crossing_from_the_opposite_endpoint() -> None:
    assert switch_transition_succeeded(0.16, 0.0, "black")
    assert switch_transition_succeeded(0.0, 0.16, "white")
    assert not switch_transition_succeeded(0.0, 0.0, "black")
    assert not switch_transition_succeeded(0.16, 0.08, "black")
    assert not switch_transition_succeeded(0.08, 0.16, "white")


def _settle(env, frames: int = 300) -> None:
    """Let the contacts settle with the arm held at its home pose.

    A seat force is meaningless mid-bounce, and an unheld arm folds onto the
    scene under gravity, so both have to be pinned before reading a placement.
    """

    joints = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in ROBOT_JOINT_NAMES
    ]
    actuators = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in ROBOT_JOINT_NAMES
    ]
    home = env.initial_qpos()
    env.data.qpos[[int(env.model.jnt_qposadr[j]) for j in joints]] = home
    env.data.ctrl[actuators] = home
    env.data.qvel[:] = 0.0
    for _ in range(frames):
        mujoco.mj_step(env.model, env.data)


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
        slider_qpos_m=SLIDER_RANGE_M[0],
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
    assert metrics["bread"]["right"]["authority"] == "same_seat"


def test_slider_motion_does_not_allow_non_target_bread_to_leave_its_slot() -> None:
    initial = _preservation_state()
    final = _preservation_state(
        right_position=(0.0035, 0.0, 0.0),
        right_location=None,
    )

    metrics = success.preservation_metrics(initial, final, get_task("task7"))

    assert metrics["success"] is False
    assert metrics["bread"]["right"]["preserved"] is False
    assert metrics["bread"]["right"]["authority"] == "same_seat"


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
    assert metrics["bread"]["left"]["authority"] == "same_seat"


def test_adjacent_slot_extraction_does_not_allow_non_target_bread_to_leave() -> None:
    initial = _preservation_state()
    final = _preservation_state(
        left_position=(0.0035, 0.0, 0.0),
        left_location=None,
    )

    metrics = success.preservation_metrics(initial, final, get_task("task9"))

    assert metrics["success"] is False
    assert metrics["bread"]["left"]["preserved"] is False
    assert metrics["bread"]["left"]["authority"] == "same_seat"


def test_slider_success_requires_a_full_endpoint_to_endpoint_move() -> None:
    down, up = SLIDER_RANGE_M
    assert slider_transition_succeeded(up, down, "down")
    assert slider_transition_succeeded(down, up, "up")
    assert not slider_transition_succeeded(down, down, "down")
    assert not slider_transition_succeeded(up, down / 2.0, "down")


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


def test_a_seated_slice_is_held_up_by_its_own_seat_and_no_other() -> None:
    """The seat that carries the weight is the seat the slice is in."""

    env = make_env(instance=instance_from_profile("toaster_inserted_white_up"))
    try:
        _settle(env)
        left = bread_target_metrics(env, "left", "toaster_left_slot")
        wrong = bread_target_metrics(env, "left", "toaster_right_slot")

        assert left["success"] is True
        assert left["supported_by_floor"] is True
        assert left["floor_support_fraction"] >= MIN_FLOOR_SUPPORT_FRACTION
        assert wrong["success"] is False
        assert wrong["floor_support_fraction"] == pytest.approx(0.0)
    finally:
        env.close()


def test_a_slice_leaning_in_its_slot_is_still_seated() -> None:
    """The tilted profile is the pose the operator leaves for the gripper."""

    env = make_env(instance=instance_from_profile("toaster_tilted_black_down"))
    try:
        _settle(env)
        left = bread_target_metrics(env, "left", "toaster_left_slot")
        state = success.capture_task_state(env)

        assert left["success"] is True
        assert state.bread_locations == {
            "left": "toaster_left_slot",
            "right": "toaster_right_slot",
        }
        assert state.bread_location_diagnostics["left"]["toaster_left_slot"][
            "supported_by_floor"
        ]
    finally:
        env.close()


# Standing on end, and lying flat with the 50 mm width across the container's
# 45 mm mouth - the second cannot fall in, so it comes to rest on the rim.
UPRIGHT_WXYZ = (1.0, 0.0, 0.0, 0.0)
FLAT_ACROSS_THE_MOUTH_WXYZ = (0.5, 0.5, 0.5, 0.5)


def test_a_slice_caught_on_the_container_rim_is_not_a_placement() -> None:
    """A rim hang is held by the container, but not by its floor."""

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
        lowest_upright_z = BREAD_COLLISION_LOCAL_Z_M - BREAD_COLLISION_HALF_Z_M
        poses = (
            (FLAT_ACROSS_THE_MOUTH_WXYZ, bounds["rim_z"] + 0.010, False),
            (UPRIGHT_WXYZ, bounds["bottom_z"] - lowest_upright_z, True),
        )
        for quaternion, height, seated in poses:
            env.data.qpos[qadr : qadr + 3] = [*bounds["center_xy_m"], height]
            env.data.qpos[qadr + 3 : qadr + 7] = quaternion
            env.data.qvel[dadr : dadr + 6] = 0.0
            _settle(env, frames=300)
            metrics = bread_target_metrics(env, "left", "front_container")
            assert metrics["supported_by_floor"] is seated
    finally:
        env.close()
