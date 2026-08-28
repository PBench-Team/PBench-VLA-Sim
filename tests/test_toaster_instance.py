from __future__ import annotations

import json
import math

import pytest

from tasks.assets.toaster.model import (
    BREAD_BOX_FLOOR_TOP_LOCAL_Z_M,
    BREAD_BOX_REST_PANEL_NORMAL,
    BREAD_COLLISION_HALF_Y_M,
    BREAD_COLLISION_HALF_Z_M,
    BREAD_COLLISION_LOCAL_Z_M,
    CONTAINER_BREAD_LEAN_RAD,
    container_initial_bread_pose,
    toaster_initial_bread_pose,
    toaster_slot_center_m,
)
from tasks.toaster.catalog import TASKS
from tasks.toaster.instance import (
    BREAD_FREE_JOINT_BY_ID,
    BREAD_TILT_ANGLE_RAD,
    BREAD_TILT_SELECTION_STATUS,
    CONTAINER_BODY_BY_POSITION,
    SWITCH_JOINT_BY_COLOR,
    TOASTER_TILTED_Y_OFFSET_M,
    BreadPose,
    ToasterInstance,
    instance_for_task,
    instance_from_profile,
)
from tasks.toaster.layout import LAYOUT_IDS, scene_for_layout


def _rotate_local_z(quaternion_wxyz: tuple[float, ...]) -> tuple[float, float, float]:
    w, x, y, z = quaternion_wxyz
    return (
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    )


def test_semantic_names_hide_the_asset_left_right_mismatch() -> None:
    assert SWITCH_JOINT_BY_COLOR == {
        "black": "toaster_right_button_joint",
        "white": "toaster_left_button_joint",
    }
    assert CONTAINER_BODY_BY_POSITION == {
        "front": "toaster_bread_box_left",
        "rear": "toaster_bread_box_right",
    }
    assert BREAD_FREE_JOINT_BY_ID == {
        "left": "toaster_bread_left_free",
        "right": "toaster_bread_right_free",
    }


def test_ten_tasks_reuse_only_the_six_required_initial_profiles() -> None:
    instances = [instance_for_task(task.task_id) for task in TASKS]
    assert len({json.dumps(item.to_dict(), sort_keys=True) for item in instances}) == 6

    assert instance_for_task("task1").switch_state == "white_pressed"
    assert instance_for_task("task0").switch_state == "white_pressed"
    assert instance_for_task("task2").switch_state == "white_pressed"
    assert instance_for_task("task3").switch_state == "black_pressed"
    assert instance_for_task("task4").slider_state == "up"
    assert instance_for_task("task5").slider_state == "down"


def test_bread_transfer_initial_locations_match_the_frozen_order() -> None:
    scene = scene_for_layout(0)
    out_instance = instance_for_task("task1", scene=scene)
    for side in ("left", "right"):
        assert out_instance.bread_poses[side].position_m[:2] == pytest.approx(
            (
                toaster_slot_center_m(scene, side)[0],
                toaster_slot_center_m(scene, side)[1]
                + TOASTER_TILTED_Y_OFFSET_M,
            )
        )

    in_instance = instance_for_task("task0", scene=scene)
    for bread, side in (("left", "left"), ("right", "right")):
        position, quaternion = container_initial_bread_pose(scene, side)
        assert in_instance.bread_poses[bread].position_m == pytest.approx(position)
        assert in_instance.bread_poses[bread].quaternion_wxyz == pytest.approx(
            quaternion
        )


@pytest.mark.parametrize("layout_id", LAYOUT_IDS)
@pytest.mark.parametrize("side", ("left", "right"))
def test_a_slice_in_a_compartment_sits_on_its_own_floor(layout_id, side) -> None:
    """Leaning back is what holds it up; it still has to reach the floor."""

    scene = scene_for_layout(layout_id)
    position, _ = container_initial_bread_pose(scene, side)
    lean = CONTAINER_BREAD_LEAN_RAD[side]
    # Lowest corner of the collision box, which the body origin sits below.
    drop = (
        math.cos(lean) * BREAD_COLLISION_LOCAL_Z_M
        - math.sin(lean) * BREAD_COLLISION_HALF_Y_M
        - math.cos(lean) * BREAD_COLLISION_HALF_Z_M
    )
    floor = scene.bread_box_center_m[2] + BREAD_BOX_FLOOR_TOP_LOCAL_Z_M
    assert position[2] + drop == pytest.approx(floor, abs=1e-9)


def test_the_front_slice_lies_flat_on_its_rest_panel() -> None:
    """Nothing is in its way, so it lies back as far as the panel takes it."""

    assert CONTAINER_BREAD_LEAN_RAD["left"] == pytest.approx(
        math.acos(BREAD_BOX_REST_PANEL_NORMAL[0])
    )
    # The rear one meets the taller divider between the compartments first.
    assert CONTAINER_BREAD_LEAN_RAD["right"] < CONTAINER_BREAD_LEAN_RAD["left"]
    assert math.degrees(CONTAINER_BREAD_LEAN_RAD["right"]) == pytest.approx(
        35.44, abs=0.01
    )


def test_verified_tilt_candidate_is_frozen() -> None:
    assert math.degrees(BREAD_TILT_ANGLE_RAD) == pytest.approx(20.0)
    assert BREAD_TILT_SELECTION_STATUS == "frozen"


@pytest.mark.parametrize(
    "profile",
    [
        "toaster_tilted_white_up",
        "containers_tilted_white_up",
        "toaster_tilted_black_up",
        "toaster_tilted_black_down",
    ],
)
def test_tilted_bread_top_faces_the_robot(profile: str) -> None:
    instance = instance_from_profile(profile)
    for pose in instance.bread_poses.values():
        top_axis = _rotate_local_z(pose.quaternion_wxyz)
        assert top_axis[1] < 0.0
        assert top_axis[2] > 0.0
        assert math.hypot(top_axis[0], top_axis[1]) > 0.0


@pytest.mark.parametrize(
    "profile",
    ["toaster_inserted_white_up", "toaster_inserted_black_up"],
)
def test_inserted_bread_is_vertical_and_axis_aligned(profile: str) -> None:
    scene = scene_for_layout(0)
    instance = instance_from_profile(profile, scene=scene)
    for side, pose in instance.bread_poses.items():
        assert pose.position_m == pytest.approx(toaster_slot_center_m(scene, side))
        assert pose.quaternion_wxyz == (1.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("layout_id", LAYOUT_IDS)
@pytest.mark.parametrize(
    ("profile", "tilted"),
    [
        ("toaster_inserted_white_up", False),
        ("toaster_tilted_black_up", True),
    ],
)
def test_control_task_bread_poses_follow_the_selected_layout(
    layout_id: int,
    profile: str,
    tilted: bool,
) -> None:
    scene = scene_for_layout(layout_id)
    instance = instance_from_profile(profile, scene=scene)

    for side, pose in instance.bread_poses.items():
        if tilted:
            expected_position, expected_quaternion = toaster_initial_bread_pose(
                scene, side
            )
        else:
            expected_position = toaster_slot_center_m(scene, side)
            expected_quaternion = (1.0, 0.0, 0.0, 0.0)
        assert pose.position_m == pytest.approx(expected_position)
        assert pose.quaternion_wxyz == pytest.approx(expected_quaternion)


def test_instance_round_trips_through_json() -> None:
    for task in TASKS:
        instance = instance_for_task(task.task_id)
        payload = json.loads(json.dumps(instance.to_dict(), sort_keys=True))
        assert ToasterInstance.from_dict(payload) == instance


def test_pose_and_instance_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="finite"):
        BreadPose((0.0, math.inf, 0.0), (1.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="unit length"):
        BreadPose((0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0))

    pose = BreadPose((0.0, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="exactly left and right"):
        ToasterInstance(
            bread_poses={"left": pose},
            switch_state="black_pressed",
            slider_state="up",
        )
    with pytest.raises(ValueError, match="switch state"):
        ToasterInstance(
            bread_poses={"left": pose, "right": pose},
            switch_state="neither",  # type: ignore[arg-type]
            slider_state="up",
        )
    with pytest.raises(ValueError, match="slider state"):
        ToasterInstance(
            bread_poses={"left": pose, "right": pose},
            switch_state="black_pressed",
            slider_state="middle",  # type: ignore[arg-type]
        )


def test_unknown_profile_and_task_are_rejected() -> None:
    with pytest.raises(KeyError, match="unknown toaster initial profile"):
        instance_from_profile("unknown")
    with pytest.raises(KeyError, match="unknown toaster task"):
        instance_for_task("unknown")


def test_slice_jitter_moves_the_slice_in_its_own_frame():
    """A seat is not equally free in every direction, so the nudge is local."""

    import numpy

    from tasks.toaster.instance import (
        SLICE_JITTER_WINDOW_M,
        instance_for_task,
        sample_slice_jitter,
        seat_kind_for_profile,
    )

    scene = scene_for_layout(1)
    base = instance_for_task("task0", scene=scene)
    moved = instance_for_task(
        "task0", scene=scene, slice_jitter={"left": (0.007, -0.002)}
    )
    left, right = "left", "right"
    before = numpy.asarray(base.bread_poses[left].position_m)
    after = numpy.asarray(moved.bread_poses[left].position_m)
    # the magnitude is what was asked for, and it is spent along the slice's own
    # axes rather than the world's
    assert float(numpy.linalg.norm(after - before)) == pytest.approx(
        float(numpy.hypot(0.007, 0.002)), abs=1e-9
    )
    assert after[2] != pytest.approx(before[2])  # the seat leans, so sliding lifts
    assert moved.bread_poses[left].quaternion_wxyz == base.bread_poses[left].quaternion_wxyz
    assert moved.bread_poses[right] == base.bread_poses[right]

    # the window follows the seat: a slice wedged in a slot gets less sideways
    # room than one lying in a container
    assert seat_kind_for_profile("containers_tilted_white_up") == "container"
    assert seat_kind_for_profile("toaster_tilted_white_up") == "slot"
    assert (
        SLICE_JITTER_WINDOW_M["container"][0] > SLICE_JITTER_WINDOW_M["slot"][0]
    )
    rng = numpy.random.default_rng(11)
    for profile in ("containers_tilted_white_up", "toaster_tilted_white_up"):
        along_max, across_max = SLICE_JITTER_WINDOW_M[seat_kind_for_profile(profile)]
        for _ in range(32):
            drawn = sample_slice_jitter(rng, profile)
            assert set(drawn) == {"left", "right"}
            for along, across in drawn.values():
                assert abs(along) <= along_max
                assert abs(across) <= across_max

    with pytest.raises(ValueError, match="unknown bread ids"):
        instance_for_task("task0", scene=scene, slice_jitter={"middle": (0.0, 0.0)})
