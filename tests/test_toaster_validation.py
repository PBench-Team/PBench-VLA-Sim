from __future__ import annotations

import json
import math

import pytest

from tasks.toaster.catalog import TASKS
from tasks.toaster.instance import BreadPose, ToasterInstance, instance_for_task
from tasks.toaster.validation import (
    MAX_BREAD_PENETRATION_M,
    MAX_BREAD_TRANSLATION_M,
    MAX_TILT_DRIFT_DEG,
    MIN_TOP_AXIS_ROBOT_ALIGNMENT,
    validate_all,
    validate_instance,
    validate_task,
)


def test_all_six_lifecycle_profiles_survive_the_full_settle_gate() -> None:
    suite = validate_all()

    assert suite.passed
    assert [report.task_id for report in suite.reports] == [
        task.task_id for task in TASKS
    ]
    assert len({report.initial_profile for report in suite.reports}) == 6
    assert all(report.settle_steps == 1000 for report in suite.reports)
    assert all(report.finite_at_reset for report in suite.reports)
    assert all(report.finite_after_settle for report in suite.reports)
    assert all(report.passed for report in suite.reports)

    # The S2 writer can serialize the report without accepting NaN/Infinity.
    json.dumps(suite.to_dict(), allow_nan=False, sort_keys=True)


@pytest.mark.parametrize(
    ("task_id", "expected_lean_deg"),
    [
        # A slot holds both slices at the same angle; the box's two compartments
        # lean their slices over walls of different heights (ACTION_SPEC 1.2.1).
        ("task1", {"left": 20.0, "right": 20.0}),
        ("task0", {"left": 39.144, "right": 35.444}),
    ],
)
def test_frozen_seat_poses_are_stable_and_face_robot(
    task_id: str, expected_lean_deg: dict[str, float]
) -> None:
    report = validate_task(task_id)

    assert report.passed
    assert report.maximum_bread_translation_m <= MAX_BREAD_TRANSLATION_M
    assert report.maximum_tilt_drift_deg <= MAX_TILT_DRIFT_DEG
    assert (
        report.maximum_initial_bread_penetration_m
        <= MAX_BREAD_PENETRATION_M
    )
    for name, bread in report.bread.items():
        assert bread.initial_inclination_deg == pytest.approx(
            expected_lean_deg[name], abs=0.01
        )
        assert bread.initial_top_axis_robot_alignment is not None
        assert (
            bread.initial_top_axis_robot_alignment
            >= MIN_TOP_AXIS_ROBOT_ALIGNMENT
        )
        assert bread.final_top_axis_robot_alignment is not None
        assert (
            bread.final_top_axis_robot_alignment
            >= MIN_TOP_AXIS_ROBOT_ALIGNMENT
        )


def test_mechanism_endpoints_hold_for_each_lifecycle_state() -> None:
    for report in validate_all().reports:
        assert set(report.mechanisms) == {
            "rocker",
            "black_button",
            "white_button",
            "slider",
        }
        assert all(item.initial_at_endpoint for item in report.mechanisms.values())
        assert all(item.final_at_endpoint for item in report.mechanisms.values())


def test_wrong_way_tilt_is_rejected_even_if_the_pose_is_finite() -> None:
    source = instance_for_task("task1")
    angle = math.radians(-20.0)
    wrong_way_pose = BreadPose(
        position_m=source.bread_poses["left"].position_m,
        quaternion_wxyz=(math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0),
    )
    bad_instance = ToasterInstance(
        bread_poses={
            "left": wrong_way_pose,
            "right": source.bread_poses["right"],
        },
        switch_state=source.switch_state,
        slider_state=source.slider_state,
    )

    report = validate_instance(bad_instance)

    assert not report.passed
    assert (
        "bread.left.initial_top_axis_not_facing_robot" in report.failures
    )


def test_invalid_settle_step_count_is_rejected() -> None:
    instance = instance_for_task("task2")
    with pytest.raises(ValueError, match="non-negative"):
        validate_instance(instance, settle_steps=-1)
    with pytest.raises(TypeError, match="integer"):
        validate_instance(instance, settle_steps=True)
