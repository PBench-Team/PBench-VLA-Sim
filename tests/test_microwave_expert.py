from __future__ import annotations

import numpy as np
import pytest

from tasks.microwave.catalog import TASKS, get_task
from tasks.microwave.expert import ExpertError, execute_expert, wrist_only_target
from tasks.microwave.probe import run_task_probe
from tasks.microwave.success import JOINT_BY_TASK


def test_wrist_only_target_keeps_other_joints_and_accepts_both_directions() -> None:
    current = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6])
    low = np.array([-2.0, -2.0, -2.0, -2.0, -2.7, -0.2])
    high = np.array([2.0, 2.0, 2.0, 2.0, 2.8, 1.7])
    clockwise = wrist_only_target(current, np.deg2rad(90.0), low, high)
    counterclockwise = wrist_only_target(current, np.deg2rad(-90.0), low, high)
    assert np.allclose(clockwise[:4], current[:4])
    assert np.allclose(counterclockwise[:4], current[:4])
    assert clockwise[5] == current[5]
    assert np.isclose(clockwise[4] - current[4], np.deg2rad(90.0))
    assert np.isclose(counterclockwise[4] - current[4], np.deg2rad(-90.0))


def test_wrist_only_target_rejects_out_of_range_roll() -> None:
    current = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 0.0])
    low = np.full(6, -2.2)
    high = np.full(6, 2.2)
    with pytest.raises(ExpertError, match="actuator range"):
        wrist_only_target(current, np.deg2rad(90.0), low, high)


def test_execute_expert_covers_every_catalog_task_id() -> None:
    from tasks.microwave.expert import _EXPERTS

    assert set(_EXPERTS) == {task.task_id for task in TASKS}
    assert set(JOINT_BY_TASK) == {task.task_id for task in TASKS} - {
        "place_tiramisu_in_drawer"
    }


def test_execute_expert_rejects_unknown_task(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_task("open_door")

    class FakeSpec:
        task_id = "turn_knob"
        instruction = spec.instruction
        initial_pose = spec.initial_pose

    with pytest.raises(ValueError, match="unsupported microwave task"):
        execute_expert(object(), FakeSpec(), object())  # type: ignore[arg-type]


def test_place_tiramisu_expert_keeps_the_load_and_finishes_in_the_drawer() -> None:
    result = run_task_probe("place_tiramisu_in_drawer")

    assert result["success"] is True
    assert result["expert"]["grasped"] is True
    assert result["expert"]["evaluation"]["placement"]["contained"] is True
    assert result["expert"]["release_height_above_handle_top_m"] <= 0.050
    assert result["diagnostics"]["maximum_robot_microwave_force_n"] < 3.0
    assert result["diagnostics"]["maximum_robot_microwave_penetration_m"] < 0.005
    assert result["diagnostics"]["maximum_premature_static_jaw_tiramisu_force_n"] == 0.0
    assert (
        result["diagnostics"][
            "maximum_premature_static_jaw_tiramisu_penetration_m"
        ]
        == 0.0
    )
    assert result["diagnostics"]["control_frame_count"] <= 750
