from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasks.assets.microwave.model import LEVER_RANGE_RAD
from tasks.microwave.catalog import TASKS, get_task
from tasks.microwave.config import sample_episode_config
from tasks.microwave.environment import make_env
from tasks.microwave.success import (
    drawer_interior_bounds,
    evaluate_task,
    joint_position,
)


def test_catalog_defines_all_eleven_fixed_layout_tasks() -> None:
    assert [task.task_index for task in TASKS] == list(range(11))
    assert [task.benchmark_id for task in TASKS] == [
        f"task{index}" for index in range(11)
    ]
    assert [task.task_id for task in TASKS] == [
        "open_door",
        "close_door",
        "pull_drawer",
        "push_drawer",
        "place_tiramisu_in_drawer",
        "open_door_then_pull_drawer",
        "push_drawer_then_close_door",
        "turn_knob_left_to_right",
        "turn_knob_right_to_left",
        "turn_knob_right_to_left_then_open_door_then_pull_drawer",
        (
            "place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_"
            "turn_knob_left_to_right"
        ),
    ]
    assert get_task("task5") is get_task(5)
    assert get_task("task5").steps == ("open_door", "pull_drawer")
    assert get_task("task6").steps == ("push_drawer", "close_door")
    assert get_task("task9").steps == (
        "turn_knob_right_to_left",
        "open_door",
        "pull_drawer",
    )
    assert get_task("task10").steps == (
        "place_tiramisu_in_drawer",
        "push_drawer",
        "close_door",
        "turn_knob_left_to_right",
    )
    assert get_task("open_door").initial_pose.door_angle_rad == 0.0
    assert np.isclose(
        get_task("close_door").initial_pose.door_angle_rad, np.deg2rad(110.0)
    )
    assert np.isclose(
        get_task("pull_drawer").initial_pose.door_angle_rad, np.deg2rad(110.0)
    )
    assert get_task("pull_drawer").initial_pose.drawer_extension_m == 0.0
    assert get_task("push_drawer").initial_pose.drawer_extension_m == 0.100
    assert np.isclose(
        get_task("turn_knob_left_to_right").initial_pose.lever_angle_rad,
        LEVER_RANGE_RAD[0],
    )
    assert np.isclose(
        get_task("turn_knob_right_to_left").initial_pose.lever_angle_rad,
        LEVER_RANGE_RAD[1],
    )
    place = get_task("place_tiramisu_in_drawer").initial_pose
    assert np.isclose(place.door_angle_rad, np.deg2rad(110.0))
    assert place.drawer_extension_m == 0.100
    assert all(
        np.isclose(task.initial_pose.lever_angle_rad, LEVER_RANGE_RAD[0])
        for task in TASKS
        if task.task_id
        not in {
            "turn_knob_right_to_left",
            "turn_knob_right_to_left_then_open_door_then_pull_drawer",
        }
    )
    with pytest.raises(ValueError, match="unknown microwave task"):
        get_task("missing")


def test_long_task_success_requires_exact_step_order_and_joint_targets() -> None:
    spec = get_task("task5")
    env = make_env(spec.initial_pose)
    try:
        door = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_right_door_joint"
        )
        drawer = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_drawer_joint"
        )
        env.data.qpos[env.model.jnt_qposadr[door]] = np.deg2rad(110.0)
        env.data.qpos[env.model.jnt_qposadr[drawer]] = 0.100
        mujoco.mj_forward(env.model, env.data)
        step_results = [{"success": True}, {"success": True}]

        result = evaluate_task(
            env,
            spec,
            completed_steps=spec.steps,
            step_results=step_results,
        )
        assert result["success"] is True
        assert result["sequence_valid"] is True
        assert all(result["target_checks"].values())

        wrong_order = evaluate_task(
            env,
            spec,
            completed_steps=tuple(reversed(spec.steps)),
            step_results=step_results,
        )
        assert wrong_order["success"] is False
        assert wrong_order["failure_reason"] == "wrong_step_sequence"

        partial = evaluate_task(
            env,
            spec,
            completed_steps=(),
            step_results=[{"success": False}],
        )
        assert partial["success"] is False
        assert partial["failure_reason"] == "step_success_false"
    finally:
        env.close()


@pytest.mark.parametrize(
    ("task_id", "joint_name", "final_position"),
    [
        ("open_door", "microwave_right_door_joint", np.deg2rad(86.0)),
        ("close_door", "microwave_right_door_joint", np.deg2rad(4.0)),
        ("pull_drawer", "microwave_drawer_joint", 0.095),
        ("push_drawer", "microwave_drawer_joint", 0.005),
        ("turn_knob_left_to_right", "microwave_lever_joint", np.deg2rad(-4.0)),
        ("turn_knob_right_to_left", "microwave_lever_joint", np.deg2rad(-86.0)),
    ],
)
def test_mechanism_success_requires_opposite_endpoint_to_target_transition(
    task_id: str,
    joint_name: str,
    final_position: float,
) -> None:
    spec = get_task(task_id)
    env = make_env(spec.initial_pose)
    try:
        initial = joint_position(env, joint_name)
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        env.data.qpos[env.model.jnt_qposadr[joint]] = final_position
        mujoco.mj_forward(env.model, env.data)
        result = evaluate_task(env, spec, initial_position=initial)
        assert result["success"] is True
        assert result["initial_endpoint_satisfied"] is True
        assert result["target_endpoint_satisfied"] is True
        assert result["direction_satisfied"] is True
        if task_id in {"pull_drawer", "push_drawer"}:
            assert result["door_open"] is True

        no_transition = evaluate_task(env, spec, initial_position=final_position)
        assert no_transition["success"] is False
        assert no_transition["initial_endpoint_satisfied"] is False
        assert no_transition["direction_satisfied"] is False
    finally:
        env.close()


def test_mechanism_success_rejects_stopping_before_target_endpoint() -> None:
    spec = get_task("turn_knob_left_to_right")
    env = make_env(spec.initial_pose)
    try:
        initial = joint_position(env, "microwave_lever_joint")
        joint = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_lever_joint"
        )
        env.data.qpos[env.model.jnt_qposadr[joint]] = np.deg2rad(-11.0)
        mujoco.mj_forward(env.model, env.data)
        result = evaluate_task(env, spec, initial_position=initial)
        assert result["success"] is False
        assert result["direction_satisfied"] is True
        assert result["target_endpoint_satisfied"] is False
    finally:
        env.close()


def test_drawer_transition_fails_if_door_is_not_kept_open() -> None:
    spec = get_task("pull_drawer")
    env = make_env(spec.initial_pose)
    try:
        initial = joint_position(env, "microwave_drawer_joint")
        drawer = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_drawer_joint"
        )
        door = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_right_door_joint"
        )
        env.data.qpos[env.model.jnt_qposadr[drawer]] = 0.095
        env.data.qpos[env.model.jnt_qposadr[door]] = 0.0
        mujoco.mj_forward(env.model, env.data)
        result = evaluate_task(env, spec, initial_position=initial)
        assert result["target_endpoint_satisfied"] is True
        assert result["door_open"] is False
        assert result["success"] is False
    finally:
        env.close()


def test_mechanism_success_requires_initial_position_argument() -> None:
    env = make_env()
    try:
        with pytest.raises(ValueError, match="initial joint position"):
            evaluate_task(env, get_task("open_door"))
    finally:
        env.close()


def _place_tiramisu_at_drawer_center(env: object) -> None:
    bounds = drawer_interior_bounds(env)
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "tiramisu_free")
    qpos = env.model.jnt_qposadr[joint]
    dof = env.model.jnt_dofadr[joint]
    env.data.qpos[qpos : qpos + 3] = (
        bounds["center_xy_m"][0],
        bounds["center_xy_m"][1],
        bounds["bottom_z"] + 0.0125,
    )
    env.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)


def test_tiramisu_success_requires_stable_released_drawer_support() -> None:
    spec = get_task("place_tiramisu_in_drawer")
    env = make_env(episode_config=sample_episode_config(spec.task_id, 0, "baseline"))
    try:
        for _ in range(100):
            mujoco.mj_step(env.model, env.data)
        initial = evaluate_task(env, spec)
        assert initial["success"] is False
        assert initial["placement"]["support_geom_contact"] is True

        _place_tiramisu_at_drawer_center(env)
        for _ in range(1_500):
            mujoco.mj_step(env.model, env.data)
        result = evaluate_task(env, spec)
        assert result["success"] is True
        assert result["placement"]["center_xy_inside"] is True
        assert result["placement"]["solid_xy_fraction"] == 1.0
        assert result["placement"]["supported_by_container"] is True
        assert result["placement"]["released"] is True
        assert result["placement"]["stable"] is True
        assert result["door_open"] is True
        assert result["drawer_open"] is True
    finally:
        env.close()


def test_drawer_success_region_moves_with_drawer_joint() -> None:
    closed = make_env(get_task("pull_drawer").initial_pose)
    opened = make_env(get_task("place_tiramisu_in_drawer").initial_pose)
    try:
        closed_bounds = drawer_interior_bounds(closed)
        opened_bounds = drawer_interior_bounds(opened)
        assert np.isclose(
            opened_bounds["center_xy_m"][1],
            closed_bounds["center_xy_m"][1] - 0.100,
        )
        assert np.isclose(
            opened_bounds["center_xy_m"][0], closed_bounds["center_xy_m"][0]
        )
        assert np.isclose(opened_bounds["bottom_z"], closed_bounds["bottom_z"])
    finally:
        closed.close()
        opened.close()
