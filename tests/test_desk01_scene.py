"""desk01 场景层的仿真侧断言（需要 MuJoCo）。纯 Python 部分见 test_desk01_catalog.py。"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasks.assets.desk.model import DESK_PHYSICS_TIMESTEP_S
from tasks.common.arm import Arm, SUBSTEPS
from tasks.common.scene_base import (
    ROBOT_BASE_Y_M,
    ROBOT_INITIAL_QPOS_RAD,
    ROBOT_JOINT_NAMES,
    SLIDING_FRICTION,
)
from tasks.desk01.feasibility.probe_easy_grasp import run_easy_grasp
from tasks.desk01.layout import instantiate_scene
from tasks.desk01.scene import get_scene, load_scenes, make_env

SCENE_IDS = [scene["scene_id"] for scene in load_scenes()]


@pytest.fixture(params=SCENE_IDS)
def env(request):
    environment = make_env(get_scene(request.param))
    yield environment
    environment.close()


def _arm_qpos(env) -> np.ndarray:
    values = []
    for name in ROBOT_JOINT_NAMES:
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        values.append(env.data.qpos[env.model.jnt_qposadr[joint]])
    return np.asarray(values)


def test_reset_uses_fixed_initial_pose_without_perturbation(env) -> None:
    assert np.array_equal(_arm_qpos(env), ROBOT_INITIAL_QPOS_RAD)
    env.data.qpos[:] += 0.01
    env.reset()
    assert np.array_equal(_arm_qpos(env), ROBOT_INITIAL_QPOS_RAD)


def test_all_collision_geoms_use_uniform_sliding_friction(env) -> None:
    collision_enabled = (env.model.geom_contype != 0) | (env.model.geom_conaffinity != 0)
    np.testing.assert_allclose(
        env.model.geom_friction[collision_enabled, 0], SLIDING_FRICTION
    )


def test_desk_physics_runs_at_intended_fifty_hz_control_rate(env) -> None:
    assert env.model.opt.timestep == pytest.approx(
        DESK_PHYSICS_TIMESTEP_S
    )
    assert SUBSTEPS * env.model.opt.timestep == pytest.approx(0.020)


def test_initial_state_has_no_penetration(env) -> None:
    for contact in env.data.contact:
        assert contact.dist >= 0.0


def test_initial_pose_is_inside_joint_limits(env) -> None:
    for name, value in zip(ROBOT_JOINT_NAMES, ROBOT_INITIAL_QPOS_RAD, strict=True):
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        low, high = env.model.jnt_range[joint]
        assert low <= value <= high


def test_robot_base_uses_shared_forward_shifted_position(env) -> None:
    # 基座前移 30 mm 已折进 scene_base.ROBOT_BASE_Y_M，由 apply_common_model_config
    # 一次施加；任务侧不应再做编译后手改。
    base = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "base")
    assert env.model.body_pos[base, 1] == ROBOT_BASE_Y_M


def test_qpos0_keeps_model_zero_pose(env) -> None:
    # 初态必须靠 reset_task_data 显式写入，不能写进 qpos0，否则 MuJoCo 会按
    # qpos-qpos0=0 把初态渲成零位伸展。
    for name in ROBOT_JOINT_NAMES:
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert env.model.qpos0[env.model.jnt_qposadr[joint]] == 0.0


def test_evaluate_reports_failure_at_initial_state(env) -> None:
    # 初态所有物块都在桌面上，任何「放入盒子」的 targets 都应判失败。
    targets = {block.name: env.boxes[0].name for block in env.blocks}
    result = env.evaluate(targets)
    assert result["success"] is False
    assert result["num_blocks"] == len(env.blocks)
    assert result["num_correct"] == 0


def test_leave_on_table_requires_release_support_and_stability() -> None:
    environment = make_env(get_scene("C"))
    try:
        Arm(environment.model, environment.data).step_frames(30)
        targets = {block.name: None for block in environment.blocks}
        settled = environment.evaluate(targets)
        assert settled["success"], settled

        block_name = environment.blocks[0].name
        body = mujoco.mj_name2id(
            environment.model,
            mujoco.mjtObj.mjOBJ_BODY,
            block_name,
        )
        joint = int(environment.model.body_jntadr[body])
        dof = int(environment.model.jnt_dofadr[joint])
        environment.data.qvel[dof] = 0.2
        mujoco.mj_forward(environment.model, environment.data)
        moving = environment.evaluate(targets)
        assert not moving["per_block"][block_name]
        assert not moving["placement_metrics"][block_name][
            environment.boxes[0].name
        ]["stable"]
    finally:
        environment.close()


def test_easy_grasp_probe_lifts_and_holds_cube() -> None:
    result = run_easy_grasp()
    assert result["success"], result


def test_randomized_box_body_uses_sampled_yaw() -> None:
    instance = instantiate_scene(get_scene("C"), 19, task_index=0)
    environment = make_env(instance)
    try:
        assert environment.instance == instance
        box = environment.boxes[0]
        body = mujoco.mj_name2id(
            environment.model, mujoco.mjtObj.mjOBJ_BODY, box.name
        )
        actual_x_axis = environment.data.xmat[body].reshape(3, 3)[:2, 0]
        expected_x_axis = np.array([np.cos(box.yaw_rad), np.sin(box.yaw_rad)])
        np.testing.assert_allclose(actual_x_axis, expected_x_axis, atol=1e-7)
    finally:
        environment.close()
