from __future__ import annotations

import numpy as np
import pytest

from sim_collect_studio.registry import (
    FAMILIES,
    get_task,
    list_tasks,
    open_world,
)
from tasks.common.arm import Arm
from tasks.common.leader_map import (
    DATASET_FPS,
    LeaderActionMapper,
    physics_steps_per_sample,
)
from tasks.microwave.catalog import TASKS as MICROWAVE_TASKS
from tasks.toaster.catalog import TASKS as TOASTER_TASKS
from tasks.toaster.instance import instance_for_task


def test_task_list_matches_catalogs_exactly():
    """采集台不新增任务定义，清单必须逐条等于两个 catalog。"""
    tasks = list_tasks()
    expected = [
        ("microwave", spec.task_id, spec.instruction) for spec in MICROWAVE_TASKS
    ] + [("toaster", spec.task_id, spec.instruction) for spec in TOASTER_TASKS]
    assert [(t.family, t.task_id, t.instruction) for t in tasks] == expected
    assert {t.family for t in tasks} == set(FAMILIES)


def test_get_task_rejects_unknown():
    with pytest.raises(ValueError):
        get_task("microwave", "no_such_task")
    with pytest.raises(ValueError):
        get_task("fridge", "open_door")


def test_open_world_rejects_unknown_family():
    with pytest.raises(ValueError):
        open_world("fridge")


@pytest.mark.parametrize("family", FAMILIES)
def test_same_family_task_switch_does_not_recompile(family):
    """同族切任务必须复用同一个编译模型，否则采集台每次切任务都要卡几秒。"""
    world = open_world(family)
    try:
        task_ids = [task.task_id for task in list_tasks() if task.family == family]
        world.select(task_ids[0])
        first_model, first_data = world.model, world.data
        for task_id in task_ids[1:]:
            world.select(task_id)
            assert world.model is first_model
            assert world.data is first_data
    finally:
        world.close()


def test_toaster_select_applies_the_catalog_instance():
    """切任务后场景里的面包位姿必须等于该任务 profile 的初态。"""
    world = open_world("toaster")
    try:
        for task_id in ("press_black", "bread_to_toaster"):
            world.select(task_id)
            instance = instance_for_task(task_id)
            for bread, pose in instance.bread_poses.items():
                body = f"toaster_bread_{bread}"
                joint = _freejoint_qpos(world, body)
                np.testing.assert_allclose(joint[:3], pose.position_m, atol=1e-9)
                np.testing.assert_allclose(joint[3:7], pose.quaternion_wxyz, atol=1e-9)
    finally:
        world.close()


def test_microwave_select_applies_each_catalog_pose():
    world = open_world("microwave")
    try:
        world.select("open_door")
        assert _scalar_joint_qpos(world, "microwave_right_door_joint") == 0.0
        world.select("close_door")
        assert np.isclose(
            _scalar_joint_qpos(world, "microwave_right_door_joint"), np.pi / 2.0
        )
        world.select("push_drawer")
        assert np.isclose(_scalar_joint_qpos(world, "microwave_drawer_joint"), 0.100)
    finally:
        world.close()


def test_reset_restores_the_task_initial_state():
    """reset 后必须回到初态：这是采集台唯一从 tasks/ 借用的东西。"""
    world = open_world("microwave")
    try:
        world.select("open_door")
        before = world.data.qpos.copy()
        world.data.qpos[:] += 0.05
        world.reset()
        np.testing.assert_allclose(world.data.qpos, before, atol=1e-12)
    finally:
        world.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_physics_steps_are_exactly_25_hz(family):
    world = open_world(family)
    try:
        assert physics_steps_per_sample(world.model, DATASET_FPS) == 40
    finally:
        world.close()


def test_leader_mapper_clips_to_actuator_range_only():
    """唯一保留的限制是执行器 ctrlrange，那是物理必需而不是质量门禁。"""
    world = open_world("microwave")
    try:
        arm = Arm(world.model, world.data)
        mapper = LeaderActionMapper(arm, wrist_roll_offset_deg=0.0)
        # 前 5 关节给出远超量程的角度，夹爪给满量程百分比。
        action = {
            "shoulder_pan.pos": 400.0,
            "shoulder_lift.pos": -400.0,
            "elbow_flex.pos": 400.0,
            "wrist_flex.pos": -400.0,
            "wrist_roll.pos": 400.0,
            "gripper.pos": 100.0,
        }
        unclipped = mapper.map_unclipped(action)
        clipped = mapper.map(action)
        assert np.any(unclipped > arm.hi) or np.any(unclipped < arm.lo)
        assert np.all(clipped <= arm.hi + 1e-12)
        assert np.all(clipped >= arm.lo - 1e-12)
        # 夹爪 100% 落在上限，0% 落在下限。
        assert clipped[5] == pytest.approx(arm.hi[5])
        action["gripper.pos"] = 0.0
        assert mapper.map(action)[5] == pytest.approx(arm.lo[5])
    finally:
        world.close()


def test_leader_mapper_requires_all_six_motors():
    world = open_world("microwave")
    try:
        mapper = LeaderActionMapper(
            Arm(world.model, world.data), wrist_roll_offset_deg=0.0
        )
        with pytest.raises(KeyError):
            mapper.map({"shoulder_pan.pos": 0.0})
    finally:
        world.close()


def _freejoint_qpos(world, body_name: str) -> np.ndarray:
    import mujoco

    body = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    assert body >= 0, f"模型缺少 body {body_name}"
    joint = int(world.model.body_jntadr[body])
    address = int(world.model.jnt_qposadr[joint])
    return world.data.qpos[address : address + 7].copy()


def _scalar_joint_qpos(world, joint_name: str) -> float:
    import mujoco

    joint = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return float(world.data.qpos[world.model.jnt_qposadr[joint]])
