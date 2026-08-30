from __future__ import annotations

import mujoco
import pytest

from tasks.common.scene_base import TABLE_CENTER_M, TABLE_THICKNESS_M
from tasks.toaster_v2.instance import BREAD_FREE_JOINT_BY_ID, instance_for_task
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v3.environment import make_env
from tasks.toaster_v3.pose import PoseShift
from tasks.toaster_v3.layout import scene_for_pose


def _body_z(env, name: str) -> float:
    body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert body >= 0
    return float(env.data.xpos[body, 2])


def _geom_z(env, name: str) -> float:
    geom = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert geom >= 0
    return float(env.data.geom_xpos[geom, 2])


def test_zero_table_offset_matches_registered_heights() -> None:
    scene = scene_for_layout(0)
    env = make_env(scene, table_z_m=0.0)
    try:
        table_top = _geom_z(env, "table") + TABLE_THICKNESS_M / 2.0
        assert table_top == pytest.approx(0.0, abs=1e-9)
        assert _body_z(env, "toaster") == pytest.approx(0.0, abs=1e-9)
        assert env.model.body_pos[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "base"), 2
        ] == pytest.approx(0.0, abs=1e-9)
    finally:
        env.close()


def test_table_z_lifts_furniture_not_the_robot() -> None:
    dz = 0.010
    scene = scene_for_pose(0, PoseShift(toaster_xy_m=(0.004, 0.0)))
    from tasks.toaster_v2.catalog import get_task

    env = make_env(
        scene,
        instance=instance_for_task(get_task("task3"), scene=scene),
        table_z_m=dz,
    )
    try:
        table_top = _geom_z(env, "table") + TABLE_THICKNESS_M / 2.0
        assert table_top == pytest.approx(dz, abs=1e-8)
        assert _body_z(env, "toaster") == pytest.approx(dz, abs=1e-8)
        assert _body_z(env, "toaster_bread_box_assembly") == pytest.approx(
            scene.bread_box_center_m[2] + dz, abs=1e-8
        )
        assert env.model.body_pos[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "base"), 2
        ] == pytest.approx(0.0, abs=1e-9)
        joint = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, BREAD_FREE_JOINT_BY_ID["left"]
        )
        bread_z = float(env.data.qpos[env.model.jnt_qposadr[joint] + 2])
        env.reset()
        bread_z_again = float(env.data.qpos[env.model.jnt_qposadr[joint] + 2])
        assert bread_z_again == pytest.approx(bread_z, abs=1e-9)
        assert bread_z > dz
        assert env.scene.toaster_center_xy_m[0] == pytest.approx(
            scene_for_layout(0).toaster_center_xy_m[0] + 0.004
        )
        assert TABLE_CENTER_M[2] == pytest.approx(-TABLE_THICKNESS_M / 2.0)
    finally:
        env.close()
