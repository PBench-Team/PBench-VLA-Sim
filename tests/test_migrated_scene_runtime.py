from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np
import pytest


def _desk_env():
    from tasks.desk01_v2.catalog import get_scene
    from tasks.desk01_v2.environment import make_env
    from tasks.desk01_v2.layout import instantiate_scene

    scene = get_scene("D1")
    return make_env(scene, instance=instantiate_scene(scene, 300000, task_index=0))


def _microwave_env():
    from tasks.microwave.environment import make_env

    return make_env()


def _toaster_env():
    from tasks.toaster_v2.environment import make_env

    return make_env()


def _tic_tac_toe_env():
    from tasks.tic_tac_toe.catalog import load_states
    from tasks.tic_tac_toe.environment import make_env

    return make_env(load_states()[123], layout_seed=42)


SCENE_FACTORIES = [_desk_env, _microwave_env, _toaster_env, _tic_tac_toe_env]
SCENE_IDS = ["desk", "microwave", "toaster", "tic_tac_toe"]

CAMERA_NAMES = ("wrist_cam", "overhead_left_cam", "overhead_right_cam")


def _camera_config(model: mujoco.MjModel) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    config = {}
    for name in CAMERA_NAMES:
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        assert camera >= 0
        config[name] = (
            model.cam_pos[camera].copy(),
            model.cam_quat[camera].copy(),
            float(model.cam_fovy[camera]),
        )
    return config


def test_formal_tasks_share_the_toaster_v2_camera_config() -> None:
    reference_env = _toaster_env()
    try:
        reference = _camera_config(reference_env.model)
    finally:
        reference_env.close()

    for factory in (_desk_env, _microwave_env, _tic_tac_toe_env):
        env = factory()
        try:
            actual = _camera_config(env.model)
            for name in CAMERA_NAMES:
                np.testing.assert_allclose(actual[name][0], reference[name][0])
                np.testing.assert_allclose(actual[name][1], reference[name][1])
                assert actual[name][2] == pytest.approx(reference[name][2])
        finally:
            env.close()


@pytest.mark.parametrize(
    "factory",
    SCENE_FACTORIES,
    ids=SCENE_IDS,
)
def test_scene_compiles_resets_and_advances(factory: Callable[[], Any]) -> None:
    env = factory()
    try:
        env.reset()
        for _ in range(10):
            mujoco.mj_step(env.model, env.data)
        assert np.isfinite(env.data.qpos).all()
        assert np.isfinite(env.data.qvel).all()
        assert env.data.time > 0.0
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("RUN_MUJOCO_RENDER_TEST") != "1",
    reason="requires a production MuJoCo GL context",
)
@pytest.mark.parametrize("factory", SCENE_FACTORIES, ids=SCENE_IDS)
def test_scene_renders_three_nonempty_cameras_after_250_steps(
    factory: Callable[[], Any],
) -> None:
    env = factory()
    try:
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        assert np.isfinite(env.data.qpos).all()
        assert np.isfinite(env.data.qvel).all()
        rendered = env.render_cameras()
        assert set(rendered) == {
            "wrist_camera",
            "overhead_left_camera",
            "overhead_right_camera",
        }
        for image in rendered.values():
            array = np.asarray(image)
            assert array.shape == (480, 640, 3)
            assert np.isfinite(array).all()
            assert np.ptp(array) > 0
    finally:
        env.close()
