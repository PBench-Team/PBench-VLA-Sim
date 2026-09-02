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
    from tasks.toaster.environment import make_env

    return make_env()


def _tic_tac_toe_env():
    from tasks.tic_tac_toe.catalog import load_states
    from tasks.tic_tac_toe.environment import make_env

    return make_env(load_states()[123], layout_seed=42)


SCENE_FACTORIES = [_desk_env, _microwave_env, _toaster_env, _tic_tac_toe_env]
SCENE_IDS = ["desk", "microwave", "toaster", "tic_tac_toe"]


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
