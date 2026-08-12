"""MuJoCo environment for the operable toaster assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from tasks.assets.toaster.model import ToasterScene, compile_model

if TYPE_CHECKING:
    import mujoco

DEFAULT_SCENE = ToasterScene()


@dataclass
class ToasterEnv:
    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    scene: ToasterScene
    _camera_renderer: Any = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        from tasks.common.scene_base import reset_task_data

        reset_task_data(self.model, self.data)

    def initial_qpos(self) -> np.ndarray:
        from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD

        return ROBOT_INITIAL_QPOS_RAD.copy()

    def render_cameras(self) -> dict[str, Any]:
        from tasks.common.scene_base import TaskCameraRenderer

        if self._camera_renderer is None:
            self._camera_renderer = TaskCameraRenderer(self.model)
        return self._camera_renderer.render(self.data)

    def close(self) -> None:
        if self._camera_renderer is not None:
            self._camera_renderer.close()
            self._camera_renderer = None


def make_env(scene: ToasterScene = DEFAULT_SCENE) -> ToasterEnv:
    import mujoco

    model = compile_model("toaster", scene)
    data = mujoco.MjData(model)
    env = ToasterEnv(model=model, data=data, scene=scene)
    env.reset()
    return env


__all__ = ["DEFAULT_SCENE", "ToasterEnv", "make_env"]

