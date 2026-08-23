"""MuJoCo environment for the articulated microwave assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from tasks.assets.microwave.model import (
    MicrowavePose,
    compile_model,
    set_initial_joint_positions,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, reset_task_data


@dataclass
class MicrowaveEnv:
    model: mujoco.MjModel
    data: mujoco.MjData
    pose: MicrowavePose
    _camera_renderer: Any = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        reset_task_data(self.model, self.data)
        set_initial_joint_positions(self.model, self.data, self.pose)

    def initial_qpos(self) -> np.ndarray:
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


def make_env(pose: MicrowavePose = MicrowavePose()) -> MicrowaveEnv:
    model = compile_model("microwave", pose)
    env = MicrowaveEnv(model=model, data=mujoco.MjData(model), pose=pose)
    env.reset()
    return env


__all__ = ["MicrowaveEnv", "make_env"]
