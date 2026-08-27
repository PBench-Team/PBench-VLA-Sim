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
from tasks.microwave.config import MicrowaveEpisodeConfig, TiramisuEpisodePose


@dataclass
class MicrowaveEnv:
    model: mujoco.MjModel
    data: mujoco.MjData
    pose: MicrowavePose
    episode_config: MicrowaveEpisodeConfig | None = None
    tiramisu_pose: TiramisuEpisodePose | None = None
    _camera_renderer: Any = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        reset_task_data(self.model, self.data)
        set_initial_joint_positions(self.model, self.data, self.pose)
        if self.tiramisu_pose is not None:
            self._set_tiramisu_pose(self.tiramisu_pose)

    def _set_tiramisu_pose(self, pose: TiramisuEpisodePose) -> None:
        joint = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "tiramisu_free"
        )
        address = int(self.model.jnt_qposadr[joint])
        dof = int(self.model.jnt_dofadr[joint])
        half_yaw = pose.initial_yaw_rad / 2.0
        self.data.qpos[address : address + 3] = pose.initial_center_m
        self.data.qpos[address + 3 : address + 7] = (
            np.cos(half_yaw),
            0.0,
            0.0,
            np.sin(half_yaw),
        )
        self.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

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


def make_env(
    pose: MicrowavePose = MicrowavePose(),
    *,
    episode_config: MicrowaveEpisodeConfig | None = None,
    tiramisu_pose: TiramisuEpisodePose | None = None,
) -> MicrowaveEnv:
    if episode_config is not None:
        if pose != MicrowavePose() and pose != episode_config.initial_pose:
            raise ValueError("pose and episode_config.initial_pose disagree")
        pose = episode_config.initial_pose
        if tiramisu_pose is not None and tiramisu_pose != episode_config.tiramisu:
            raise ValueError("tiramisu_pose and episode_config.tiramisu disagree")
        tiramisu_pose = episode_config.tiramisu
    model = compile_model(
        "microwave",
        pose,
        include_tiramisu=tiramisu_pose is not None,
    )
    env = MicrowaveEnv(
        model=model,
        data=mujoco.MjData(model),
        pose=pose,
        episode_config=episode_config,
        tiramisu_pose=tiramisu_pose,
    )
    env.reset()
    return env


__all__ = ["MicrowaveEnv", "make_env"]
