"""MuJoCo environment for the operable toaster assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from tasks.assets.toaster.model import ToasterScene, compile_model
from tasks.common.scene_base import ROBOT_JOINT_NAMES
from tasks.toaster_v2.instance import ToasterInstance, apply_instance
from tasks.toaster_v2.layout import DEFAULT_LAYOUT_ID, scene_for_layout

if TYPE_CHECKING:
    import mujoco

DEFAULT_SCENE = scene_for_layout(DEFAULT_LAYOUT_ID)
TOASTER_ARM_JOINT_NAMES = ROBOT_JOINT_NAMES[:5]


@dataclass
class ToasterEnv:
    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    scene: ToasterScene
    instance: ToasterInstance | None = None
    _camera_renderer: Any = field(default=None, init=False, repr=False)
    _reset_generation: int = field(default=0, init=False, repr=False)

    def reset(self) -> None:
        from tasks.common.scene_base import reset_task_data

        reset_task_data(self.model, self.data)
        if self.instance is not None:
            apply_instance(self.model, self.data, self.instance)
        self._reset_generation += 1

    @property
    def reset_generation(self) -> int:
        """Monotonic task-state reset counter used by episode quality gates."""

        return self._reset_generation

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


def make_env(
    scene: ToasterScene = DEFAULT_SCENE,
    *,
    instance: ToasterInstance | None = None,
) -> ToasterEnv:
    import mujoco

    model = compile_model("toaster", scene)
    data = mujoco.MjData(model)
    env = ToasterEnv(model=model, data=data, scene=scene, instance=instance)
    env.reset()
    return env


def arm_dynamics_snapshot(model: "mujoco.MjModel") -> dict[str, Any]:
    """Return the resolved Menagerie dynamics without overriding the asset."""

    import mujoco

    joints: dict[str, dict[str, float]] = {}
    for name in TOASTER_ARM_JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )
        joints[name] = {
            "actuator_kp": float(model.actuator_gainprm[actuator_id, 0]),
            "actuator_kv": float(-model.actuator_biasprm[actuator_id, 2]),
            "joint_damping": float(model.dof_damping[model.jnt_dofadr[joint_id]]),
        }
    return {"source": "SO101_menagerie_asset", "joints": joints}


__all__ = [
    "DEFAULT_SCENE",
    "TOASTER_ARM_JOINT_NAMES",
    "ToasterEnv",
    "arm_dynamics_snapshot",
    "make_env",
]
