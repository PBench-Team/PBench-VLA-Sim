"""Toaster environment with an optional table-height offset.

The robot base stays at z=0.  The table geom, toaster, bread box, and seated
bread all move together.  Applied after ``compile_model`` so toaster_v2 and the
shared asset stay unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tasks.assets.toaster.model import ToasterScene, compile_model
from tasks.toaster_v2.instance import BREAD_FREE_JOINT_BY_ID, ToasterInstance, apply_instance

if TYPE_CHECKING:
    import mujoco

_FURNITURE_BODIES = ("toaster", "toaster_bread_box_assembly")


def apply_table_z_to_model(model: "mujoco.MjModel", table_z_m: float) -> None:
    """Lift the table and everything on it.  Call once after compile."""

    import mujoco

    dz = float(table_z_m)
    if abs(dz) < 1e-12:
        return
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    if table < 0:
        raise ValueError("model is missing geom 'table'")
    model.geom_pos[table, 2] += dz
    for name in _FURNITURE_BODIES:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            raise ValueError(f"model is missing body {name!r}")
        model.body_pos[body, 2] += dz


def lift_bread(model: "mujoco.MjModel", data: "mujoco.MjData", table_z_m: float) -> None:
    """Move seated slices with the table after ``apply_instance`` overwrote qpos."""

    import mujoco

    dz = float(table_z_m)
    if abs(dz) < 1e-12:
        return
    for bread in ("left", "right"):
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, BREAD_FREE_JOINT_BY_ID[bread]
        )
        data.qpos[model.jnt_qposadr[joint] + 2] += dz
    mujoco.mj_forward(model, data)


@dataclass
class ToasterEnv:
    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    scene: ToasterScene
    instance: ToasterInstance | None = None
    table_z_m: float = 0.0
    _camera_renderer: Any = field(default=None, init=False, repr=False)
    _reset_generation: int = field(default=0, init=False, repr=False)

    def reset(self) -> None:
        from tasks.common.scene_base import reset_task_data

        reset_task_data(self.model, self.data)
        if self.instance is not None:
            apply_instance(self.model, self.data, self.instance)
        lift_bread(self.model, self.data, self.table_z_m)
        self._reset_generation += 1

    @property
    def reset_generation(self) -> int:
        return self._reset_generation

    def initial_qpos(self) -> Any:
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
    scene: ToasterScene,
    *,
    instance: ToasterInstance | None = None,
    table_z_m: float = 0.0,
) -> ToasterEnv:
    import mujoco

    model = compile_model("toaster_v3", scene)
    apply_table_z_to_model(model, table_z_m)
    data = mujoco.MjData(model)
    env = ToasterEnv(
        model=model, data=data, scene=scene, instance=instance, table_z_m=table_z_m
    )
    env.reset()
    return env


__all__ = [
    "ToasterEnv",
    "apply_table_z_to_model",
    "lift_bread",
    "make_env",
]
