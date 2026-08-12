"""MuJoCo environment for one deterministic tic-tac-toe state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from tasks.assets.tic_tac_toe.model import compile_model
from tasks.tic_tac_toe.catalog import StateSpec
from tasks.tic_tac_toe.layout import (
    TicTacToeInstance,
    cell_world_center,
    instantiate_state,
    state_by_id,
)

if TYPE_CHECKING:
    import mujoco


@dataclass
class TicTacToeEnv:
    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    state: StateSpec
    instance: TicTacToeInstance
    _camera_renderer: Any = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        from tasks.common.scene_base import reset_task_data

        reset_task_data(self.model, self.data)

    def initial_qpos(self) -> np.ndarray:
        from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD

        return ROBOT_INITIAL_QPOS_RAD.copy()

    def evaluate(self) -> dict[str, Any]:
        from tasks.tic_tac_toe.success import evaluate

        return evaluate(self)

    def target_center(self, cell: int | None = None):
        target = self.state["optimal_cell"] if cell is None else cell
        return cell_world_center(self.instance.board, target)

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
    state: StateSpec | str | TicTacToeInstance,
    *,
    instance: TicTacToeInstance | None = None,
    layout_seed: int = 0,
) -> TicTacToeEnv:
    import mujoco

    if isinstance(state, TicTacToeInstance):
        if instance is not None:
            raise ValueError("instance was provided twice")
        instance = state
        spec = state_by_id(instance.state_id)
    else:
        spec = state_by_id(state) if isinstance(state, str) else state
    if instance is None:
        instance = instantiate_state(spec, layout_seed)
    if instance.state_id != spec["state_id"]:
        raise ValueError("instance and catalog state do not match")
    model = compile_model("tic_tac_toe", instance.board, instance.pieces)
    data = mujoco.MjData(model)
    env = TicTacToeEnv(model=model, data=data, state=spec, instance=instance)
    env.reset()
    return env


__all__ = ["TicTacToeEnv", "make_env"]
