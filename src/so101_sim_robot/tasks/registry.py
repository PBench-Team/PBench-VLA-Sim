"""Small task dispatch layer for simulation evaluation."""

from __future__ import annotations

import importlib
from types import ModuleType

TASK_MODULES = {
    "desk01": "so101_sim_robot.tasks.desk01",
    "tic_tac_toe": "so101_sim_robot.tasks.tic_tac_toe",
}


def load_task(task_id: str) -> ModuleType:
    try:
        module_name = TASK_MODULES[task_id]
    except KeyError as error:
        raise ValueError(f"unsupported simulation task: {task_id!r}") from error
    return importlib.import_module(module_name)


__all__ = ["TASK_MODULES", "load_task"]
