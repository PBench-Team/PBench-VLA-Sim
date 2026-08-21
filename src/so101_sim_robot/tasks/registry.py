"""Explicit registry for typed simulation-evaluation task plugins."""

from __future__ import annotations

import importlib

from .api import TaskPlugin

TASK_PLUGINS = {
    "desk01_v2": "so101_sim_robot.tasks.desk01_v2",
    "tic_tac_toe": "so101_sim_robot.tasks.tic_tac_toe",
}


def task_ids() -> tuple[str, ...]:
    return tuple(sorted(TASK_PLUGINS))


def load_task(task_id: str) -> TaskPlugin:
    try:
        module_name = TASK_PLUGINS[task_id]
    except KeyError as error:
        raise ValueError(f"unsupported simulation task: {task_id!r}") from error
    plugin = getattr(importlib.import_module(module_name), "PLUGIN", None)
    descriptor = getattr(plugin, "descriptor", None)
    required = {
        "build_plan",
        "compile_benchmark",
        "validate_control",
        "run_episode",
        "build_metrics",
    }
    if (
        plugin is None
        or descriptor is None
        or descriptor.id != task_id
        or any(not callable(getattr(plugin, name, None)) for name in required)
    ):
        raise RuntimeError(f"task {task_id} does not export a matching typed PLUGIN")
    return plugin


__all__ = ["TASK_PLUGINS", "load_task", "task_ids"]
