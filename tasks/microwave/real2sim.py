"""Replay one frozen real2sim drive of a microwave episode (production export of the real2sim pipeline).

A bundled drive pack (``tasks/microwave/data/real2sim_drives/``) holds, per real episode, the final 30 Hz
actuator targets ``q30`` of its level (A / B1 / B2 / B3) and the scene parameters: tiramisu pose and initial
mechanism state.  ``replay`` drives them exactly as the real2sim stage replay does:
- the arm starts at ``q30[0]`` (sim home, start of the home bridge);
- row ``k`` is the actuator target of control tick ``k``, i.e. ``physics_steps(k)`` steps of 1 ms;
- success is evaluated on the final state.

``on_pre_step(k, env)`` runs after the target of tick ``k`` is set and before its physics.  The dataset samples
are taken there: observation = state before the tick, action = the pending target.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tasks.common.arm import JOINTS
from tasks.common.cadence import physics_steps
from tasks.microwave.catalog import get_task
from tasks.microwave.config import sample_episode_config
from tasks.microwave.environment import make_env
from tasks.microwave.success import evaluate_task

DEFAULT_DRIVES_DIR = Path(__file__).resolve().parent / "data" / "real2sim_drives"
INIT_FIELDS = ("door_angle_rad", "drawer_extension_m", "lever_angle_rad")


def make_episode_env(meta: dict[str, Any]):
    spec = get_task(int(meta["task_index"]))
    cfg = sample_episode_config(spec.task_id, 0, "baseline")
    init = meta.get("init") or {}
    bad = set(init) - set(INIT_FIELDS)
    if bad:
        raise ValueError(f"unknown init fields {bad}")
    if init:
        cfg = replace(cfg, initial_pose=replace(cfg.initial_pose, **init))
    env = make_env(episode_config=cfg)
    if cfg.tiramisu is not None:
        cake = meta.get("tiramisu")
        if not isinstance(cake, dict):
            raise ValueError(f"{spec.task_id} needs a tiramisu pose")
        env.tiramisu_pose = replace(cfg.tiramisu, initial_center_m=tuple(cake["center"]),
                                    initial_yaw_rad=float(cake["yaw"]))
    return spec, cfg, env


def replay(meta: dict[str, Any], q30: np.ndarray,
           on_pre_step: Callable[[int, Any], None] | None = None) -> tuple[Any, dict[str, Any]]:
    """Drive ``q30``; return the open env (caller closes it) and ``{qpos, success, evaluation}``."""
    spec, cfg, env = make_episode_env(meta)
    env.reset()
    model, data = env.model, env.data
    qadr = np.asarray([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS])
    act = np.asarray([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS])
    data.qpos[qadr] = q30[0]
    data.ctrl[act] = q30[0]
    mujoco.mj_forward(model, data)
    lo, hi = model.actuator_ctrlrange[act].T
    targets = np.clip(q30, lo, hi)
    substeps_per_ms = round(0.001 / model.opt.timestep)
    if substeps_per_ms < 1 or not np.isclose(substeps_per_ms * model.opt.timestep, 0.001):
        raise ValueError("timestep must divide the production 1 ms step")
    qpos = []
    for k, target in enumerate(targets):
        data.ctrl[act] = target
        if on_pre_step is not None:
            on_pre_step(k, env)
        for _ in range(physics_steps(k) * substeps_per_ms):
            mujoco.mj_step(model, data)
        qpos.append(data.qpos[qadr].copy())
    if spec.is_long_horizon:
        ev = evaluate_task(env, spec, completed_steps=spec.steps,
                           step_results=[{"success": True, "task_id": s} for s in spec.steps])
    elif spec.task_id == "place_tiramisu_in_drawer":
        ev = evaluate_task(env, spec)
    else:
        p = cfg.initial_pose
        initial = {"open_door": p.door_angle_rad, "close_door": p.door_angle_rad,
                   "pull_drawer": p.drawer_extension_m, "push_drawer": p.drawer_extension_m,
                   }.get(spec.task_id, p.lever_angle_rad)
        ev = evaluate_task(env, spec, initial_position=initial)
    return env, {"qpos": np.asarray(qpos), "success": bool(ev["success"]), "evaluation": ev}


def task_order() -> list[str]:
    """Instructions in benchmark ``task_index`` order (dataset ``tasks.jsonl``)."""
    from tasks.microwave.catalog import TASKS

    return [t.instruction for t in sorted(TASKS, key=lambda t: t.task_index)]


__all__ = ["DEFAULT_DRIVES_DIR", "make_episode_env", "replay", "task_order"]


if __name__ == "__main__":
    from tasks.common.real2sim_export import main

    main("tasks.microwave.real2sim")
