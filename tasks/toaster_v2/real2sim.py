"""Replay one frozen real2sim drive of a toaster episode (production export of the real2sim pipeline).

A drive pack (``artifacts/tasks/toaster_v2/real2sim/06_freeze/``) holds, per real episode, the final 30 Hz
actuator targets ``q30`` of its level (A / B1 / B2 / B3) and the scene parameters: layout and per-slice jitter.
``replay`` drives them exactly as the real2sim stage replay does:
- the arm holds home for ``SETTLE_TICKS`` so the bread settles;
- the task state is captured;
- row ``k`` is the actuator target of driven tick ``k``;
- the arm holds home for ``FINAL_SETTLE_TICKS``;
- ``evaluate_task`` judges the final state, including the return to home.

``on_pre_step(k, env)`` runs after the target of driven tick ``k`` is set and before its physics.  The dataset
samples are taken there: observation = state before the tick, action = the pending target.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tasks.common.arm import JOINTS
from tasks.common.cadence import physics_steps
from tasks.toaster_v2.catalog import TASKS, get_task, initial_profile_for
from tasks.toaster_v2.environment import make_env
from tasks.toaster_v2.instance import instance_from_profile
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v2.success import capture_task_state, evaluate_task

DEFAULT_DRIVES_DIR = Path(__file__).resolve().parent / "data" / "real2sim_drives"
SETTLE_TICKS = 15          # 0.5 s at home before the task state is captured
FINAL_SETTLE_TICKS = 36    # 1.2 s at home after the last target


def make_episode_env(meta: dict[str, Any]):
    scene = scene_for_layout(int(meta["layout"]))
    profile = initial_profile_for(int(meta["layout"]), meta["task_id"], episode=int(meta["real_episode"]))
    jitter = {b: tuple(v) for b, v in (meta.get("slice_jitter") or {}).items()}
    instance = instance_from_profile(profile, scene=scene, slice_jitter=jitter or None)
    return make_env(scene, instance=instance)


def replay(meta: dict[str, Any], q30: np.ndarray,
           on_pre_step: Callable[[int, Any], None] | None = None) -> tuple[Any, dict[str, Any]]:
    """Drive ``q30``; return the open env (caller closes it) and ``{qpos, success, evaluation}``."""
    spec = get_task(meta["task_id"])
    env = make_episode_env(meta)
    model, data = env.model, env.data
    act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS])
    qadr = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS])
    lo, hi = model.actuator_ctrlrange[act].T
    home = np.asarray(env.initial_qpos(), float)
    targets = np.clip(q30, lo, hi)
    env.reset()
    data.qpos[qadr] = home
    data.qvel[:] = 0.0
    data.ctrl[act] = home
    mujoco.mj_forward(model, data)
    tick = 0

    def advance():
        nonlocal tick
        for _ in range(physics_steps(tick)):
            mujoco.mj_step(model, data)
        tick += 1

    for _ in range(SETTLE_TICKS):
        advance()
    initial = capture_task_state(env)
    qpos = []
    for k, target in enumerate(targets):
        data.ctrl[act] = target
        if on_pre_step is not None:
            on_pre_step(k, env)
        advance()
        qpos.append(data.qpos[qadr].copy())
    for _ in range(FINAL_SETTLE_TICKS):
        advance()
    ev = evaluate_task(env, spec, initial_state=initial, completed_steps=spec.steps, robot_home_qpos_rad=home)
    return env, {"qpos": np.asarray(qpos), "success": bool(ev["success"]), "evaluation": ev}


def task_order() -> list[str]:
    """Instructions in catalog order ``task0`` ... (dataset ``tasks.jsonl``)."""
    return [t.instruction for t in sorted(TASKS, key=lambda t: int(t.task_id[4:]))]


__all__ = [
    "DEFAULT_DRIVES_DIR",
    "FINAL_SETTLE_TICKS",
    "SETTLE_TICKS",
    "make_episode_env",
    "replay",
    "task_order",
]


if __name__ == "__main__":
    from tasks.common.real2sim_export import main

    main("tasks.toaster_v2.real2sim")
