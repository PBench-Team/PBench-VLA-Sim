"""MuJoCo-backed validation for randomized desk01 scene instances."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.common.placement import body_aabb
from tasks.desk01.layout import SceneInstance, validate_instance_geometry
from tasks.desk01.catalog import get_scene
from tasks.desk01.environment import make_env

INITIAL_PENETRATION_TOLERANCE_M = 1e-6
SETTLE_PENETRATION_LIMIT_M = 0.002
SETTLE_DRIFT_LIMIT_M = 0.002
MIN_BLOCK_Z_M = -0.002
DEFAULT_SETTLE_STEPS = 250


@dataclass(frozen=True)
class LayoutPhysicsReport:
    """Structured result used by probes, tests, and the web editor."""

    passed: bool
    geometry_errors: tuple[str, ...]
    initial_penetrations: tuple[dict[str, Any], ...]
    robot_environment_contacts: tuple[dict[str, Any], ...]
    max_penetration_m: float
    max_block_drift_m: float
    min_block_z_m: float
    settle_seconds: float
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "geometry_errors": list(self.geometry_errors),
            "initial_penetrations": list(self.initial_penetrations),
            "robot_environment_contacts": list(self.robot_environment_contacts),
            "max_penetration_m": self.max_penetration_m,
            "max_block_drift_m": self.max_block_drift_m,
            "min_block_z_m": self.min_block_z_m,
            "settle_seconds": self.settle_seconds,
            "timings_s": dict(self.timings_s),
        }


def _geom_name(model: mujoco.MjModel, geom: int) -> str:
    return (
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or f"geom_{geom}"
    )


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    bodies: set[int] = set()
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == base:
                bodies.add(body)
                break
            cursor = int(model.body_parentid[cursor])
    return bodies


def _robot_environment_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_bodies: set[int],
) -> list[dict[str, Any]]:
    contacts: list[dict[str, Any]] = []
    for contact in data.contact:
        body1 = int(model.geom_bodyid[contact.geom1])
        body2 = int(model.geom_bodyid[contact.geom2])
        if (body1 in robot_bodies) == (body2 in robot_bodies):
            continue
        contacts.append(
            {
                "geom1": _geom_name(model, int(contact.geom1)),
                "geom2": _geom_name(model, int(contact.geom2)),
                "distance_m": float(contact.dist),
            }
        )
    return contacts


def validate_instance_physics(
    instance: SceneInstance,
    *,
    scene: dict[str, Any] | None = None,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
) -> LayoutPhysicsReport:
    """Compile, settle, and validate one exact randomized layout."""
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    scene = get_scene(instance.scene_id) if scene is None else scene
    validation_started = perf_counter()
    geometry_errors = tuple(validate_instance_geometry(scene, instance))
    if geometry_errors:
        return LayoutPhysicsReport(
            passed=False,
            geometry_errors=geometry_errors,
            initial_penetrations=(),
            robot_environment_contacts=(),
            max_penetration_m=0.0,
            max_block_drift_m=0.0,
            min_block_z_m=0.0,
            settle_seconds=0.0,
            timings_s={
                "physics_validation": perf_counter() - validation_started,
            },
        )

    environment_started = perf_counter()
    env = make_env(scene, instance=instance)
    environment_build_s = perf_counter() - environment_started
    model, data = env.model, env.data
    physics_started = perf_counter()
    try:
        robot_bodies = _robot_body_ids(model)
        initial_penetrations = tuple(
            {
                "geom1": _geom_name(model, int(contact.geom1)),
                "geom2": _geom_name(model, int(contact.geom2)),
                "depth_m": -float(contact.dist),
            }
            for contact in data.contact
            if contact.dist < -INITIAL_PENETRATION_TOLERANCE_M
        )
        robot_contacts: list[dict[str, Any]] = _robot_environment_contacts(
            model, data, robot_bodies
        )
        initial = {
            block.name: np.asarray(
                data.xpos[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block.name)
                ],
                dtype=float,
            ).copy()
            for block in env.blocks
        }
        max_penetration = max(
            (max(0.0, -float(contact.dist)) for contact in data.contact),
            default=0.0,
        )
        for _ in range(settle_steps):
            mujoco.mj_step(model, data)
            max_penetration = max(
                max_penetration,
                max(
                    (max(0.0, -float(contact.dist)) for contact in data.contact),
                    default=0.0,
                ),
            )
            if not robot_contacts:
                robot_contacts.extend(
                    _robot_environment_contacts(model, data, robot_bodies)
                )
        final = {
            block.name: np.asarray(
                data.xpos[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block.name)
                ],
                dtype=float,
            ).copy()
            for block in env.blocks
        }
        max_drift = max(
            (float(np.linalg.norm(final[name] - initial[name])) for name in initial),
            default=0.0,
        )
        min_z = min(
            (float(body_aabb(model, data, block.name)[0][2]) for block in env.blocks),
            default=0.0,
        )
        passed = bool(
            not initial_penetrations
            and not robot_contacts
            and max_penetration <= SETTLE_PENETRATION_LIMIT_M
            and max_drift <= SETTLE_DRIFT_LIMIT_M
            and min_z >= MIN_BLOCK_Z_M
        )
        return LayoutPhysicsReport(
            passed=passed,
            geometry_errors=(),
            initial_penetrations=initial_penetrations,
            robot_environment_contacts=tuple(robot_contacts),
            max_penetration_m=float(max_penetration),
            max_block_drift_m=max_drift,
            min_block_z_m=min_z,
            settle_seconds=settle_steps * float(model.opt.timestep),
            timings_s={
                "environment_build": environment_build_s,
                "physics_settle_validation": perf_counter() - physics_started,
            },
        )
    finally:
        env.close()


__all__ = [
    "DEFAULT_SETTLE_STEPS",
    "LayoutPhysicsReport",
    "validate_instance_physics",
]
