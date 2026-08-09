"""Geometry and MuJoCo settling validation for tic-tac-toe v1 layouts."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.common.placement import body_aabb
from tasks.tic_tac_toe.environment import make_env
from tasks.tic_tac_toe.layout import (
    TicTacToeInstance,
    state_by_id,
    validate_instance_geometry,
)

INITIAL_PENETRATION_TOLERANCE_M = 1e-6
SETTLE_PENETRATION_LIMIT_M = 0.002
SETTLE_DRIFT_LIMIT_M = 0.002
MIN_PIECE_Z_M = -0.002
DEFAULT_SETTLE_STEPS = 250


@dataclass(frozen=True)
class LayoutPhysicsReport:
    passed: bool
    geometry_errors: tuple[str, ...]
    initial_penetrations: tuple[dict[str, Any], ...]
    robot_environment_contacts: tuple[dict[str, Any], ...]
    max_penetration_m: float
    max_piece_drift_m: float
    min_piece_z_m: float
    settle_seconds: float
    final_evaluation: dict[str, Any]
    timings_s: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "geometry_errors": list(self.geometry_errors),
            "initial_penetrations": list(self.initial_penetrations),
            "robot_environment_contacts": list(self.robot_environment_contacts),
            "max_penetration_m": self.max_penetration_m,
            "max_piece_drift_m": self.max_piece_drift_m,
            "min_piece_z_m": self.min_piece_z_m,
            "settle_seconds": self.settle_seconds,
            "final_evaluation": self.final_evaluation,
            "timings_s": dict(self.timings_s),
        }


def _geom_name(model: mujoco.MjModel, geom: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or f"geom_{geom}"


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
    contacts = []
    for contact in data.contact:
        body1 = int(model.geom_bodyid[int(contact.geom1)])
        body2 = int(model.geom_bodyid[int(contact.geom2)])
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
    instance: TicTacToeInstance,
    *,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
) -> LayoutPhysicsReport:
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    started = perf_counter()
    state = state_by_id(instance.state_id)
    geometry_errors = tuple(validate_instance_geometry(state, instance))
    if geometry_errors:
        return LayoutPhysicsReport(
            passed=False,
            geometry_errors=geometry_errors,
            initial_penetrations=(),
            robot_environment_contacts=(),
            max_penetration_m=0.0,
            max_piece_drift_m=0.0,
            min_piece_z_m=0.0,
            settle_seconds=0.0,
            final_evaluation={},
            timings_s={"physics_validation": perf_counter() - started},
        )
    build_started = perf_counter()
    env = make_env(instance)
    build_seconds = perf_counter() - build_started
    try:
        robot_bodies = _robot_body_ids(env.model)
        initial_penetrations = tuple(
            {
                "geom1": _geom_name(env.model, int(contact.geom1)),
                "geom2": _geom_name(env.model, int(contact.geom2)),
                "depth_m": -float(contact.dist),
            }
            for contact in env.data.contact
            if contact.dist < -INITIAL_PENETRATION_TOLERANCE_M
        )
        robot_contacts = _robot_environment_contacts(env.model, env.data, robot_bodies)
        initial = {
            piece.name: np.asarray(
                env.data.xpos[
                    mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, piece.name)
                ],
                dtype=float,
            ).copy()
            for piece in instance.pieces
        }
        max_penetration = max(
            (max(0.0, -float(contact.dist)) for contact in env.data.contact),
            default=0.0,
        )
        settle_started = perf_counter()
        for _ in range(settle_steps):
            mujoco.mj_step(env.model, env.data)
            max_penetration = max(
                max_penetration,
                max(
                    (max(0.0, -float(contact.dist)) for contact in env.data.contact),
                    default=0.0,
                ),
            )
            if not robot_contacts:
                robot_contacts.extend(
                    _robot_environment_contacts(env.model, env.data, robot_bodies)
                )
        final = {
            piece.name: np.asarray(
                env.data.xpos[
                    mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, piece.name)
                ],
                dtype=float,
            ).copy()
            for piece in instance.pieces
        }
        max_drift = max(
            (float(np.linalg.norm(final[name] - initial[name])) for name in initial),
            default=0.0,
        )
        min_z = min(
            (body_aabb(env.model, env.data, piece.name)[0][2] for piece in instance.pieces),
            default=0.0,
        )
        evaluation = env.evaluate()
        preplaced_preserved = bool(evaluation["board_state_preserved"])
        passed = bool(
            not initial_penetrations
            and not robot_contacts
            and max_penetration <= SETTLE_PENETRATION_LIMIT_M
            and max_drift <= SETTLE_DRIFT_LIMIT_M
            and min_z >= MIN_PIECE_Z_M
            and preplaced_preserved
        )
        return LayoutPhysicsReport(
            passed=passed,
            geometry_errors=(),
            initial_penetrations=initial_penetrations,
            robot_environment_contacts=tuple(robot_contacts),
            max_penetration_m=float(max_penetration),
            max_piece_drift_m=max_drift,
            min_piece_z_m=float(min_z),
            settle_seconds=settle_steps * float(env.model.opt.timestep),
            final_evaluation=evaluation,
            timings_s={
                "environment_build": build_seconds,
                "physics_settle_validation": perf_counter() - settle_started,
            },
        )
    finally:
        env.close()


__all__ = ["DEFAULT_SETTLE_STEPS", "LayoutPhysicsReport", "validate_instance_physics"]
