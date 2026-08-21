"""Layered physical and semantic success for tic-tac-toe placement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from tasks.common.placement import collision_geoms
from tasks.tic_tac_toe.layout import footprint_inside_cell

if TYPE_CHECKING:
    from tasks.tic_tac_toe.environment import TicTacToeEnv

LINEAR_SPEED_LIMIT_M_S = 0.05
ANGULAR_SPEED_LIMIT_RAD_S = 0.5


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    result: set[int] = set()
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == base:
                result.add(body)
                break
            cursor = int(model.body_parentid[cursor])
    return result


def _piece_corners_xy(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
) -> np.ndarray:
    corners = []
    for geom in collision_geoms(model, body_name):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("tic-tac-toe pieces require box collision geoms")
        half = np.asarray(model.geom_size[geom], dtype=float)
        local = np.array(
            [
                [sx * half[0], sy * half[1], sz * half[2]]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        )
        rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)
        world = local @ rotation.T + np.asarray(data.geom_xpos[geom], dtype=float)
        corners.extend(world[:, :2])
    if not corners:
        raise ValueError(f"piece {body_name!r} has no collision geom")
    return np.asarray(corners, dtype=float)


def _piece_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    *,
    robot_bodies: set[int],
) -> tuple[bool, bool]:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    board = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "board")
    board_contact = False
    robot_contact = False
    for contact in data.contact:
        bodies = {
            int(model.geom_bodyid[int(contact.geom1)]),
            int(model.geom_bodyid[int(contact.geom2)]),
        }
        if body not in bodies:
            continue
        board_contact |= board in bodies
        robot_contact |= bool(bodies & robot_bodies)
    return board_contact, robot_contact


def _piece_metrics(
    env: TicTacToeEnv,
    body_name: str,
    *,
    robot_bodies: set[int],
) -> dict[str, Any]:
    body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    speed = float(np.linalg.norm(env.data.cvel[body, 3:]))
    angular_speed = float(np.linalg.norm(env.data.cvel[body, :3]))
    stable = bool(
        speed <= LINEAR_SPEED_LIMIT_M_S
        and angular_speed <= ANGULAR_SPEED_LIMIT_RAD_S
    )
    board_contact, robot_contact = _piece_contacts(
        env.model,
        env.data,
        body_name,
        robot_bodies=robot_bodies,
    )
    corners = _piece_corners_xy(env.model, env.data, body_name)
    cells = [
        cell
        for cell in range(9)
        if footprint_inside_cell(env.instance.board, corners, cell)
    ]
    return {
        "center_m": np.asarray(env.data.xpos[body], dtype=float).tolist(),
        "speed_m_s": speed,
        "angular_speed_rad_s": angular_speed,
        "stable": stable,
        "board_contact": board_contact,
        "robot_contact": robot_contact,
        "released": not robot_contact,
        "contained_cells": cells,
        "footprint_xy_m": corners.tolist(),
    }


def evaluate(env: TicTacToeEnv) -> dict[str, Any]:
    """Return physical placement and correct-move success as separate layers."""
    mujoco.mj_forward(env.model, env.data)
    robot_bodies = _robot_body_ids(env.model)
    preplaced: dict[str, dict[str, Any]] = {}
    board_preserved = True
    for piece in env.instance.placed_pieces:
        assert piece.initial_cell is not None
        metrics = _piece_metrics(env, piece.name, robot_bodies=robot_bodies)
        preserved = bool(
            metrics["stable"]
            and metrics["released"]
            and metrics["board_contact"]
            and metrics["contained_cells"] == [piece.initial_cell]
        )
        metrics["initial_cell"] = piece.initial_cell
        metrics["preserved"] = preserved
        preplaced[piece.name] = metrics
        board_preserved &= preserved

    active = _piece_metrics(
        env,
        env.instance.active_piece.name,
        robot_bodies=robot_bodies,
    )
    placed_cell = (
        active["contained_cells"][0]
        if len(active["contained_cells"]) == 1
        else None
    )
    initially_occupied = {
        index for index, side in enumerate(env.state["board"]) if side is not None
    }
    initially_empty = bool(
        placed_cell is not None and placed_cell not in initially_occupied
    )
    placement_success = bool(
        board_preserved
        and active["stable"]
        and active["released"]
        and active["board_contact"]
        and initially_empty
    )
    task_success = bool(
        placement_success and placed_cell == env.state["optimal_cell"]
    )
    if not board_preserved:
        failure_reason = "board_state_changed"
    elif active["robot_contact"]:
        failure_reason = "robot_contact"
    elif not active["stable"]:
        failure_reason = "moving"
    elif placed_cell is None:
        failure_reason = "cell_boundary_or_off_board"
    elif placed_cell in initially_occupied:
        failure_reason = "occupied_cell"
    elif not active["board_contact"]:
        failure_reason = "not_supported_by_board"
    elif placed_cell != env.state["optimal_cell"]:
        failure_reason = "wrong_empty_cell"
    else:
        failure_reason = None
    return {
        "success": task_success,
        "placement_success": placement_success,
        "task_success": task_success,
        "placed_cell": placed_cell,
        "optimal_cell": env.state["optimal_cell"],
        "initially_empty": initially_empty,
        "board_state_preserved": board_preserved,
        "failure_reason": failure_reason,
        "active_piece": active,
        "preplaced_pieces": preplaced,
    }


__all__ = [
    "ANGULAR_SPEED_LIMIT_RAD_S",
    "LINEAR_SPEED_LIMIT_M_S",
    "evaluate",
]
