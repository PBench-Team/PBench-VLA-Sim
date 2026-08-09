from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np

from tasks.assets.tic_tac_toe.model import CUBE_HALF_M
from tasks.tic_tac_toe.catalog import load_states
from tasks.tic_tac_toe.environment import make_env
from tasks.tic_tac_toe.expert.probe import TicTacToePickPlaceProbe
from tasks.tic_tac_toe.layout import (
    CELL_SUCCESS_MARGIN_M,
    cell_local_center,
    cell_world_center,
    footprint_inside_cell,
    instantiate_state,
    representative_state_for_cell,
    representative_states_by_stratum,
)


def _set_piece_center(env, name: str, center: np.ndarray) -> None:
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
    qadr = env.model.jnt_qposadr[joint]
    dadr = env.model.jnt_dofadr[joint]
    env.data.qpos[qadr : qadr + 3] = center
    env.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)
    for _ in range(100):
        mujoco.mj_step(env.model, env.data)


def test_v1_layout_is_deterministic_and_keeps_every_piece_inside_its_cell() -> None:
    state = load_states()[123]
    first = instantiate_state(state, 42)
    second = instantiate_state(state, 42)
    third = instantiate_state(state, 43)
    assert first == second
    assert first != third
    assert len(first.placed_pieces) == state["occupied_count"]
    for piece in first.placed_pieces:
        assert piece.initial_cell is not None
        center = np.asarray(piece.center_m)
        corners = np.array(
            [
                center[:2] + [sx * CUBE_HALF_M, sy * CUBE_HALF_M]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
        )
        assert footprint_inside_cell(
            first.board,
            corners,
            piece.initial_cell,
            margin_m=CELL_SUCCESS_MARGIN_M,
        )


def test_cell_order_matches_far_to_near_catalog_contract() -> None:
    assert np.allclose(cell_local_center(0), [-0.0655, 0.0655])
    assert np.allclose(cell_local_center(4), [0.0, 0.0])
    assert np.allclose(cell_local_center(8), [0.0655, -0.0655])
    assert {state["optimal_cell"] for state in load_states()} == set(range(9))
    assert len(representative_states_by_stratum()) == 18


def test_success_distinguishes_wrong_empty_occupied_and_correct_cells() -> None:
    state = next(
        state
        for state in load_states()
        if state["empty_count"] >= 2 and state["occupied_count"] >= 1
    )
    instance = instantiate_state(state, 42)
    env = make_env(instance)
    try:
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        wrong = next(
            cell
            for cell, side in enumerate(state["board"])
            if side is None and cell != state["optimal_cell"]
        )
        _set_piece_center(env, "active_piece", cell_world_center(instance.board, wrong))
        evaluation = env.evaluate()
        assert evaluation["placement_success"] is True
        assert evaluation["task_success"] is False
        assert evaluation["failure_reason"] == "wrong_empty_cell"

        occupied = next(cell for cell, side in enumerate(state["board"]) if side is not None)
        _set_piece_center(
            env,
            "active_piece",
            cell_world_center(instance.board, occupied) + [0.0, 0.0, 0.030],
        )
        evaluation = env.evaluate()
        assert evaluation["placement_success"] is False
        assert evaluation["task_success"] is False
        assert evaluation["placed_cell"] == occupied
        assert evaluation["failure_reason"] == "occupied_cell"
    finally:
        env.close()

    correct_state = representative_state_for_cell(4)
    correct_instance = instantiate_state(correct_state, 7)
    env = make_env(correct_instance)
    try:
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        _set_piece_center(
            env,
            "active_piece",
            cell_world_center(correct_instance.board, correct_state["optimal_cell"]),
        )
        evaluation = env.evaluate()
        assert evaluation["placement_success"] is True
        assert evaluation["task_success"] is True
        assert evaluation["success"] is True
        assert evaluation["failure_reason"] is None
    finally:
        env.close()


def test_full_footprint_rejects_cell_boundary_even_when_center_is_inside() -> None:
    state = representative_state_for_cell(4)
    instance = instantiate_state(state, 42)
    center = cell_world_center(instance.board, 4)
    center[0] = 0.030
    corners = np.array(
        [
            center[:2] + [sx * CUBE_HALF_M, sy * CUBE_HALF_M]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ]
    )
    assert not footprint_inside_cell(instance.board, corners, 4)


def test_return_clearance_is_used_for_a_near_middle_blocker() -> None:
    probe = object.__new__(TicTacToePickPlaceProbe)
    probe.env = SimpleNamespace(
        state={
            "optimal_cell": 2,
            "board": ["black", None, None, None, None, None, None, "white", None],
        }
    )
    assert probe._requires_centered_return() is True

    probe.env.state["board"][7] = None
    assert probe._requires_centered_return() is False
