from __future__ import annotations

from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from tasks.assets.tic_tac_toe.model import CUBE_HALF_M
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, ROBOT_JOINT_NAMES
from tasks.tic_tac_toe.catalog import load_states
from tasks.tic_tac_toe.environment import make_env
from tasks.tic_tac_toe.layout import (
    ACTIVE_BOARD_GAP_M,
    ACTIVE_YAW_RANGE_RAD,
    BOARD_CENTER_XY_M,
    CELL_SUCCESS_MARGIN_M,
    SAMPLING_MODE,
    TABLE_EDGE_CLEARANCE_M,
    board_to_world_xy,
    cell_local_bounds,
    cell_local_center,
    cell_world_center,
    footprint_inside_cell,
    instantiate_state,
    piece_corners_xy,
    representative_state_for_cell,
    representative_states_by_stratum,
    validate_instance_geometry,
)
from tasks.tic_tac_toe.split import load_split_manifest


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


def test_layout_is_deterministic_and_keeps_every_piece_inside_its_cell() -> None:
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


def test_layout_resamples_only_active_position_within_the_same_zone() -> None:
    assert BOARD_CENTER_XY_M == (0.0, 0.280)
    assert ACTIVE_BOARD_GAP_M == 0.010
    state = load_states()[123]
    first = instantiate_state(state, 42)
    repeated = instantiate_state(state, 42)
    resampled = instantiate_state(
        state,
        42,
        sampling_attempt=1,
    )
    different_seed = instantiate_state(state, 43)

    assert first == repeated
    assert first.board == resampled.board
    assert first.placed_pieces == resampled.placed_pieces
    assert first.active_zone == resampled.active_zone
    assert first.active_yaw_rad == resampled.active_yaw_rad
    assert first.active_piece != resampled.active_piece
    assert first.board == different_seed.board
    assert first.board.yaw_rad == 0.0
    assert first.to_dict()["sampling_mode"] == SAMPLING_MODE
    assert validate_instance_geometry(state, first) == []

    assert first.yaw_mode == "fixed_zero"
    assert first.active_yaw_rad == 0.0
    assert different_seed.yaw_mode == "randomized"
    assert (
        ACTIVE_YAW_RANGE_RAD[0]
        <= different_seed.active_yaw_rad
        < ACTIVE_YAW_RANGE_RAD[1]
    )


def test_production_has_exact_yaw_split_and_all_active_zones() -> None:
    split = load_split_manifest(Path("tasks/tic_tac_toe/data/v1_split_seed42.json"))
    instances = [
        instantiate_state(row["state_id"], row["layout_seed"])
        for row in split["collection"]["production_300"]
    ]
    assert Counter(instance.yaw_mode for instance in instances) == {
        "fixed_zero": 150,
        "randomized": 150,
    }
    assert {instance.active_zone for instance in instances} == {
        "front",
        "left",
        "right",
    }


def test_rotated_active_footprint_keeps_table_and_board_clearance() -> None:
    state = load_states()[123]
    for seed in range(41, 50):
        instance = instantiate_state(state, seed)
        center = np.asarray(instance.active_piece.center_m[:2])
        corners = piece_corners_xy(center, instance.active_yaw_rad)
        clearances = (
            np.min(corners[:, 0]) + 0.225,
            0.225 - np.max(corners[:, 0]),
            np.min(corners[:, 1]),
            0.450 - np.max(corners[:, 1]),
        )
        assert min(clearances) >= TABLE_EDGE_CLEARANCE_M - 1e-12
        assert validate_instance_geometry(state, instance) == []


def test_scene_uses_the_shared_task_home() -> None:
    state = load_states()[123]
    env = make_env(instantiate_state(state, 42))
    try:
        actual = []
        for name in ROBOT_JOINT_NAMES:
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            actual.append(env.data.qpos[env.model.jnt_qposadr[joint]])
        assert np.allclose(actual, ROBOT_INITIAL_QPOS_RAD)
    finally:
        env.close()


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

        occupied = next(
            cell for cell, side in enumerate(state["board"]) if side is not None
        )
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


def test_placement_success_requires_preserving_the_initial_board() -> None:
    state = representative_state_for_cell(4)
    instance = instantiate_state(state, 7)
    env = make_env(instance)
    try:
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        _set_piece_center(
            env,
            "active_piece",
            cell_world_center(instance.board, state["optimal_cell"]),
        )
        displaced = instance.placed_pieces[0]
        _set_piece_center(
            env,
            displaced.name,
            np.asarray(instance.active_piece.center_m, dtype=float),
        )
        evaluation = env.evaluate()
        assert evaluation["placed_cell"] == state["optimal_cell"]
        assert evaluation["board_state_preserved"] is False
        assert evaluation["placement_success"] is False
        assert evaluation["task_success"] is False
        assert evaluation["failure_reason"] == "board_state_changed"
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


def test_full_footprint_requires_half_millimeter_cell_margin() -> None:
    state = representative_state_for_cell(4)
    instance = instantiate_state(state, 42)
    _, high = cell_local_bounds(4)
    for clearance, expected in ((0.0006, True), (0.0004, False)):
        center_local = np.array(
            [high[0] - clearance - CUBE_HALF_M, cell_local_center(4)[1]]
        )
        corners_local = np.array(
            [
                center_local + [sx * CUBE_HALF_M, sy * CUBE_HALF_M]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
        )
        corners_world = board_to_world_xy(instance.board, corners_local)
        assert footprint_inside_cell(instance.board, corners_world, 4) is expected
    assert CELL_SUCCESS_MARGIN_M == 0.0005
