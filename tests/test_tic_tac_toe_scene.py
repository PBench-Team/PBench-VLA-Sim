from __future__ import annotations

import json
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
    ACTIVE_CENTERLINE_GAP_M,
    ACTIVE_YAW_RANGE_RAD,
    BOARD_CENTER_XY_BY_POSITION,
    CELL_SUCCESS_MARGIN_M,
    CROSS_ZONE_PROBABILITY,
    PLACED_PIECE_JITTER_M,
    SAMPLING_MODE,
    TABLE_EDGE_CLEARANCE_M,
    TABLE_SIDE_CLEARANCE_M,
    active_zone,
    active_zone_bounds,
    board_corners_xy,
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
    world_to_board_xy,
)
from tasks.tic_tac_toe.split import load_split_manifest, production_rows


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


def test_layout_is_deterministic_and_restores_the_catalog_board() -> None:
    state = load_states()[123]
    first = instantiate_state(state, 42)
    second = instantiate_state(state, 42)
    third = instantiate_state(state, 43)
    assert first == second
    assert first != third
    expected = {
        index: side for index, side in enumerate(state["board"]) if side is not None
    }
    assert {piece.initial_cell: piece.side for piece in first.placed_pieces} == expected
    assert len(first.pieces) == state["occupied_count"] + 1
    assert first.pieces == (*first.placed_pieces, first.active_piece)
    assert all(piece.yaw_rad == first.board.yaw_rad for piece in first.placed_pieces)
    assert first.active_piece.side == state["side_to_move"]


def test_layout_resamples_only_active_position_within_the_same_zone() -> None:
    assert BOARD_CENTER_XY_BY_POSITION == {
        "left_rear": (-0.100, 0.300),
        "right_rear": (0.100, 0.300),
    }
    assert ACTIVE_BOARD_GAP_M == 0.010
    assert ACTIVE_CENTERLINE_GAP_M == 0.050
    assert TABLE_EDGE_CLEARANCE_M == 0.060
    assert TABLE_SIDE_CLEARANCE_M == 0.020
    assert CROSS_ZONE_PROBABILITY == 0.10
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
    assert first.board.center_xy == BOARD_CENTER_XY_BY_POSITION[first.board_position]
    assert first.board.yaw_rad == 0.0
    assert first.to_dict()["sampling_mode"] == SAMPLING_MODE
    assert validate_instance_geometry(state, first) == []

    assert first.yaw_mode == "randomized"
    assert ACTIVE_YAW_RANGE_RAD[0] <= first.active_yaw_rad < ACTIVE_YAW_RANGE_RAD[1]
    assert different_seed.yaw_mode == "randomized"
    assert (
        ACTIVE_YAW_RANGE_RAD[0]
        <= different_seed.active_yaw_rad
        < ACTIVE_YAW_RANGE_RAD[1]
    )


def test_production_has_exact_board_position_quota_and_all_target_cells() -> None:
    split = load_split_manifest(Path("tasks/tic_tac_toe/data/v1_split_seed42.json"))
    rows = production_rows(split)
    instances = [instantiate_state(row["state_id"], row["layout_seed"]) for row in rows]
    load_states_by_id = {state["state_id"]: state for state in load_states()}
    assert Counter(instance.yaw_mode for instance in instances) == {
        "randomized": 150,
    }
    assert Counter(instance.board_position for instance in instances) == {
        "left_rear": 100,
        "right_rear": 50,
    }
    assert Counter(instance.active_zone for instance in instances) == {
        "left": 71,
        "right": 79,
    }
    assert {row["optimal_cell"] for row in rows} == set(range(9))
    assert all(
        len(instance.pieces) == row["occupied_count"] + 1
        for row, instance in zip(rows, instances, strict=True)
    )
    # The board stays at its named real-robot position.
    for instance in instances:
        assert (
            instance.board.center_xy
            == BOARD_CENTER_XY_BY_POSITION[instance.board_position]
        )
        assert instance.board.yaw_rad == 0.0
    crossed = [
        instance
        for row, instance in zip(rows, instances, strict=True)
        if instance.active_zone
        != ("left" if row["side_to_move"] == "black" else "right")
    ]
    # 150 次 Bernoulli(CROSS_ZONE_PROBABILITY) 抽样在冻结计划上的结果。
    assert len(crossed) == 11
    for row, instance in zip(rows, instances, strict=True):
        active = np.asarray(instance.active_piece.center_m)
        assert instance.active_zone == active_zone(row["state_id"], row["layout_seed"])
        assert active[0] < 0.0 if instance.active_zone == "left" else active[0] > 0.0
        corners = piece_corners_xy(active[:2], instance.active_yaw_rad)
        board = board_corners_xy(instance.board)
        if instance.active_zone == instance.board_position.split("_")[0]:
            # Same side as the board: stay in front of its lowest corner.
            board_near_y = np.min(board[:, 1])
            assert np.max(corners[:, 1]) <= board_near_y - ACTIVE_BOARD_GAP_M + 1e-12
        else:
            # Open side: may reach past the board's near edge, but never laterally
            # into the board's footprint.
            inner = np.max(board[:, 0]) if active[0] > 0.0 else -np.min(board[:, 0])
            assert np.min(np.abs(corners[:, 0])) >= inner + ACTIVE_BOARD_GAP_M - 1e-12
        assert (
            validate_instance_geometry(load_states_by_id[row["state_id"]], instance)
            == []
        )
    open_side = [
        instance.active_piece.center_m[1]
        for instance in instances
        if instance.active_zone != instance.board_position.split("_")[0]
    ]
    # Open-side pieces now reach past the old 0.17 m limit in front of the board.
    assert max(open_side) > 0.19


def test_rotated_active_footprint_keeps_table_and_board_clearance() -> None:
    state = load_states()[123]
    for seed in range(41, 50):
        instance = instantiate_state(state, seed)
        center = np.asarray(instance.active_piece.center_m[:2])
        corners = piece_corners_xy(center, instance.active_yaw_rad)
        side_clearances = (
            np.min(corners[:, 0]) + 0.225,
            0.225 - np.max(corners[:, 0]),
        )
        depth_clearances = (
            np.min(corners[:, 1]),
            0.450 - np.max(corners[:, 1]),
        )
        assert min(side_clearances) >= TABLE_SIDE_CLEARANCE_M - 1e-12
        assert min(depth_clearances) >= TABLE_EDGE_CLEARANCE_M - 1e-12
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


def test_preplaced_board_state_is_preserved_after_settle() -> None:
    state = representative_state_for_cell(4)
    instance = instantiate_state(state, 7)
    env = make_env(instance)
    try:
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        evaluation = env.evaluate()
        assert len(instance.placed_pieces) == state["occupied_count"]
        assert set(evaluation["preplaced_pieces"]) == {
            piece.name for piece in instance.placed_pieces
        }
        assert all(
            metrics["preserved"] for metrics in evaluation["preplaced_pieces"].values()
        )
        assert evaluation["board_state_preserved"] is True
    finally:
        env.close()


def test_preplaced_pieces_preserve_the_v1_center_jitter() -> None:
    state = next(state for state in load_states() if state["occupied_count"] == 8)
    normalized_coordinates = []
    for seed in range(200):
        instance = instantiate_state(state, seed)
        for piece in instance.placed_pieces:
            assert piece.initial_cell is not None
            center_local = world_to_board_xy(
                instance.board,
                np.asarray(piece.center_m[:2]),
            )
            offset = center_local - cell_local_center(piece.initial_cell)
            assert np.all(np.abs(offset) <= PLACED_PIECE_JITTER_M)
            normalized_coordinates.extend(
                (offset + PLACED_PIECE_JITTER_M) / (2.0 * PLACED_PIECE_JITTER_M)
            )

    samples = np.asarray(normalized_coordinates)
    assert np.min(samples) < 0.01
    assert np.max(samples) > 0.99
    assert PLACED_PIECE_JITTER_M == 0.010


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


def test_active_sampling_zone_covers_every_pbench_1_1_piece_pose() -> None:
    """The collection zone must contain the poses 1-1 actually evaluates.

    pbench places the active cube at y=0.095 and |x|=0.06, both of which the
    original near-edge and centerline clearances excluded, so the benchmark asked
    for generalisation to positions no episode ever sampled.
    """
    layouts = json.loads(
        Path("configs/so101-sim-robot/pbench_layouts.template.json").read_text()
    )
    poses = [
        np.asarray(piece["pose"]["position_m"][:2], dtype=float)
        for layout in layouts["trials"]["1-1"].values()
        for piece in layout["pieces"]
        if piece["initial_cell"] is None
    ]
    assert len(poses) == 3
    margin_m = 0.010
    for pose in poses:
        zone = "left" if pose[0] < 0.0 else "right"
        # Every yaw the collection samples, not just the upright benchmark pose.
        for yaw in np.linspace(*ACTIVE_YAW_RANGE_RAD, 9):
            low, high = active_zone_bounds(zone, float(yaw))
            assert np.all(pose >= low + margin_m), (pose, yaw, low)
            assert np.all(pose <= high - margin_m), (pose, yaw, high)
