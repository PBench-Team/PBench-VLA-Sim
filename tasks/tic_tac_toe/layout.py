"""Deterministic physical layouts for tic-tac-toe catalog states."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from tasks.assets.tic_tac_toe.model import (
    BOARD_FLOOR_M,
    CELL_INNER_HALF_M,
    CUBE_HALF_M,
    BoardInstance,
    PieceInstance,
)
from tasks.tic_tac_toe.catalog import StateSpec, load_states
from tasks.tic_tac_toe.game import CELL_NAMES

SamplingMode = Literal["v1_fixed"]

V1_BOARD_CENTER_XY_M = (0.0, 0.240)
V1_ACTIVE_CENTER_XY_M = (0.130, 0.075)
PLACED_PIECE_JITTER_M = 0.010
CELL_SUCCESS_MARGIN_M = 0.002
PIECE_CENTER_Z_ON_BOARD_M = BOARD_FLOOR_M + CUBE_HALF_M
PIECE_CENTER_Z_ON_TABLE_M = CUBE_HALF_M

# Local board coordinates.  +y is the far side, away from the robot.
CELL_AXIS_CENTERS_M = (-0.0655, 0.0, 0.0655)
CELL_LOCAL_BOUNDS_M = (
    (-0.0965, -0.0345),
    (-0.0310, 0.0310),
    (0.0345, 0.0965),
)


@dataclass(frozen=True)
class TicTacToeInstance:
    state_id: str
    layout_seed: int
    sampling_mode: SamplingMode
    board: BoardInstance
    active_piece: PieceInstance
    placed_pieces: tuple[PieceInstance, ...]

    @property
    def pieces(self) -> tuple[PieceInstance, ...]:
        return (*self.placed_pieces, self.active_piece)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "layout_seed": self.layout_seed,
            "sampling_mode": self.sampling_mode,
            "board": {
                "center_xy_m": list(self.board.center_xy),
                "yaw_rad": self.board.yaw_rad,
            },
            "active_piece": _piece_dict(self.active_piece),
            "placed_pieces": [_piece_dict(piece) for piece in self.placed_pieces],
        }


def _piece_dict(piece: PieceInstance) -> dict[str, Any]:
    return {
        "name": piece.name,
        "side": piece.side,
        "center_m": list(piece.center_m),
        "yaw_rad": piece.yaw_rad,
        "initial_cell": piece.initial_cell,
    }


def state_by_id(state_id: str) -> StateSpec:
    try:
        return next(state for state in load_states() if state["state_id"] == state_id)
    except StopIteration as error:
        raise KeyError(state_id) from error


def _layout_rng(state_id: str, layout_seed: int) -> np.random.Generator:
    if layout_seed < 0:
        raise ValueError("layout_seed must be non-negative")
    payload = f"tic-tac-toe-v1-layout\0{state_id}\0{layout_seed}".encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return np.random.default_rng(seed)


def cell_local_center(cell: int) -> np.ndarray:
    if not 0 <= cell < 9:
        raise IndexError(f"cell {cell} is outside the board")
    row, column = divmod(cell, 3)
    return np.array(
        [CELL_AXIS_CENTERS_M[column], CELL_AXIS_CENTERS_M[2 - row]],
        dtype=float,
    )


def board_to_world_xy(board: BoardInstance, local_xy: np.ndarray) -> np.ndarray:
    local = np.asarray(local_xy, dtype=float)
    c, s = np.cos(board.yaw_rad), np.sin(board.yaw_rad)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    return local @ rotation.T + np.asarray(board.center_xy, dtype=float)


def world_to_board_xy(board: BoardInstance, world_xy: np.ndarray) -> np.ndarray:
    world = np.asarray(world_xy, dtype=float)
    c, s = np.cos(board.yaw_rad), np.sin(board.yaw_rad)
    world_to_local = np.array([[c, s], [-s, c]], dtype=float)
    return (world - np.asarray(board.center_xy, dtype=float)) @ world_to_local.T


def cell_world_center(board: BoardInstance, cell: int) -> np.ndarray:
    xy = board_to_world_xy(board, cell_local_center(cell))
    return np.array([xy[0], xy[1], PIECE_CENTER_Z_ON_BOARD_M], dtype=float)


def cell_local_bounds(cell: int, *, margin_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    if margin_m < 0.0 or margin_m >= CELL_INNER_HALF_M:
        raise ValueError("cell margin is outside the usable interior")
    row, column = divmod(cell, 3)
    x_low, x_high = CELL_LOCAL_BOUNDS_M[column]
    y_low, y_high = CELL_LOCAL_BOUNDS_M[2 - row]
    low = np.array([x_low + margin_m, y_low + margin_m], dtype=float)
    high = np.array([x_high - margin_m, y_high - margin_m], dtype=float)
    return low, high


def footprint_inside_cell(
    board: BoardInstance,
    world_corners_xy: np.ndarray,
    cell: int,
    *,
    margin_m: float = CELL_SUCCESS_MARGIN_M,
) -> bool:
    local = world_to_board_xy(board, world_corners_xy)
    low, high = cell_local_bounds(cell, margin_m=margin_m)
    return bool(np.all((local >= low - 1e-12) & (local <= high + 1e-12)))


def instantiate_state(
    state: StateSpec | str,
    layout_seed: int,
    *,
    sampling_mode: SamplingMode = "v1_fixed",
) -> TicTacToeInstance:
    if sampling_mode != "v1_fixed":
        raise ValueError(f"unsupported sampling mode {sampling_mode!r}")
    spec = state_by_id(state) if isinstance(state, str) else state
    board = BoardInstance(center_xy=V1_BOARD_CENTER_XY_M)
    rng = _layout_rng(spec["state_id"], layout_seed)
    pieces = []
    for cell, side in enumerate(spec["board"]):
        if side is None:
            continue
        jitter = rng.uniform(-PLACED_PIECE_JITTER_M, PLACED_PIECE_JITTER_M, size=2)
        center = cell_world_center(board, cell)
        center[:2] += jitter
        pieces.append(
            PieceInstance(
                name=f"placed_{cell}_{side}",
                side=side,
                center_m=tuple(float(value) for value in center),
                initial_cell=cell,
            )
        )
    active = PieceInstance(
        name="active_piece",
        side=spec["side_to_move"],
        center_m=(
            V1_ACTIVE_CENTER_XY_M[0],
            V1_ACTIVE_CENTER_XY_M[1],
            PIECE_CENTER_Z_ON_TABLE_M,
        ),
    )
    instance = TicTacToeInstance(
        state_id=spec["state_id"],
        layout_seed=layout_seed,
        sampling_mode=sampling_mode,
        board=board,
        active_piece=active,
        placed_pieces=tuple(pieces),
    )
    errors = validate_instance_geometry(spec, instance)
    if errors:
        raise RuntimeError(f"invalid deterministic layout: {errors}")
    return instance


def validate_instance_geometry(
    state: StateSpec,
    instance: TicTacToeInstance,
) -> list[str]:
    errors: list[str] = []
    if instance.state_id != state["state_id"]:
        errors.append("state_id mismatch")
    expected = {index: side for index, side in enumerate(state["board"]) if side is not None}
    actual = {piece.initial_cell: piece.side for piece in instance.placed_pieces}
    if actual != expected:
        errors.append("placed pieces do not match the catalog board")
    for piece in instance.placed_pieces:
        assert piece.initial_cell is not None
        center = np.asarray(piece.center_m, dtype=float)
        local_center = world_to_board_xy(instance.board, center[:2])
        nominal = cell_local_center(piece.initial_cell)
        if np.any(np.abs(local_center - nominal) > PLACED_PIECE_JITTER_M + 1e-12):
            errors.append(f"{piece.name} exceeds the configured cell jitter")
        half = CUBE_HALF_M
        corners = np.array(
            [
                center[:2] + [sx * half, sy * half]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
        )
        if not footprint_inside_cell(
            instance.board,
            corners,
            piece.initial_cell,
            margin_m=CELL_SUCCESS_MARGIN_M,
        ):
            errors.append(f"{piece.name} is not safely inside its initial cell")
    active = np.asarray(instance.active_piece.center_m, dtype=float)
    if not (-0.225 + CUBE_HALF_M <= active[0] <= 0.225 - CUBE_HALF_M):
        errors.append("active piece exceeds table x bounds")
    if not (CUBE_HALF_M <= active[1] <= 0.450 - CUBE_HALF_M):
        errors.append("active piece exceeds table y bounds")
    board_local = world_to_board_xy(instance.board, active[:2])
    if np.all(np.abs(board_local) <= 0.100 + CUBE_HALF_M):
        errors.append("active piece overlaps the board footprint")
    return errors


def representative_states_by_stratum() -> tuple[StateSpec, ...]:
    representatives: dict[tuple[str, str], StateSpec] = {}
    for state in load_states():
        representatives.setdefault((state["bucket_id"], state["tactic"]), state)
    return tuple(representatives[key] for key in sorted(representatives))


def representative_state_for_cell(cell: int) -> StateSpec:
    s2_clearance_overrides = {
        3: "white_n3_eeeebbeew",
        7: "white_n3_ebwebeeee",
    }
    if cell in s2_clearance_overrides:
        return state_by_id(s2_clearance_overrides[cell])
    candidates = [state for state in load_states() if state["optimal_cell"] == cell]
    if not candidates:
        raise RuntimeError(f"catalog has no state targeting {CELL_NAMES[cell]}")
    return min(candidates, key=lambda state: (state["occupied_count"], state["state_id"]))


__all__ = [
    "CELL_LOCAL_BOUNDS_M",
    "CELL_SUCCESS_MARGIN_M",
    "PIECE_CENTER_Z_ON_BOARD_M",
    "PLACED_PIECE_JITTER_M",
    "TicTacToeInstance",
    "V1_ACTIVE_CENTER_XY_M",
    "V1_BOARD_CENTER_XY_M",
    "board_to_world_xy",
    "cell_local_bounds",
    "cell_local_center",
    "cell_world_center",
    "footprint_inside_cell",
    "instantiate_state",
    "representative_state_for_cell",
    "representative_states_by_stratum",
    "state_by_id",
    "validate_instance_geometry",
    "world_to_board_xy",
]
