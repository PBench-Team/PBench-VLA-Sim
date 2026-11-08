"""Deterministic stateful-board layouts for direct board placement."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import cos, pi, sin
from typing import Any, Literal

import numpy as np

from tasks.assets.tic_tac_toe.model import (
    BOARD_EXTENT_M,
    BOARD_FLOOR_M,
    CELL_INNER_HALF_M,
    CUBE_HALF_M,
    BoardInstance,
    PieceInstance,
)
from tasks.common.scene_base import TABLE_DEPTH_M, TABLE_WIDTH_M
from tasks.tic_tac_toe.catalog import StateSpec, load_states
from tasks.tic_tac_toe.game import CELL_NAMES
from tasks.tic_tac_toe.split import BoardPosition, board_position

ActiveZone = Literal["left", "right"]
YawMode = Literal["randomized"]

SAMPLING_MODE = "stateful_board_color_sided"
LAYOUT_VERSION = "tic_tac_toe_layout_v3_open_zone"
BOARD_CENTER_XY_BY_POSITION: dict[BoardPosition, tuple[float, float]] = {
    "left_rear": (-0.100, 0.300),
    "right_rear": (0.100, 0.300),
}
ACTIVE_YAW_RANGE_RAD = (-pi / 4.0, pi / 4.0)
MAX_ACTIVE_SAMPLING_ATTEMPTS = 128
# pbench 1-1 把活动物块放在 y=0.095、|x|=0.06 处，旧的 90 mm 近边留白与 80 mm
# 中线留白都把这些位姿排除在采样区之外，评测点因此落在训练分布以外。两个留白按
# 45° 时的最大投影半径（21.2 mm）加 10 mm 余量重新取值，使整个 yaw 区间都覆盖到
# 评测位姿；参见 tests/test_tic_tac_toe_scene.py 的覆盖断言。
TABLE_EDGE_CLEARANCE_M = 0.060
# 桌面左右两侧只保留 20 mm，把活动物块的采样区沿 x 轴扩到贴近边缘；靠近机器人的
# 近边与远边按 TABLE_EDGE_CLEARANCE_M 留 60 mm。
TABLE_SIDE_CLEARANCE_M = 0.020
ACTIVE_BOARD_GAP_M = 0.010
ACTIVE_CENTERLINE_GAP_M = 0.050
# 不在棋盘一侧的区域不受棋盘近边限制。真机 grasp 点离底座的 p95 为 25.3 cm，旧仿真只到
# 20.9 cm；物块远边放到世界 y=0.235（中心离底座约 26 cm）。
OPEN_ZONE_FAR_EDGE_Y_M = 0.235
# 颜色决定默认区域，但每个 episode 有 10% 的概率落到对侧区域，让策略不能只靠
# 物块出现在哪一半桌面来推断颜色。
CROSS_ZONE_PROBABILITY = 0.10
CELL_SUCCESS_MARGIN_M = 0.0005
PLACED_PIECE_JITTER_M = 0.010
PIECE_CENTER_Z_ON_BOARD_M = BOARD_FLOOR_M + CUBE_HALF_M
PIECE_CENTER_Z_ON_TABLE_M = CUBE_HALF_M

# Local board coordinates. +y is the far side, away from the robot.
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
    board_position: BoardPosition
    board: BoardInstance
    active_piece: PieceInstance
    placed_pieces: tuple[PieceInstance, ...]
    active_zone: ActiveZone
    yaw_mode: YawMode
    sampling_attempt: int = 0

    @property
    def active_yaw_rad(self) -> float:
        return self.active_piece.yaw_rad

    @property
    def pieces(self) -> tuple[PieceInstance, ...]:
        return (*self.placed_pieces, self.active_piece)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "layout_seed": self.layout_seed,
            "layout_version": LAYOUT_VERSION,
            "sampling_mode": SAMPLING_MODE,
            "sampling_attempt": self.sampling_attempt,
            "board_position": self.board_position,
            "active_zone": self.active_zone,
            "yaw_mode": self.yaw_mode,
            "active_yaw_rad": self.active_yaw_rad,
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


def scene_config() -> dict[str, Any]:
    """Return the complete scene contract embedded in collection manifests."""
    return {
        "layout_version": LAYOUT_VERSION,
        "sampling_mode": SAMPLING_MODE,
        "board_center_xy_m_by_position": {
            position: list(center)
            for position, center in BOARD_CENTER_XY_BY_POSITION.items()
        },
        "board_position_selection": "layout_seed_mod_3; residues_0_1_left, 2_right",
        "active_piece_count": 1,
        "placed_piece_source": "catalog_board_state",
        "placed_piece_jitter_xy_m": PLACED_PIECE_JITTER_M,
        "placed_piece_yaw": "board_yaw",
        "active_zone_by_color": {"black": "left", "white": "right"},
        "cross_zone_probability": CROSS_ZONE_PROBABILITY,
        "active_centerline_gap_m": ACTIVE_CENTERLINE_GAP_M,
        "active_yaw": {
            "distribution": "uniform",
            "range_rad": list(ACTIVE_YAW_RANGE_RAD),
            "selection": "deterministic_by_state_id_and_layout_seed",
        },
        "table_edge_clearance_m": TABLE_EDGE_CLEARANCE_M,
        "table_side_clearance_m": TABLE_SIDE_CLEARANCE_M,
        "active_board_gap_m": ACTIVE_BOARD_GAP_M,
        "open_zone_far_edge_y_m": OPEN_ZONE_FAR_EDGE_Y_M,
        "maximum_active_sampling_attempts": MAX_ACTIVE_SAMPLING_ATTEMPTS,
        "cell_success_margin_m": CELL_SUCCESS_MARGIN_M,
        "rng_contract": {
            "placed": "tic-tac-toe-v1-layout",
            "active": "tic-tac-toe-single-piece-color-sided-layout",
            "components": [
                "placed_xy",
                "active_zone",
                "active_yaw",
                "active_position",
            ],
        },
    }


def scene_config_sha256() -> str:
    payload = json.dumps(
        scene_config(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def state_by_id(state_id: str) -> StateSpec:
    try:
        return next(state for state in load_states() if state["state_id"] == state_id)
    except StopIteration as error:
        raise KeyError(state_id) from error


def _placed_layout_rng(state_id: str, layout_seed: int) -> np.random.Generator:
    """Preserve the original v1 placed-piece jitter exactly."""
    if layout_seed < 0:
        raise ValueError("layout_seed must be non-negative")
    payload = f"tic-tac-toe-v1-layout\0{state_id}\0{layout_seed}".encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return np.random.default_rng(seed)


def _active_rng(
    state_id: str,
    layout_seed: int,
    component: str,
    *,
    sampling_attempt: int = 0,
) -> np.random.Generator:
    if layout_seed < 0:
        raise ValueError("layout_seed must be non-negative")
    if sampling_attempt < 0:
        raise ValueError("sampling_attempt must be non-negative")
    payload = (
        f"tic-tac-toe-single-piece-color-sided-layout\0{state_id}\0{layout_seed}\0"
        f"{component}\0{sampling_attempt}"
    ).encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return np.random.default_rng(seed)


def active_zone(state_id: str, layout_seed: int) -> ActiveZone:
    side = state_by_id(state_id)["side_to_move"]
    home: ActiveZone = "left" if side == "black" else "right"
    crossed = float(_active_rng(state_id, layout_seed, "zone").random())
    if crossed < CROSS_ZONE_PROBABILITY:
        return "right" if home == "left" else "left"
    return home


def active_yaw(layout_seed: int, state_id: str) -> tuple[YawMode, float]:
    value = float(
        _active_rng(state_id, layout_seed, "yaw").uniform(*ACTIVE_YAW_RANGE_RAD)
    )
    return "randomized", value


def active_projection_radius_m(yaw_rad: float) -> float:
    return CUBE_HALF_M * (abs(cos(yaw_rad)) + abs(sin(yaw_rad)))


def board_corners_xy(board: BoardInstance) -> np.ndarray:
    half = BOARD_EXTENT_M / 2.0
    local = np.array(
        [[sx * half, sy * half] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)],
        dtype=float,
    )
    return board_to_world_xy(board, local)


def nominal_board(position: BoardPosition) -> BoardInstance:
    return BoardInstance(center_xy=BOARD_CENTER_XY_BY_POSITION[position])


def active_zone_bounds(
    zone: ActiveZone,
    yaw_rad: float,
    board: BoardInstance | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return center bounds after accounting for the rotated cube footprint.

    The zone on the board's side stops in front of the board's actual near edge.
    The other zone extends to ``OPEN_ZONE_FAR_EDGE_Y_M`` but keeps the gap to the
    board's lateral extent. ``board=None`` uses the named left board.
    """
    radius = active_projection_radius_m(yaw_rad)
    if board is None:
        board = nominal_board("left_rear")
    corners = board_corners_xy(board)
    board_side: ActiveZone = "left" if board.center_xy[0] < 0.0 else "right"
    outer_x = TABLE_WIDTH_M / 2.0 - TABLE_SIDE_CLEARANCE_M - radius
    near_y = TABLE_EDGE_CLEARANCE_M + radius
    centerline_x = ACTIVE_CENTERLINE_GAP_M / 2.0 + radius
    if zone not in ("left", "right"):
        raise ValueError(f"unsupported active zone {zone!r}")
    if zone == board_side:
        far_y = float(np.min(corners[:, 1])) - ACTIVE_BOARD_GAP_M - radius
        inner_x = centerline_x
    else:
        far_y = OPEN_ZONE_FAR_EDGE_Y_M - radius
        board_inner = (
            float(np.max(corners[:, 0]))
            if zone == "right"
            else -float(np.min(corners[:, 0]))
        )
        inner_x = max(centerline_x, board_inner + ACTIVE_BOARD_GAP_M + radius)
    if zone == "left":
        low = np.array([-outer_x, near_y], dtype=float)
        high = np.array([-inner_x, far_y], dtype=float)
    else:
        low = np.array([inner_x, near_y], dtype=float)
        high = np.array([outer_x, far_y], dtype=float)
    if np.any(high < low):
        raise RuntimeError(f"empty active zone {zone!r} for yaw={yaw_rad}")
    return low, high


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
    return np.array(
        [xy[0], xy[1], board.center_z_m + PIECE_CENTER_Z_ON_BOARD_M], dtype=float
    )


def cell_local_bounds(
    cell: int, *, margin_m: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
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


def piece_corners_xy(center_xy: np.ndarray, yaw_rad: float) -> np.ndarray:
    local = np.array(
        [
            [sx * CUBE_HALF_M, sy * CUBE_HALF_M]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ],
        dtype=float,
    )
    c, s = cos(yaw_rad), sin(yaw_rad)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    return local @ rotation.T + np.asarray(center_xy, dtype=float)


def instantiate_state(
    state: StateSpec | str,
    layout_seed: int,
    *,
    sampling_attempt: int = 0,
) -> TicTacToeInstance:
    if sampling_attempt < 0:
        raise ValueError("sampling_attempt must be non-negative")
    spec = state_by_id(state) if isinstance(state, str) else state
    position = board_position(layout_seed)
    # 棋盘固定在命名位置（与真机一致，不抖动）。
    board = nominal_board(position)
    placed_rng = _placed_layout_rng(spec["state_id"], layout_seed)
    placed_pieces = []
    for cell, side in enumerate(spec["board"]):
        if side is None:
            continue
        jitter = placed_rng.uniform(
            -PLACED_PIECE_JITTER_M, PLACED_PIECE_JITTER_M, size=2
        )
        center = cell_world_center(board, cell)
        center[:2] = board_to_world_xy(board, cell_local_center(cell) + jitter)
        placed_pieces.append(
            PieceInstance(
                name=f"placed_{cell}_{side}",
                side=side,
                center_m=tuple(float(value) for value in center),
                yaw_rad=board.yaw_rad,
                initial_cell=cell,
            )
        )
    zone = active_zone(spec["state_id"], layout_seed)
    yaw_mode, yaw_rad = active_yaw(layout_seed, spec["state_id"])
    low, high = active_zone_bounds(zone, yaw_rad, board)
    position_rng = _active_rng(
        spec["state_id"],
        layout_seed,
        "position",
        sampling_attempt=sampling_attempt,
    )
    active_xy = position_rng.uniform(low, high)
    active = PieceInstance(
        name="active_piece",
        side=spec["side_to_move"],
        center_m=(float(active_xy[0]), float(active_xy[1]), PIECE_CENTER_Z_ON_TABLE_M),
        yaw_rad=yaw_rad,
    )
    instance = TicTacToeInstance(
        state_id=spec["state_id"],
        layout_seed=layout_seed,
        board_position=position,
        board=board,
        active_piece=active,
        placed_pieces=tuple(placed_pieces),
        active_zone=zone,
        yaw_mode=yaw_mode,
        sampling_attempt=sampling_attempt,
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
    expected_board_position = board_position(instance.layout_seed)
    if instance.board_position != expected_board_position:
        errors.append("board position does not match the layout seed")
    expected_board = nominal_board(expected_board_position)
    if not (
        np.allclose(
            instance.board.center_xy, expected_board.center_xy, atol=1e-12, rtol=0.0
        )
        and instance.board.yaw_rad == 0.0
    ):
        errors.append("board does not match the named board position")
    expected_pieces = {
        index: side for index, side in enumerate(state["board"]) if side is not None
    }
    actual_pieces = {piece.initial_cell: piece.side for piece in instance.placed_pieces}
    if actual_pieces != expected_pieces:
        errors.append("placed pieces do not match the catalog board")
    for piece in instance.placed_pieces:
        assert piece.initial_cell is not None
        center = np.asarray(piece.center_m, dtype=float)
        local_center = world_to_board_xy(instance.board, center[:2])
        nominal = cell_local_center(piece.initial_cell)
        if np.any(np.abs(local_center - nominal) > PLACED_PIECE_JITTER_M + 1e-12):
            errors.append(f"{piece.name} exceeds the configured cell jitter")
        if piece.yaw_rad != instance.board.yaw_rad:
            errors.append(f"{piece.name} yaw does not match the board")
        corners = piece_corners_xy(center[:2], piece.yaw_rad)
        if not footprint_inside_cell(instance.board, corners, piece.initial_cell):
            errors.append(f"{piece.name} is not inside its initial cell")
    active = np.asarray(instance.active_piece.center_m, dtype=float)
    corners = piece_corners_xy(active[:2], instance.active_yaw_rad)
    side_clearances = (
        float(np.min(corners[:, 0]) + TABLE_WIDTH_M / 2.0),
        float(TABLE_WIDTH_M / 2.0 - np.max(corners[:, 0])),
    )
    depth_clearances = (
        float(np.min(corners[:, 1])),
        float(TABLE_DEPTH_M - np.max(corners[:, 1])),
    )
    if min(side_clearances) < TABLE_SIDE_CLEARANCE_M - 1e-12:
        errors.append("active piece violates the table-side clearance")
    if min(depth_clearances) < TABLE_EDGE_CLEARANCE_M - 1e-12:
        errors.append("active piece violates the table-edge clearance")
    if _footprint_gap_m(corners, board_corners_xy(instance.board)) < (
        ACTIVE_BOARD_GAP_M - 1e-12
    ):
        errors.append("active piece violates the board clearance")
    low, high = active_zone_bounds(
        instance.active_zone, instance.active_yaw_rad, instance.board
    )
    if np.any(active[:2] < low - 1e-12) or np.any(active[:2] > high + 1e-12):
        errors.append("active piece center is outside its deterministic zone")
    expected_zone = active_zone(instance.state_id, instance.layout_seed)
    if instance.active_zone != expected_zone:
        errors.append("active zone does not match the deterministic sample")
    expected_yaw_mode, expected_yaw_rad = active_yaw(
        instance.layout_seed, instance.state_id
    )
    if instance.yaw_mode != expected_yaw_mode:
        errors.append("active yaw mode does not match the deterministic sample")
    if not np.isclose(instance.active_yaw_rad, expected_yaw_rad, atol=1e-12, rtol=0.0):
        errors.append("active yaw does not match the deterministic sample")
    if instance.yaw_mode == "randomized" and not (
        ACTIVE_YAW_RANGE_RAD[0] <= instance.active_yaw_rad < ACTIVE_YAW_RANGE_RAD[1]
    ):
        errors.append("randomized active yaw is outside the configured range")
    return errors


def _footprint_gap_m(first: np.ndarray, second: np.ndarray) -> float:
    """Separating-axis gap between two convex rectangles given by 4 corners."""
    gap = -np.inf
    for corners in (first, second):
        ordered = corners[[0, 1, 3, 2]]
        for index in range(2):
            edge = ordered[index + 1] - ordered[index]
            axis = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            a, b = first @ axis, second @ axis
            gap = max(gap, float(max(b.min() - a.max(), a.min() - b.max())))
    return gap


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
    return min(
        candidates, key=lambda state: (state["occupied_count"], state["state_id"])
    )


__all__ = [
    "ACTIVE_BOARD_GAP_M",
    "ACTIVE_CENTERLINE_GAP_M",
    "ACTIVE_YAW_RANGE_RAD",
    "BOARD_CENTER_XY_BY_POSITION",
    "CELL_LOCAL_BOUNDS_M",
    "CELL_SUCCESS_MARGIN_M",
    "CROSS_ZONE_PROBABILITY",
    "LAYOUT_VERSION",
    "MAX_ACTIVE_SAMPLING_ATTEMPTS",
    "OPEN_ZONE_FAR_EDGE_Y_M",
    "PIECE_CENTER_Z_ON_BOARD_M",
    "PLACED_PIECE_JITTER_M",
    "SAMPLING_MODE",
    "TABLE_EDGE_CLEARANCE_M",
    "TABLE_SIDE_CLEARANCE_M",
    "ActiveZone",
    "TicTacToeInstance",
    "YawMode",
    "active_projection_radius_m",
    "active_yaw",
    "active_zone",
    "active_zone_bounds",
    "board_corners_xy",
    "board_to_world_xy",
    "cell_local_bounds",
    "cell_local_center",
    "cell_world_center",
    "footprint_inside_cell",
    "instantiate_state",
    "nominal_board",
    "piece_corners_xy",
    "representative_state_for_cell",
    "representative_states_by_stratum",
    "scene_config",
    "scene_config_sha256",
    "state_by_id",
    "validate_instance_geometry",
    "world_to_board_xy",
]
