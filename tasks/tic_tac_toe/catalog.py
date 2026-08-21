"""Authoritative unique-best-move catalog for the tic-tac-toe task."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import TypedDict

from tasks.tic_tac_toe.game import (
    BLACK,
    CELL_NAMES,
    WHITE,
    Board,
    Outcome,
    Side,
    Tactic,
    board_code,
    classify_tactic,
    occupied_count,
    optimal_moves,
    reachable_nonterminal_states,
    symmetry_orbit_code,
)

TASK_NAME = "tic_tac_toe"
CATALOG_SCHEMA_VERSION = 1

SIDE_ORDER: tuple[Side, ...] = (BLACK, WHITE)
TACTIC_ORDER: tuple[Tactic, ...] = ("win_now", "block", "strategic")
BUCKET_ORDER = (
    "black_n2",
    "black_n4",
    "black_n6",
    "black_n8",
    "white_n1",
    "white_n3",
    "white_n5",
    "white_n7",
)

_CELL_PROMPT_NAMES = (
    "far left",
    "far center",
    "far right",
    "middle left",
    "center",
    "middle right",
    "near left",
    "near center",
    "near right",
)

INSTRUCTIONS: dict[Side, tuple[str, ...]] = {
    side: tuple(
        f"Place the {side} cube in the {cell_name} cell."
        for cell_name in _CELL_PROMPT_NAMES
    )
    for side in SIDE_ORDER
}


def instruction_for(side: Side, cell: int) -> str:
    if not 0 <= cell < len(CELL_NAMES):
        raise IndexError(f"cell {cell} is outside the board")
    return INSTRUCTIONS[side][cell]


EXPECTED_BUCKET_TACTICS: dict[str, dict[Tactic, int]] = {
    "black_n2": {"win_now": 0, "block": 0, "strategic": 8},
    "black_n4": {"win_now": 60, "block": 172, "strategic": 68},
    "black_n6": {"win_now": 540, "block": 148, "strategic": 28},
    "black_n8": {"win_now": 142, "block": 40, "strategic": 40},
    "white_n1": {"win_now": 0, "block": 0, "strategic": 4},
    "white_n3": {"win_now": 0, "block": 80, "strategic": 36},
    "white_n5": {"win_now": 260, "block": 252, "strategic": 32},
    "white_n7": {"win_now": 328, "block": 168, "strategic": 0},
}


class StateSpec(TypedDict):
    state_id: str
    side_to_move: Side
    bucket_id: str
    occupied_count: int
    black_count: int
    white_count: int
    empty_count: int
    board: list[Side | None]
    optimal_cell: int
    optimal_cell_name: str
    minimax_outcome: Outcome
    tactic: Tactic
    symmetry_orbit_id: str
    instruction: str


class BucketStats(TypedDict):
    side_to_move: Side
    occupied_count: int
    total: int
    symmetry_orbits: int
    by_tactic: dict[Tactic, int]


class SideStats(TypedDict):
    total: int
    symmetry_orbits: int
    by_tactic: dict[Tactic, int]


def bucket_id(side: Side, count: int) -> str:
    return f"{side}_n{count}"


def state_id(board: Board, side: Side) -> str:
    count = occupied_count(board)
    return f"{bucket_id(side, count)}_{board_code(board)}"


@lru_cache(maxsize=1)
def load_states() -> tuple[StateSpec, ...]:
    states: list[StateSpec] = []
    for board, side in reachable_nonterminal_states():
        moves, outcome = optimal_moves(board, side)
        if len(moves) != 1:
            continue
        count = occupied_count(board)
        optimal_cell = moves[0]
        states.append(
            {
                "state_id": state_id(board, side),
                "side_to_move": side,
                "bucket_id": bucket_id(side, count),
                "occupied_count": count,
                "black_count": board.count(BLACK),
                "white_count": board.count(WHITE),
                "empty_count": board.count(None),
                "board": list(board),
                "optimal_cell": optimal_cell,
                "optimal_cell_name": CELL_NAMES[optimal_cell],
                "minimax_outcome": outcome,
                "tactic": classify_tactic(board, side),
                "symmetry_orbit_id": f"{side}_{symmetry_orbit_code(board)}",
                "instruction": instruction_for(side, optimal_cell),
            }
        )
    side_rank = {side: index for index, side in enumerate(SIDE_ORDER)}
    tactic_rank = {tactic: index for index, tactic in enumerate(TACTIC_ORDER)}
    states.sort(
        key=lambda state: (
            side_rank[state["side_to_move"]],
            state["occupied_count"],
            tactic_rank[state["tactic"]],
            state["state_id"],
        )
    )
    return tuple(states)


@lru_cache(maxsize=1)
def build_stats() -> dict:
    states = load_states()
    by_bucket: dict[str, BucketStats] = {}
    for bid in BUCKET_ORDER:
        side_text, count_text = bid.split("_n", 1)
        side: Side = BLACK if side_text == BLACK else WHITE
        members = [state for state in states if state["bucket_id"] == bid]
        tactics = Counter(state["tactic"] for state in members)
        by_bucket[bid] = {
            "side_to_move": side,
            "occupied_count": int(count_text),
            "total": len(members),
            "symmetry_orbits": len(
                {state["symmetry_orbit_id"] for state in members}
            ),
            "by_tactic": {
                tactic: tactics.get(tactic, 0) for tactic in TACTIC_ORDER
            },
        }

    by_side: dict[Side, SideStats] = {}
    for side in SIDE_ORDER:
        members = [state for state in states if state["side_to_move"] == side]
        tactics = Counter(state["tactic"] for state in members)
        by_side[side] = {
            "total": len(members),
            "symmetry_orbits": len(
                {state["symmetry_orbit_id"] for state in members}
            ),
            "by_tactic": {
                tactic: tactics.get(tactic, 0) for tactic in TACTIC_ORDER
            },
        }
    return {
        "total": len(states),
        "symmetry_orbits": len(
            {state["symmetry_orbit_id"] for state in states}
        ),
        "by_side": by_side,
        "by_bucket": by_bucket,
    }


def display_meta() -> dict:
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "task_name": TASK_NAME,
        "side_order": list(SIDE_ORDER),
        "bucket_order": list(BUCKET_ORDER),
        "tactic_order": list(TACTIC_ORDER),
        "cell_names": list(CELL_NAMES),
        "default_filter": {"bucket_id": "black_n4", "tactic": "win_now"},
        "labels": {
            "sides": {"black": "执黑", "white": "执白"},
            "tactics": {
                "win_now": "立即获胜",
                "block": "阻挡威胁",
                "strategic": "策略落子",
            },
        },
        "geometry_m": {
            "table": [0.45, 0.45, 0.015],
            "board": [0.2, 0.2, 0.018],
            "cube": [0.03, 0.03, 0.03],
        },
        "colors": {
            "table": "#bf5938",
            "board": "#858b93",
            "divider": "#62676f",
            "black": "#111111",
            "white": "#f5f5f0",
        },
        "instructions": INSTRUCTIONS,
    }


def catalog_payload() -> dict:
    return {"states": load_states(), "stats": build_stats(), "meta": display_meta()}


def validate_catalog() -> list[str]:
    errors: list[str] = []
    states = load_states()
    stats = build_stats()
    reachable = reachable_nonterminal_states()
    if len(reachable) != 4520:
        errors.append(f"reachable nonterminal states: {len(reachable)} != 4520")
    if len(states) != 2406:
        errors.append(f"unique-optimal states: {len(states)} != 2406")
    if len({state["state_id"] for state in states}) != len(states):
        errors.append("state_id values are not unique")
    for bid, expected in EXPECTED_BUCKET_TACTICS.items():
        actual = stats["by_bucket"][bid]["by_tactic"]
        if actual != expected:
            errors.append(f"{bid}: tactic counts {actual} != {expected}")
    expected_side = {
        BLACK: {"total": 1246, "symmetry_orbits": 174},
        WHITE: {"total": 1160, "symmetry_orbits": 154},
    }
    for side, expected in expected_side.items():
        actual = stats["by_side"][side]
        for key, value in expected.items():
            if actual[key] != value:
                errors.append(f"{side}: {key} {actual[key]} != {value}")
    return errors


__all__ = [
    "BUCKET_ORDER",
    "CATALOG_SCHEMA_VERSION",
    "EXPECTED_BUCKET_TACTICS",
    "INSTRUCTIONS",
    "SIDE_ORDER",
    "TACTIC_ORDER",
    "TASK_NAME",
    "StateSpec",
    "bucket_id",
    "build_stats",
    "catalog_payload",
    "display_meta",
    "instruction_for",
    "load_states",
    "state_id",
    "validate_catalog",
]
