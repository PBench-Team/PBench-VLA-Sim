"""Pure-Python rules and outcome-only minimax for 3x3 tic-tac-toe."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, TypeAlias

Side = Literal["black", "white"]
Cell: TypeAlias = Side | None
Board: TypeAlias = tuple[Cell, ...]
Outcome = Literal["win", "draw", "loss"]
Tactic = Literal["win_now", "block", "strategic"]

BLACK: Side = "black"
WHITE: Side = "white"
EMPTY_BOARD: Board = (None,) * 9

# Board order: far row -> middle row -> near row, left -> right in each row.
CELL_NAMES = (
    "far_left",
    "far_center",
    "far_right",
    "middle_left",
    "center",
    "middle_right",
    "near_left",
    "near_center",
    "near_right",
)

WIN_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)

_CELL_TO_CODE = {BLACK: "b", WHITE: "w", None: "e"}
_CODE_TO_CELL = {value: key for key, value in _CELL_TO_CODE.items()}
_OUTCOME_BY_VALUE: dict[int, Outcome] = {1: "win", 0: "draw", -1: "loss"}


def opponent(side: Side) -> Side:
    return WHITE if side == BLACK else BLACK


def board_code(board: Board) -> str:
    _validate_board_shape(board)
    return "".join(_CELL_TO_CODE[cell] for cell in board)


def board_from_code(code: str) -> Board:
    if len(code) != 9 or any(char not in _CODE_TO_CELL for char in code):
        raise ValueError("board code must contain exactly 9 b/w/e characters")
    return tuple(_CODE_TO_CELL[char] for char in code)


def _validate_board_shape(board: Board) -> None:
    if len(board) != 9 or any(cell not in (BLACK, WHITE, None) for cell in board):
        raise ValueError("board must contain exactly 9 black/white/empty cells")


def occupied_count(board: Board) -> int:
    return sum(cell is not None for cell in board)


def side_to_move(board: Board) -> Side:
    """Return the side implied by black-first alternating play."""
    _validate_board_shape(board)
    black_count = board.count(BLACK)
    white_count = board.count(WHITE)
    if black_count == white_count:
        return BLACK
    if black_count == white_count + 1:
        return WHITE
    raise ValueError("board counts are incompatible with black-first alternating play")


def has_win(board: Board, side: Side) -> bool:
    return any(all(board[index] == side for index in line) for line in WIN_LINES)


def is_terminal(board: Board) -> bool:
    return has_win(board, BLACK) or has_win(board, WHITE) or None not in board


def apply_move(board: Board, side: Side, cell: int) -> Board:
    if not 0 <= cell < len(board):
        raise IndexError(f"cell {cell} is outside the board")
    if board[cell] is not None:
        raise ValueError(f"cell {cell} is occupied")
    return (*board[:cell], side, *board[cell + 1 :])


def immediate_win_moves(board: Board, side: Side) -> tuple[int, ...]:
    return tuple(
        cell
        for cell, value in enumerate(board)
        if value is None and has_win(apply_move(board, side, cell), side)
    )


@lru_cache(maxsize=None)
def _negamax_value(board: Board, turn: Side) -> int:
    """Return win/draw/loss as 1/0/-1 for ``turn`` under perfect play."""
    if has_win(board, opponent(turn)):
        return -1
    if None not in board:
        return 0
    return max(
        -_negamax_value(apply_move(board, turn, cell), opponent(turn))
        for cell, value in enumerate(board)
        if value is None
    )


def optimal_moves(board: Board, turn: Side) -> tuple[tuple[int, ...], Outcome]:
    """Return all outcome-equivalent best moves and their result for ``turn``."""
    if is_terminal(board):
        raise ValueError("terminal boards do not have a move")
    if side_to_move(board) != turn:
        raise ValueError(f"board is not a legal {turn} turn")
    values = {
        cell: -_negamax_value(apply_move(board, turn, cell), opponent(turn))
        for cell, value in enumerate(board)
        if value is None
    }
    best = max(values.values())
    return tuple(cell for cell, value in values.items() if value == best), _OUTCOME_BY_VALUE[best]


def classify_tactic(board: Board, turn: Side) -> Tactic:
    """Classify the pre-move board, prioritizing an immediate win over a block."""
    if immediate_win_moves(board, turn):
        return "win_now"
    if immediate_win_moves(board, opponent(turn)):
        return "block"
    return "strategic"


@lru_cache(maxsize=1)
def reachable_nonterminal_states() -> tuple[tuple[Board, Side], ...]:
    """Enumerate every reachable nonterminal board and its legal side to move."""
    seen: set[tuple[Board, Side]] = set()

    def visit(board: Board, turn: Side) -> None:
        key = (board, turn)
        if key in seen or is_terminal(board):
            return
        seen.add(key)
        for cell, value in enumerate(board):
            if value is None:
                visit(apply_move(board, turn, cell), opponent(turn))

    visit(EMPTY_BOARD, BLACK)
    side_rank = {BLACK: 0, WHITE: 1}
    return tuple(
        sorted(
            seen,
            key=lambda item: (
                side_rank[item[1]],
                occupied_count(item[0]),
                board_code(item[0]),
            ),
        )
    )


def transform_board(board: Board, transform: int) -> Board:
    """Apply one of the eight D4 rotations/reflections to ``board``."""
    if not 0 <= transform < 8:
        raise ValueError("transform must be in [0, 7]")

    def transform_cell(cell: int) -> int:
        row, column = divmod(cell, 3)
        rotations = transform
        if rotations >= 4:
            column = 2 - column
            rotations -= 4
        for _ in range(rotations):
            row, column = column, 2 - row
        return row * 3 + column

    result: list[Cell] = [None] * 9
    for cell, value in enumerate(board):
        result[transform_cell(cell)] = value
    return tuple(result)


def symmetry_orbit_code(board: Board) -> str:
    return min(board_code(transform_board(board, transform)) for transform in range(8))


__all__ = [
    "BLACK",
    "CELL_NAMES",
    "EMPTY_BOARD",
    "WHITE",
    "Board",
    "Cell",
    "Outcome",
    "Side",
    "Tactic",
    "apply_move",
    "board_code",
    "board_from_code",
    "classify_tactic",
    "has_win",
    "immediate_win_moves",
    "is_terminal",
    "occupied_count",
    "opponent",
    "optimal_moves",
    "reachable_nonterminal_states",
    "side_to_move",
    "symmetry_orbit_code",
    "transform_board",
]
