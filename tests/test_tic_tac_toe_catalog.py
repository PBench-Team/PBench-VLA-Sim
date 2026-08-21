from __future__ import annotations

from tasks.tic_tac_toe import catalog
from tasks.tic_tac_toe.game import (
    BLACK,
    WHITE,
    board_code,
    board_from_code,
    classify_tactic,
    is_terminal,
    optimal_moves,
    reachable_nonterminal_states,
    side_to_move,
    symmetry_orbit_code,
    transform_board,
)


def test_catalog_has_exact_unique_optimal_bucket_counts() -> None:
    assert len(reachable_nonterminal_states()) == 4520
    assert len(catalog.load_states()) == 2406
    assert catalog.validate_catalog() == []
    stats = catalog.build_stats()
    assert stats["total"] == 2406
    assert stats["symmetry_orbits"] == 328
    assert stats["by_side"][BLACK]["total"] == 1246
    assert stats["by_side"][BLACK]["symmetry_orbits"] == 174
    assert stats["by_side"][WHITE]["total"] == 1160
    assert stats["by_side"][WHITE]["symmetry_orbits"] == 154
    for bucket_id, expected in catalog.EXPECTED_BUCKET_TACTICS.items():
        bucket = stats["by_bucket"][bucket_id]
        assert bucket["by_tactic"] == expected
        assert bucket["total"] == sum(expected.values())


def test_every_catalog_state_is_legal_nonterminal_and_uniquely_optimal() -> None:
    ids = set()
    for state in catalog.load_states():
        board = tuple(state["board"])
        assert not is_terminal(board)
        assert side_to_move(board) == state["side_to_move"]
        moves, outcome = optimal_moves(board, state["side_to_move"])
        assert moves == (state["optimal_cell"],)
        assert outcome == state["minimax_outcome"]
        assert state["occupied_count"] == state["black_count"] + state["white_count"]
        assert state["empty_count"] == 9 - state["occupied_count"]
        assert state["state_id"].endswith(board_code(board))
        assert state["state_id"] not in ids
        ids.add(state["state_id"])


def test_tactic_priority_and_known_black_white_positions() -> None:
    black_win = board_from_code("bbeeeweew")
    black_block = board_from_code("bbweeewee")
    black_strategic = board_from_code("ebeeeeeew")
    white_win = board_from_code("bbebeeeww")
    white_block = board_from_code("bbeeeeeew")
    white_strategic = board_from_code("beeeeeeee")

    assert classify_tactic(black_win, BLACK) == "win_now"
    assert optimal_moves(black_win, BLACK)[0] == (2,)
    assert classify_tactic(black_block, BLACK) == "block"
    assert optimal_moves(black_block, BLACK)[0] == (4,)
    assert classify_tactic(black_strategic, BLACK) == "strategic"
    assert optimal_moves(black_strategic, BLACK)[0] == (2,)
    assert classify_tactic(white_win, WHITE) == "win_now"
    assert optimal_moves(white_win, WHITE)[0] == (6,)
    assert classify_tactic(white_block, WHITE) == "block"
    assert optimal_moves(white_block, WHITE)[0] == (2,)
    assert classify_tactic(white_strategic, WHITE) == "strategic"
    assert optimal_moves(white_strategic, WHITE)[0] == (4,)


def test_symmetry_orbit_is_metadata_without_collapsing_states() -> None:
    board = board_from_code("beeeeeeee")
    rotated = transform_board(board, 1)
    assert board != rotated
    assert symmetry_orbit_code(board) == symmetry_orbit_code(rotated)
    state_by_code = {
        tuple(state["board"]): state
        for state in catalog.load_states()
        if state["side_to_move"] == WHITE
    }
    assert state_by_code[board]["state_id"] != state_by_code[rotated]["state_id"]
    assert (
        state_by_code[board]["symmetry_orbit_id"]
        == state_by_code[rotated]["symmetry_orbit_id"]
    )


def test_prompts_name_the_cube_color_and_concrete_target_cell() -> None:
    for side in (BLACK, WHITE):
        for cell, prompt in enumerate(catalog.INSTRUCTIONS[side]):
            assert prompt == catalog.instruction_for(side, cell)
            assert prompt.startswith(f"Place the {side} cube in the ")
            assert prompt.endswith(" cell.")
            assert "best move" not in prompt
            assert "tic-tac-toe" not in prompt

    for state in catalog.load_states():
        assert state["instruction"] == catalog.instruction_for(
            state["side_to_move"], state["optimal_cell"]
        )

    assert catalog.instruction_for(BLACK, 0) == (
        "Place the black cube in the far left cell."
    )
    assert catalog.instruction_for(WHITE, 2) == (
        "Place the white cube in the far right cell."
    )
