"""Tic-Tac-Toe stable placement termination state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TERMINAL_FAILURES = {
    "wrong_empty_cell",
    "occupied_cell",
    "cell_boundary_or_off_board",
    "not_supported_by_board",
    "board_state_changed",
}
TERMINAL_STABLE_FRAMES = 3


def placement_signature(
    evaluation: dict[str, Any],
    ever_active_board_contact: bool,
) -> tuple[str, int | None, bool, bool, bool] | None:
    active = evaluation.get("active_piece") or {}
    if not (
        ever_active_board_contact
        and active.get("released") is True
        and active.get("stable") is True
    ):
        return None
    if evaluation.get("task_success") is True:
        outcome = "success"
    else:
        reason = evaluation.get("failure_reason")
        if reason not in TERMINAL_FAILURES:
            return None
        outcome = str(reason)
    return (
        outcome,
        evaluation.get("placed_cell"),
        bool(evaluation.get("placement_success")),
        bool(evaluation.get("task_success")),
        bool(evaluation.get("board_state_preserved")),
    )


@dataclass
class StablePlacementTracker:
    candidate: tuple[str, int | None, bool, bool, bool] | None = None
    frames: int = 0

    def update(
        self,
        evaluation: dict[str, Any],
        *,
        ever_active_board_contact: bool,
    ) -> str | None:
        current = placement_signature(evaluation, ever_active_board_contact)
        if current == self.candidate:
            self.frames = self.frames + 1 if current else 0
        else:
            self.candidate = current
            self.frames = 1 if current else 0
        if current is not None and self.frames >= TERMINAL_STABLE_FRAMES:
            return current[0]
        return None


__all__ = ["TERMINAL_STABLE_FRAMES", "StablePlacementTracker", "placement_signature"]
