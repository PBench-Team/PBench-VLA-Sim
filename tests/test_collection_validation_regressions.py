"""Physics regressions from the 2026-09-21 production validation failures (tic_tac_toe).

Run on the simulation server; these exercise the unchanged formal gates.
"""

import math
from dataclasses import replace

from tasks.assets.tic_tac_toe.model import PieceInstance
from tasks.tic_tac_toe.expert.planning import plan_instance
from tasks.tic_tac_toe.layout import (
    PIECE_CENTER_Z_ON_TABLE_M,
    active_zone_bounds,
    instantiate_state,
    representative_state_for_cell,
)


def test_near_base_boundary_has_a_dynamically_qualified_route():
    state = representative_state_for_cell(3)
    yaw_rad = -math.pi / 4
    base = instantiate_state(state, 83021)
    low, _ = active_zone_bounds("right", yaw_rad, base.board)
    active_xy = low + 0.0005
    instance = replace(
        base,
        active_piece=PieceInstance(
            name="active_piece",
            side=state["side_to_move"],
            center_m=(
                float(active_xy[0]),
                float(active_xy[1]),
                PIECE_CENTER_Z_ON_TABLE_M,
            ),
            yaw_rad=yaw_rad,
        ),
        active_zone="right",
        yaw_mode="randomized",
        sampling_attempt=0,
    )
    candidates, report = plan_instance(instance)
    assert candidates, report
    assert report["accepted"]
    assert report["candidate_qualification"][-1]["success"]
    assert not report["candidate_qualification"][-1]["hard_failures"]
