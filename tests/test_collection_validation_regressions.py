"""Physics regressions from the 2026-09-21 production validation failures (tic_tac_toe).

Run on the simulation server; these exercise the unchanged formal gates.
"""

import math

from tasks.tic_tac_toe.expert.planning import plan_instance
from tasks.tic_tac_toe.layout import representative_state_for_cell
from tasks.tic_tac_toe.s2 import _synthetic_instance


def test_near_base_boundary_has_a_dynamically_qualified_route():
    instance = _synthetic_instance(
        representative_state_for_cell(3),
        layout_seed=83021,
        zone="right",
        yaw_rad=-math.pi / 4,
        corner="low",
    )
    candidates, report = plan_instance(instance)
    assert candidates, report
    assert report["accepted"]
    assert report["candidate_qualification"][-1]["success"]
    assert not report["candidate_qualification"][-1]["hard_failures"]
