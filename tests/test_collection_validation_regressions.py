"""Physics regressions from the 2026-09-21 production validation failures.

Run on the simulation server; these exercise the unchanged formal gates.
"""

import math

import pytest

from tasks.microwave.probe import run_task_probe
from tasks.microwave.s3_v2 import build_s3_v2_cases
from tasks.tic_tac_toe.expert.planning import plan_instance
from tasks.tic_tac_toe.layout import representative_state_for_cell
from tasks.tic_tac_toe.s2 import _synthetic_instance


@pytest.mark.parametrize(
    "case_number", [29, 48, 240, 306, 322, 326, 327, 349, 428, 717, 853, 940, 1088, 1116]
)
def test_microwave_formal_validation_regression(case_number):
    configs, _ = build_s3_v2_cases()
    assert len(configs) == 1131
    config = configs[case_number - 1]
    result = run_task_probe(config.task_id, episode_config=config)
    assert result["execution_checks_passed"], {
        key: result.get(key)
        for key in ("error", "safety", "action_norms", "success")
    }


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
