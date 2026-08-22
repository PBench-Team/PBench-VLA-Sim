from __future__ import annotations

import pytest

pytest.importorskip("so101_nexus_core")

from tasks.toaster.expert.probe import run_task_probe


@pytest.mark.parametrize(
    ("task_id", "initial_endpoint", "final_endpoint"),
    [
        ("task2", "white", "black"),
        ("task3", "black", "white"),
        ("task4", "up", "down"),
    ],
)
def test_mechanism_experts_cross_endpoints_without_unexpected_contact(
    task_id: str,
    initial_endpoint: str,
    final_endpoint: str,
) -> None:
    result = run_task_probe(task_id, layout_id=0)

    assert result["success"] is True
    execution = result["execution"]
    assert execution["failure_reason"] is None
    assert not execution["unexpected_contacts"]
    assert execution["initialized_count"] == 1
    assert execution["home_count"] == 1
    assert execution["object_reset_count"] == 0
    assert execution["home_qpos_error_rad"] <= 0.02
    assert execution["home_ctrl_error_rad"] <= 0.02

    evaluation = execution["primitive_results"][0]["evaluation"]
    assert evaluation["initial_endpoint"] == initial_endpoint
    assert evaluation["final_endpoint"] == final_endpoint


def test_slider_up_uses_collision_free_detach_and_return_route() -> None:
    result = run_task_probe("task5", layout_id=0)

    assert result["success"] is True
    execution = result["execution"]
    assert execution["failure_reason"] is None
    assert not execution["unexpected_contacts"]
    assert execution["home_qpos_error_rad"] <= 0.02
    assert execution["home_ctrl_error_rad"] <= 0.02

    primitive = execution["primitive_results"][0]
    assert primitive["evaluation"]["initial_endpoint"] == "down"
    assert primitive["evaluation"]["final_endpoint"] == "up"
    stages = [row["stage"] for row in primitive["stage_results"]]
    assert stages[:3] == [
        "slider_up_mechanism_safe_transit",
        "slider_up_mechanism_safe_approach",
        "slider_up_mechanism_precontact",
    ]
    assert stages[-4:] == [
        "slider_up_mechanism_detach",
        "slider_up_mechanism_retreat",
        "slider_up_mechanism_safe_exit",
        "slider_up_mechanism_exit_transit",
    ]
