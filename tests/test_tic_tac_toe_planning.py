from __future__ import annotations

from dataclasses import replace
from math import radians
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.assets.tic_tac_toe.model import BoardInstance
from tasks.tic_tac_toe.expert import planning
from tasks.tic_tac_toe.expert.probe import (
    CELL_TARGET_OFFSET_LOCAL_M,
    GRASP_SQUEEZE_PCT,
    NEAR_ROW_HIGH_ANGLE_ADJUSTMENT_M,
    NEAR_ROW_LOW_ANGLE_EXTRA_M,
    RELEASE_GRIPPER_PCT,
    RELEASE_OBJECT_CENTER_Z_M,
    TRANSPORT_MAXIMUM_RESIDUAL_M,
    ExpertCandidate,
    TicTacToePickPlaceProbe,
    _select_grasp_diverse_candidates,
    grasp_axis_degrees,
    grasp_face_error_deg,
    grasp_precheck_axis_degrees,
)
from tasks.tic_tac_toe.layout import instantiate_state


def test_planner_rejects_initial_robot_contact(monkeypatch) -> None:
    class FakeEnv:
        def close(self) -> None:
            pass

    class FakeProbe:
        def __init__(self, env, recorder) -> None:
            pass

        def has_initial_robot_contact(self) -> bool:
            return True

    monkeypatch.setattr(planning, "make_env", lambda instance: FakeEnv())
    monkeypatch.setattr(planning, "S2Recorder", lambda env, path: object())
    monkeypatch.setattr(planning, "TicTacToePickPlaceProbe", FakeProbe)
    instance = instantiate_state("white_n7_ebbewwbwb", 100014)

    candidates, report = planning.plan_instance(instance)

    assert candidates == ()
    assert report["reason"] == "initial_robot_contact"


def test_rejection_resamples_only_active_position(monkeypatch) -> None:
    candidate = ExpertCandidate("test", 90.0, 30.0, 0.016)

    def fake_plan(instance, *, max_candidates, **_):
        if instance.sampling_attempt < 2:
            return (), {"accepted": False, "reason": "no_feasible_expert_candidate"}
        return (candidate,), {
            "accepted": True,
            "selected_candidates": [candidate.to_dict()],
        }

    monkeypatch.setattr(planning, "plan_instance", fake_plan)
    resolved = planning.resolve_expert_plan("black_n6_wewbeebwb", 100000)
    first = planning.instantiate_state("black_n6_wewbeebwb", 100000)

    assert resolved.instance.sampling_attempt == 2
    assert resolved.instance.board == first.board
    assert resolved.instance.placed_pieces == first.placed_pieces
    assert resolved.instance.active_zone == first.active_zone
    assert resolved.instance.active_yaw_rad == first.active_yaw_rad
    assert resolved.instance.active_piece != first.active_piece
    assert len(resolved.planning_report["rejected_sampling_attempts"]) == 2


def test_rejection_reports_sampling_exhaustion(monkeypatch) -> None:
    monkeypatch.setattr(planning, "MAX_ACTIVE_SAMPLING_ATTEMPTS", 3)
    monkeypatch.setattr(
        planning,
        "plan_instance",
        lambda instance, *, max_candidates, **_: (
            (),
            {"accepted": False, "reason": "no_feasible_expert_candidate"},
        ),
    )

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        planning.resolve_expert_plan("black_n6_wewbeebwb", 100000)


def test_candidate_qualification_returns_only_the_first_physics_success(
    monkeypatch,
) -> None:
    candidates = (
        ExpertCandidate("boundary", 10.0, 20.0, 0.016),
        ExpertCandidate("safe", 30.0, 40.0, 0.018),
        ExpertCandidate("unused", 50.0, 60.0, 0.020),
    )
    closed = []

    class FakeEnv:
        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(planning, "make_env", lambda instance: FakeEnv())

    def fake_execute(env, *, candidate):
        if candidate.name == "boundary":
            return {
                "success": False,
                "diagnostics": {},
                "final_evaluation": {"failure_reason": "cell_boundary_or_off_board"},
            }
        return {
            "success": True,
            "diagnostics": {"maximum_penetration_m": 0.001},
            "final_evaluation": {"failure_reason": None},
        }

    monkeypatch.setattr(planning, "execute_pick_place", fake_execute)

    qualified, report = planning._qualify_candidates(object(), candidates)

    # Qualification tries the styled geometry first; the winner carries its level.
    assert qualified == (replace(candidates[1], geometry_level="sampled"),)
    assert [row["candidate"]["name"] for row in report] == ["boundary", "safe"]
    assert [row["success"] for row in report] == [False, True]
    assert len(closed) == 2


def test_second_candidate_prefers_a_different_grasp_branch() -> None:
    ranked = [
        ExpertCandidate("g000_p150", 0.0, 150.0, 0.016),
        ExpertCandidate("g000_p160", 0.0, 160.0, 0.016),
        ExpertCandidate("g170_p100", 170.0, 100.0, 0.018),
        ExpertCandidate("g170_p150", 170.0, 150.0, 0.018),
    ]

    selected = _select_grasp_diverse_candidates(ranked, 2)

    assert [candidate.name for candidate in selected] == [
        "g000_p150",
        "g170_p150",
    ]


def test_third_candidate_prefers_a_distant_place_branch() -> None:
    ranked = [
        ExpertCandidate("g155_p110", 155.0, 110.0, 0.016, planning_score=1.0),
        ExpertCandidate("g165_p110", 165.0, 110.0, 0.018, planning_score=2.0),
        ExpertCandidate("g155_p120", 155.0, 120.0, 0.016, planning_score=3.0),
        ExpertCandidate("g155_p020", 155.0, 20.0, 0.016, planning_score=4.0),
    ]

    selected = _select_grasp_diverse_candidates(ranked, 3)

    assert [candidate.name for candidate in selected] == [
        "g155_p020",
        "g155_p110",
        "g165_p110",
    ]


def test_single_grasp_branch_uses_low_rotation_place_alternate() -> None:
    ranked = [
        ExpertCandidate("g042_p080", 42.0, 80.0, 0.016, planning_score=1.0),
        ExpertCandidate("g042_p090", 42.0, 90.0, 0.016, planning_score=2.0),
        ExpertCandidate("g042_p050", 42.0, 50.0, 0.016, planning_score=3.0),
    ]

    selected = _select_grasp_diverse_candidates(ranked, 2)

    assert [candidate.name for candidate in selected] == [
        "g042_p080",
        "g042_p050",
    ]


def test_grasp_grid_is_anchored_to_active_yaw() -> None:
    yaw = radians(23.5)
    grid = grasp_axis_degrees(yaw)
    precheck = grasp_precheck_axis_degrees(yaw)

    assert len(grid) == 18
    assert grid[0] == pytest.approx(23.5)
    assert any(angle == pytest.approx(113.5) for angle in grid)
    assert len(precheck) == 6
    assert all(grasp_face_error_deg(angle, yaw) <= 10.0 for angle in precheck)


def test_outer_row_offsets_and_release_constants() -> None:
    assert CELL_TARGET_OFFSET_LOCAL_M == {
        0: (0.0, -0.008),
        1: (0.0, -0.008),
        2: (0.0, -0.008),
        6: (0.0, 0.005),
        7: (0.0, 0.005),
        8: (0.0, 0.005),
    }
    assert NEAR_ROW_LOW_ANGLE_EXTRA_M == 0.001
    assert NEAR_ROW_HIGH_ANGLE_ADJUSTMENT_M == -0.002
    assert RELEASE_OBJECT_CENTER_Z_M == 0.028
    assert RELEASE_GRIPPER_PCT == 28.0
    assert TRANSPORT_MAXIMUM_RESIDUAL_M == 0.013
    assert GRASP_SQUEEZE_PCT == 10.0


@pytest.mark.parametrize(
    ("place_angle_deg", "expected_local_y_m"),
    [
        (30.0, -0.0595),
        (70.0, -0.0605),
        (80.0, -0.0605),
        (110.0, -0.0625),
        (150.0, -0.0595),
    ],
)
def test_near_row_offset_uses_angle_band(
    place_angle_deg: float,
    expected_local_y_m: float,
) -> None:
    probe = object.__new__(TicTacToePickPlaceProbe)
    probe.env = SimpleNamespace(
        instance=SimpleNamespace(board=BoardInstance((0.0, 0.0))),
        state={"optimal_cell": 6},
        target_center=lambda _: np.array([0.0, 0.0, 0.02]),
    )

    target = probe._placement_target(place_angle_deg)

    assert target[1] == pytest.approx(expected_local_y_m)
