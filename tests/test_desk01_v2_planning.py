from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

import tasks.desk01_v2.expert.fallback as fallback_module
import tasks.desk01_v2.planning.core as planning_core
from tasks.desk01_v2.planning import EpisodePlan


def test_return_home_closes_at_retreat_before_moving_home(monkeypatch) -> None:
    checker = object()
    arm = object()
    start_q = np.array([0.3, -0.4, 0.5, 0.6, 0.7, 0.689407])
    home_q = planning_core.ROBOT_INITIAL_QPOS_RAD.copy()
    retreat_closed_q = start_q.copy()
    retreat_closed_q[5] = home_q[5]
    calls = []

    def route_between(received_checker, start, goal, **kwargs):
        calls.append(("close", start.copy(), goal.copy(), kwargs))
        return (start.copy(), goal.copy())

    def route_with_safe_nodes(
        received_checker,
        received_arm,
        start,
        goal,
        **kwargs,
    ):
        calls.append(("home", start.copy(), goal.copy(), kwargs))
        return (start.copy(), goal.copy())

    monkeypatch.setattr(planning_core, "_route_between", route_between)
    monkeypatch.setattr(
        planning_core,
        "_route_with_safe_nodes",
        route_with_safe_nodes,
    )

    waypoints = planning_core._plan_return_home(checker, arm, start_q)

    assert waypoints is not None
    assert [waypoint.stage for waypoint in waypoints] == [
        "post_release_close",
        "post_release_close",
        "return_home",
    ]
    assert calls[0][0] == "close"
    assert np.allclose(calls[0][1], start_q)
    assert np.allclose(calls[0][2], retreat_closed_q)
    assert calls[1][0] == "home"
    assert np.allclose(calls[1][1], retreat_closed_q)
    assert np.allclose(calls[1][2], home_q)
    assert calls[1][3]["grip_pct"] == pytest.approx(0.0)


def test_fallback_rebuilds_the_same_instance_and_replans_failed_block(
    monkeypatch,
) -> None:
    instance = object()
    first_plan = object()
    second_plan = object()
    environments = []

    class FakeEnv:
        closed = False

        def close(self) -> None:
            self.closed = True

    def make_env(received):
        assert received is instance
        env = FakeEnv()
        environments.append(env)
        return env

    def replan(env, targets, plan, block_id, *, excluded_grasp_candidates):
        assert env is environments[1]
        assert plan is first_plan
        assert block_id == "block"
        assert excluded_grasp_candidates == {"candidate_1"}
        return second_plan

    executions = iter(
        (
            SimpleNamespace(
                success=False,
                reject_reason="lost_during_transport",
                object_results=(
                    {
                        "block_id": "block",
                        "grasp_candidate": "candidate_1",
                        "grasp_success": True,
                        "transport_success": False,
                    },
                ),
            ),
            SimpleNamespace(success=True, reject_reason=None, object_results=()),
        )
    )
    monkeypatch.setattr(fallback_module, "replan_failed_object", replan)
    monkeypatch.setattr(
        fallback_module,
        "execute_episode_plan",
        lambda *args, **kwargs: next(executions),
    )
    result = fallback_module.execute_with_grasp_fallback(
        instance,
        {"block": "box"},
        first_plan,
        max_grasp_attempts=2,
        env_factory=make_env,
    )
    assert result.success_at(2) and not result.top1_success
    assert result.first_success_rank == 2
    assert len(environments) == 2
    assert all(env.closed for env in environments)


def test_replan_failed_object_delegates_to_continuous_suffix(monkeypatch) -> None:
    plans = tuple(
        SimpleNamespace(block_id=block_id)
        for block_id in ("first", "failed", "downstream")
    )
    plan = EpisodePlan(
        object_plans=plans,
        placement_targets={},
        total_joint_path_length=10.0,
        explored_order_states=4,
    )
    expected = EpisodePlan(
        object_plans=plans,
        placement_targets={},
        total_joint_path_length=9.0,
        explored_order_states=4,
    )
    captured = {}

    def replan(
        env,
        targets,
        reference,
        *,
        excluded_grasp_candidates,
        start_index,
        planning_stats,
    ):
        captured.update(
            reference=reference,
            excluded=excluded_grasp_candidates,
            start_index=start_index,
        )
        return expected

    monkeypatch.setattr(planning_core, "_replan_continuous_suffix", replan)
    result = planning_core.replan_failed_object(
        object(),
        {"first": "box", "failed": "box", "downstream": "box"},
        plan,
        "failed",
        excluded_grasp_candidates={"candidate_1"},
    )
    assert isinstance(result, EpisodePlan)
    assert result.planning_metrics["fallback_replans"] == 1
    assert captured == {
        "reference": plan,
        "excluded": {"failed": {"candidate_1"}},
        "start_index": 1,
    }
