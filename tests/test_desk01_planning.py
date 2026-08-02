from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("so101_nexus_core")

import tasks.desk01.expert.fallback as fallback_module
import tasks.desk01.planning.core as planning_core
from tasks.desk01.planning import EpisodePlan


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
