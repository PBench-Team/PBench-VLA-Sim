"""Retry failed DESK01 v2 grasps from a clean copy of the same scene instance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from tasks.common.motion_style import MotionStyle
from tasks.desk01_v2.environment import make_env
from tasks.desk01_v2.expert.execution import (
    ACTION_HOLD_CONTROL_TICKS,
    ExecutionConfig,
    ExecutionResult,
    execute_episode_plan,
)
from tasks.desk01_v2.expert.models import EpisodePlan, PlanningFailure
from tasks.desk01_v2.expert.planner import replan_failed_object
from tasks.desk01_v2.layout import SceneInstance


@dataclass(frozen=True)
class GraspFallbackAttempt:
    rank: int
    plan: EpisodePlan | None
    execution: ExecutionResult | None
    planning_failure: PlanningFailure | None = None
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "plan": None if self.plan is None else self.plan.to_dict(),
            "execution": (None if self.execution is None else self.execution.to_dict()),
            "planning_failure": (
                None
                if self.planning_failure is None
                else self.planning_failure.to_dict()
            ),
            "timings_s": dict(self.timings_s),
        }


@dataclass(frozen=True)
class GraspFallbackResult:
    attempts: tuple[GraspFallbackAttempt, ...]
    records: tuple[Any, ...] = ()
    timings_s: dict[str, float] = field(default_factory=dict)

    def success_at(self, rank: int) -> bool:
        if rank <= 0:
            raise ValueError("rank must be positive")
        return any(
            attempt.rank <= rank
            and attempt.execution is not None
            and attempt.execution.success
            for attempt in self.attempts
        )

    @property
    def top1_success(self) -> bool:
        return self.success_at(1)

    @property
    def success(self) -> bool:
        return any(
            attempt.execution is not None and attempt.execution.success
            for attempt in self.attempts
        )

    @property
    def first_success_rank(self) -> int | None:
        return next(
            (
                attempt.rank
                for attempt in self.attempts
                if attempt.execution is not None and attempt.execution.success
            ),
            None,
        )

    @property
    def final_execution(self) -> ExecutionResult | None:
        for attempt in reversed(self.attempts):
            if attempt.execution is not None:
                return attempt.execution
        return None

    @property
    def dynamic_rollouts(self) -> int:
        return sum(attempt.execution is not None for attempt in self.attempts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "top1_success": self.top1_success,
            "success_at_2": self.success_at(2),
            "success_at_k": self.success,
            "first_success_rank": self.first_success_rank,
            "dynamic_rollouts": self.dynamic_rollouts,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "final_execution": (
                None if self.final_execution is None else self.final_execution.to_dict()
            ),
            "timings_s": dict(self.timings_s),
        }


def execute_with_grasp_fallback(
    instance: SceneInstance,
    targets: dict[str, str | None],
    initial_plan: EpisodePlan,
    *,
    max_grasp_attempts: int = 2,
    config: ExecutionConfig | None = None,
    recorder_factory: Callable[[Any], Any] | None = None,
    env_factory: Callable[[SceneInstance], Any] = make_env,
    action_hold_frames: int = ACTION_HOLD_CONTROL_TICKS,
    style: MotionStyle | None = None,
) -> GraspFallbackResult:
    """Retry only grasp failures, rebuilding the exact same scene each time.

    Every rollout of the episode uses the same ``style``.
    """
    if max_grasp_attempts <= 0:
        raise ValueError("max_grasp_attempts must be positive")

    attempts: list[GraspFallbackAttempt] = []
    total_started = perf_counter()
    timing_totals = {
        "dynamic_environment_build": 0.0,
        "fallback_planning": 0.0,
        "dynamic_execution": 0.0,
    }
    excluded: dict[str, set[str]] = {}
    current_plan = initial_plan
    successful_records: tuple[Any, ...] = ()

    for rank in range(1, max_grasp_attempts + 1):
        attempt_timings: dict[str, float] = {}
        environment_started = perf_counter()
        env = env_factory(instance)
        attempt_timings["dynamic_environment_build"] = (
            perf_counter() - environment_started
        )
        timing_totals["dynamic_environment_build"] += attempt_timings[
            "dynamic_environment_build"
        ]
        try:
            if rank > 1:
                fallback_started = perf_counter()
                failed_block_id = next(reversed(excluded))
                replanned = replan_failed_object(
                    env,
                    targets,
                    current_plan,
                    failed_block_id,
                    excluded_grasp_candidates=excluded[failed_block_id],
                    style=style,
                )
                attempt_timings["fallback_planning"] = perf_counter() - fallback_started
                timing_totals["fallback_planning"] += attempt_timings[
                    "fallback_planning"
                ]
                if isinstance(replanned, PlanningFailure):
                    attempts.append(
                        GraspFallbackAttempt(
                            rank=rank,
                            plan=None,
                            execution=None,
                            planning_failure=replanned,
                            timings_s=attempt_timings,
                        )
                    )
                    break
                current_plan = replanned

            recorder = None if recorder_factory is None else recorder_factory(env)
            execution_started = perf_counter()
            execution = execute_episode_plan(
                env,
                targets,
                current_plan,
                config=config,
                recorder=recorder,
                action_hold_frames=action_hold_frames,
                style=style,
            )
            attempt_timings["dynamic_execution"] = perf_counter() - execution_started
            timing_totals["dynamic_execution"] += attempt_timings["dynamic_execution"]
            attempts.append(
                GraspFallbackAttempt(
                    rank=rank,
                    plan=current_plan,
                    execution=execution,
                    timings_s=attempt_timings,
                )
            )
            if execution.success:
                if recorder is not None:
                    successful_records = tuple(recorder.records)
                break

            failed_grasp = next(
                (
                    item
                    for item in execution.object_results
                    if not item.get(
                        "action_success",
                        (item["grasp_success"] and item.get("transport_success", True)),
                    )
                ),
                None,
            )
            if failed_grasp is None:
                break
            excluded.setdefault(failed_grasp["block_id"], set()).add(
                failed_grasp["grasp_candidate"]
            )
        finally:
            env.close()

    timing_totals["grasp_fallback_total"] = perf_counter() - total_started
    return GraspFallbackResult(
        attempts=tuple(attempts),
        records=successful_records,
        timings_s=timing_totals,
    )


__all__ = [
    "GraspFallbackAttempt",
    "GraspFallbackResult",
    "execute_with_grasp_fallback",
]
