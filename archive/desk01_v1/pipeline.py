"""Reproducible layout validation and expert-plan preparation for desk01."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

from tasks.desk01.difficulty import (
    DIFFICULTIES,
    DifficultyReport,
    classify_difficulty,
)
from tasks.desk01.layout import SceneInstance, instantiate_scene
from tasks.desk01.planning import (
    EpisodePlan,
    PlanningFailure,
    plan_continuous_episode,
    plan_episode,
)
from tasks.desk01.scene import make_env
from tasks.desk01.validation import LayoutPhysicsReport, validate_instance_physics


@dataclass(frozen=True)
class PreparedEpisode:
    """One seed's complete pre-execution outcome, including rejected layouts."""

    scene_id: str
    task_index: int
    layout_seed: int
    instance: SceneInstance
    physics: LayoutPhysicsReport
    plan: EpisodePlan | PlanningFailure | None
    difficulty: DifficultyReport | None
    reject_reason: str | None
    timings_s: dict[str, float]

    @property
    def success(self) -> bool:
        return self.reject_reason is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "scene_id": self.scene_id,
            "task_index": self.task_index,
            "layout_seed": self.layout_seed,
            "instance": self.instance.to_dict(),
            "physics": self.physics.to_dict(),
            "plan": None if self.plan is None else self.plan.to_dict(),
            "difficulty": (
                None if self.difficulty is None else self.difficulty.to_dict()
            ),
            "reject_reason": self.reject_reason,
            "timings_s": dict(self.timings_s),
        }


def prepare_episode(
    scene: dict[str, Any],
    task_index: int,
    layout_seed: int,
    *,
    settle_steps: int = 250,
    sampling_mode: str | None = None,
    transition_mode: str = "return_to_transit",
) -> PreparedEpisode:
    """Materialize exactly one seed, then run physics and planning gates."""
    if transition_mode not in {"return_to_transit", "continuous"}:
        raise ValueError(f"unsupported transition_mode {transition_mode!r}")
    attempt_started = perf_counter()
    sampling_started = perf_counter()
    instance = instantiate_scene(
        scene,
        layout_seed,
        task_index=task_index,
        sampling_mode=sampling_mode,
    )
    timings_s = {"layout_sampling": perf_counter() - sampling_started}
    physics_started = perf_counter()
    physics = validate_instance_physics(
        instance,
        scene=scene,
        settle_steps=settle_steps,
    )
    timings_s["physics_validation"] = perf_counter() - physics_started
    timings_s.update(physics.timings_s)
    if not physics.passed:
        timings_s["prepare_episode"] = perf_counter() - attempt_started
        return PreparedEpisode(
            scene_id=scene["scene_id"],
            task_index=task_index,
            layout_seed=layout_seed,
            instance=instance,
            physics=physics,
            plan=None,
            difficulty=None,
            reject_reason="physics_validation_failed",
            timings_s=timings_s,
        )

    planning_started = perf_counter()
    env = make_env(scene, instance=instance)
    try:
        plan = plan_episode(env, scene["tasks"][task_index]["targets"])
        reference_metrics = getattr(plan, "planning_metrics", {})
        if transition_mode == "continuous" and isinstance(plan, EpisodePlan):
            transition_started = perf_counter()
            plan = plan_continuous_episode(
                env,
                scene["tasks"][task_index]["targets"],
                plan,
            )
            timings_s["continuous_planning_total"] = (
                perf_counter() - transition_started
            )
            continuous_metrics = getattr(plan, "planning_metrics", {})
            counter_keys = (
                set(reference_metrics)
                | set(continuous_metrics)
            ) - {"timings_s"}
            combined_metrics = {
                key: int(reference_metrics.get(key, 0))
                + int(continuous_metrics.get(key, 0))
                for key in counter_keys
            }
            combined_metrics["timings_s"] = {
                **{
                    f"reference_{key}": float(value)
                    for key, value in reference_metrics.get(
                        "timings_s", {}
                    ).items()
                },
                **{
                    key: float(value)
                    for key, value in continuous_metrics.get(
                        "timings_s", {}
                    ).items()
                },
            }
            plan = replace(plan, planning_metrics=combined_metrics)
    finally:
        env.close()
    timings_s["planning_total"] = perf_counter() - planning_started
    planning_metrics = getattr(plan, "planning_metrics", {})
    timings_s.update(
        {
            key: float(value)
            for key, value in planning_metrics.get("timings_s", {}).items()
        }
    )
    if isinstance(plan, PlanningFailure):
        timings_s["prepare_episode"] = perf_counter() - attempt_started
        return PreparedEpisode(
            scene_id=scene["scene_id"],
            task_index=task_index,
            layout_seed=layout_seed,
            instance=instance,
            physics=physics,
            plan=plan,
            difficulty=None,
            reject_reason=plan.reason,
            timings_s=timings_s,
        )

    tagged_instance, difficulty = classify_difficulty(scene, instance, plan)
    timings_s["prepare_episode"] = perf_counter() - attempt_started
    return PreparedEpisode(
        scene_id=scene["scene_id"],
        task_index=task_index,
        layout_seed=layout_seed,
        instance=tagged_instance,
        physics=physics,
        plan=plan,
        difficulty=difficulty,
        reject_reason=None,
        timings_s=timings_s,
    )


def build_difficulty_quotas(episodes: int) -> dict[str, int]:
    """Split an episode count as evenly as possible over the three strata."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    base, remainder = divmod(episodes, len(DIFFICULTIES))
    return {
        label: base + int(index < remainder) for index, label in enumerate(DIFFICULTIES)
    }


__all__ = [
    "PreparedEpisode",
    "build_difficulty_quotas",
    "prepare_episode",
]
