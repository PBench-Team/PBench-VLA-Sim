"""Reproducible layout validation and expert-plan preparation for desk01."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tasks.desk01.difficulty import (
    DIFFICULTIES,
    DifficultyReport,
    classify_difficulty,
)
from tasks.desk01.layout import SceneInstance, instantiate_scene
from tasks.desk01.planning import EpisodePlan, PlanningFailure, plan_episode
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
        }


def prepare_episode(
    scene: dict[str, Any],
    task_index: int,
    layout_seed: int,
    *,
    settle_steps: int = 250,
) -> PreparedEpisode:
    """Materialize exactly one seed, then run physics and planning gates."""
    instance = instantiate_scene(scene, layout_seed, task_index=task_index)
    physics = validate_instance_physics(
        instance,
        scene=scene,
        settle_steps=settle_steps,
    )
    if not physics.passed:
        return PreparedEpisode(
            scene_id=scene["scene_id"],
            task_index=task_index,
            layout_seed=layout_seed,
            instance=instance,
            physics=physics,
            plan=None,
            difficulty=None,
            reject_reason="physics_validation_failed",
        )

    env = make_env(scene, instance=instance)
    try:
        plan = plan_episode(env, scene["tasks"][task_index]["targets"])
    finally:
        env.close()
    if isinstance(plan, PlanningFailure):
        return PreparedEpisode(
            scene_id=scene["scene_id"],
            task_index=task_index,
            layout_seed=layout_seed,
            instance=instance,
            physics=physics,
            plan=plan,
            difficulty=None,
            reject_reason=plan.reason,
        )

    tagged_instance, difficulty = classify_difficulty(scene, instance, plan)
    return PreparedEpisode(
        scene_id=scene["scene_id"],
        task_index=task_index,
        layout_seed=layout_seed,
        instance=tagged_instance,
        physics=physics,
        plan=plan,
        difficulty=difficulty,
        reject_reason=None,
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
