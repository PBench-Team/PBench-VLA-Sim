"""Reproducible layout validation and expert-plan preparation for DESK01 v2."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from tasks.desk01_v2.layout import SceneInstance, instantiate_scene
from tasks.desk01_v2.planning import (
    EpisodePlan,
    PlanningFailure,
    plan_episode,
)
from tasks.desk01_v2.environment import make_env
from tasks.desk01_v2.validation import LayoutPhysicsReport, validate_instance_physics


@dataclass(frozen=True)
class PreparedEpisode:
    """One seed's complete pre-execution outcome, including rejected layouts."""

    scene_id: str
    task_index: int
    layout_seed: int
    instance: SceneInstance
    physics: LayoutPhysicsReport
    plan: EpisodePlan | PlanningFailure | None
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
            "reject_reason": self.reject_reason,
            "timings_s": dict(self.timings_s),
        }


def resolve_object_order(
    instance: SceneInstance,
    targets: dict[str, str | None],
    object_order: str,
) -> tuple[str, ...]:
    """Resolve the deterministic left-to-right order for targeted blocks."""
    if object_order == "left_to_right":
        return tuple(
            sorted(
                (block_id for block_id, box_id in targets.items() if box_id),
                key=lambda block_id: (
                    instance.placement(block_id).center_m[0],
                    block_id,
                ),
            )
        )
    raise ValueError(f"unsupported object order {object_order!r}")


def prepare_episode(
    scene: dict[str, Any],
    task_index: int,
    layout_seed: int,
    *,
    settle_steps: int = 250,
    sampling_mode: str = "task_layout",
    layout_id: str | None = None,
    object_order: str = "left_to_right",
) -> PreparedEpisode:
    """Materialize exactly one seed, then run physics and planning gates."""
    attempt_started = perf_counter()
    sampling_started = perf_counter()
    instance = instantiate_scene(
        scene,
        layout_seed,
        task_index=task_index,
        sampling_mode=sampling_mode,
        layout_id=layout_id,
    )
    timings_s = {"layout_sampling": perf_counter() - sampling_started}
    target_boxes = scene["tasks"][task_index]["targets"]
    required_object_order = resolve_object_order(
        instance,
        target_boxes,
        object_order,
    )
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
            reject_reason="physics_validation_failed",
            timings_s=timings_s,
        )

    planning_started = perf_counter()
    env = make_env(scene, instance=instance)
    try:
        plan = plan_episode(
            env,
            target_boxes,
            required_object_order=required_object_order,
        )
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
            reject_reason=plan.reason,
            timings_s=timings_s,
        )

    timings_s["prepare_episode"] = perf_counter() - attempt_started
    return PreparedEpisode(
        scene_id=scene["scene_id"],
        task_index=task_index,
        layout_seed=layout_seed,
        instance=instance,
        physics=physics,
        plan=plan,
        reject_reason=None,
        timings_s=timings_s,
    )


__all__ = [
    "PreparedEpisode",
    "prepare_episode",
    "resolve_object_order",
]
