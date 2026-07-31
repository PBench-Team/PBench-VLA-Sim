"""Deterministic difficulty labels for accepted randomized desk01 layouts."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

from tasks.desk01.layout import SceneInstance, placement_gap_m, with_difficulty
from tasks.desk01.planning import EpisodePlan

DIFFICULTIES = ("simple", "interleaved", "crowded")
CROWDED_GAP_M = 0.022
INTERLEAVING_SCORE_MIN = 1.0 / 3.0


@dataclass(frozen=True)
class DifficultyReport:
    label: str
    minimum_asset_gap_m: float
    interleaving_score: float
    detour_waypoints: int
    order_search_required: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "minimum_asset_gap_m": self.minimum_asset_gap_m,
            "interleaving_score": self.interleaving_score,
            "detour_waypoints": self.detour_waypoints,
            "order_search_required": self.order_search_required,
        }


def _attrs_by_id(scene: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        **{item["id"]: item for item in scene["boxes"]},
        **{item["id"]: item for item in scene["blocks"]},
    }


def minimum_asset_gap_m(scene: dict[str, Any], instance: SceneInstance) -> float:
    """Return the smallest exact footprint gap in one instance."""
    attrs = _attrs_by_id(scene)
    gaps = [
        placement_gap_m(
            first,
            attrs[first.asset_id],
            second,
            attrs[second.asset_id],
        )
        for first, second in itertools.combinations(instance.placements, 2)
    ]
    return min(gaps, default=float("inf"))


def _axis_interleaving_score(instance: SceneInstance, axis: int) -> float:
    roles = [
        placement.role
        for placement in sorted(
            instance.placements,
            key=lambda placement: placement.center_m[axis],
        )
    ]
    if len(roles) <= 2 or len(set(roles)) <= 1:
        return 0.0
    transitions = sum(first != second for first, second in zip(roles, roles[1:]))
    # One transition is a clean role partition.  Additional transitions measure
    # actual spatial interleaving, normalized so perfect alternation is 1.
    return max(0.0, (transitions - 1) / (len(roles) - 2))


def interleaving_score(instance: SceneInstance) -> float:
    """Measure role alternation along the two table axes."""
    return max(
        _axis_interleaving_score(instance, 0),
        _axis_interleaving_score(instance, 1),
    )


def classify_difficulty(
    scene: dict[str, Any],
    instance: SceneInstance,
    plan: EpisodePlan,
) -> tuple[SceneInstance, DifficultyReport]:
    """Classify an accepted instance using geometry and actual planned motion."""
    gap = minimum_asset_gap_m(scene, instance)
    mixing = interleaving_score(instance)
    detours = sum(
        "_detour" in waypoint.stage
        for object_plan in plan.object_plans
        for waypoint in object_plan.waypoints
    ) + sum("_detour" in waypoint.stage for waypoint in plan.final_waypoints)
    object_count = len(plan.object_plans)
    order_search_required = plan.explored_order_states > object_count + 1
    if gap <= CROWDED_GAP_M:
        label = "crowded"
    elif mixing >= INTERLEAVING_SCORE_MIN or detours > 0 or order_search_required:
        label = "interleaved"
    else:
        label = "simple"
    return with_difficulty(instance, label), DifficultyReport(
        label=label,
        minimum_asset_gap_m=gap,
        interleaving_score=mixing,
        detour_waypoints=detours,
        order_search_required=order_search_required,
    )


__all__ = [
    "CROWDED_GAP_M",
    "DIFFICULTIES",
    "INTERLEAVING_SCORE_MIN",
    "DifficultyReport",
    "classify_difficulty",
    "interleaving_score",
    "minimum_asset_gap_m",
]
