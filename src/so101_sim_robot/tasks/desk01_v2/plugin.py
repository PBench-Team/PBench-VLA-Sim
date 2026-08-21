"""DESK01 v2 task-plugin assembly and task-specific validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from so101_sim_robot.simulation.control import (
    INITIAL_SETTLE_PHYSICS_STEPS,
    PHYSICS_STEPS_PER_ACTION,
)
from so101_sim_robot.tasks.api import (
    EpisodeOutcome,
    EpisodeRequest,
    PlanDraft,
    PlanRequest,
    TaskDescriptor,
)
from so101_sim_robot.tasks.metrics import aggregate_metric
from so101_sim_robot.tasks.plan_support import file_sha256

from .episode import run_episode
from .plan import build_plan

CONTROL_DEFAULTS = {
    "execute_horizon": 8,
    "action_ema_alpha": 1.0,
    "max_policy_steps": 1000,
    "final_settle_steps": 100,
    "inference_seed": 42,
}
SAMPLING_MODES = {"task_layout", "task_layout_restricted"}


class Desk01V2Plugin:
    descriptor = TaskDescriptor(
        id="desk01_v2",
        label="DESK01 v2",
        control_defaults=CONTROL_DEFAULTS,
        control_semantics={
            "initial_settle_physics_steps": INITIAL_SETTLE_PHYSICS_STEPS,
            "physics_steps_per_action": PHYSICS_STEPS_PER_ACTION,
        },
    )

    def build_plan(self, request: PlanRequest) -> PlanDraft:
        return build_plan(
            request,
            control_defaults=dict(self.descriptor.control_defaults),
        )

    def compile_benchmark(
        self,
        suite: dict[str, Any],
        *,
        source_path: Path,
    ) -> PlanDraft:
        if suite.get("sampling_mode") != "per_episode":
            raise ValueError("DESK01 v2 benchmark sampling_mode must be per_episode")
        from tasks.desk01_v2.catalog import SCENES_PATH, get_scene
        from tasks.desk01_v2.layouts import task_layout_ids

        episodes = []
        seen_layouts: set[tuple[str, int, str]] = set()
        for raw in suite["episodes"]:
            expected = {
                "episode_id",
                "scene_id",
                "task_index",
                "layout_seed",
                "sampling_mode",
                "layout_id",
            }
            if not isinstance(raw, dict) or set(raw) != expected:
                raise ValueError(f"invalid DESK01 benchmark episode: {raw!r}")
            scene_id = raw["scene_id"]
            task_index = raw["task_index"]
            layout_seed = raw["layout_seed"]
            sampling_mode = raw["sampling_mode"]
            layout_id = raw["layout_id"]
            try:
                scene = get_scene(scene_id)
            except KeyError as error:
                raise ValueError(f"invalid scene_id: {scene_id}") from error
            if not isinstance(task_index, int) or task_index < 0:
                raise ValueError(f"invalid task_index: {task_index}")
            if task_index >= len(scene["tasks"]):
                raise ValueError(f"invalid task_index: {task_index}")
            if not isinstance(layout_seed, int) or layout_seed < 0:
                raise ValueError(f"invalid layout_seed: {layout_seed}")
            if sampling_mode not in SAMPLING_MODES:
                raise ValueError(f"invalid sampling_mode: {sampling_mode}")
            if layout_id not in task_layout_ids(scene, task_index):
                raise ValueError(f"invalid layout_id: {layout_id}")
            layout = (scene_id, layout_seed, layout_id)
            if layout in seen_layouts:
                raise ValueError(f"duplicate benchmark layout: {layout}")
            seen_layouts.add(layout)
            episodes.append(dict(raw))
        return PlanDraft(
            mode="benchmark",
            task=self.descriptor.id,
            source={
                "kind": "benchmark_suite",
                "id": suite["suite_id"],
                "sha256": file_sha256(source_path),
            },
            selection={
                "strategy": "fixed_suite_v1",
                "parameters": {
                    **suite["generation"],
                    "scene_catalog_sha256": file_sha256(SCENES_PATH),
                },
            },
            datasets=[],
            control_defaults=dict(suite["control_profile"]),
            episodes=episodes,
        )

    def validate_control(self, control: dict[str, Any]) -> None:
        for name in ("execute_horizon", "max_policy_steps", "final_settle_steps"):
            if int(control[name]) <= 0:
                raise ValueError(f"{name} must be positive")
        alpha = float(control["action_ema_alpha"])
        if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("action_ema_alpha must be finite and in (0, 1]")
        if int(control["inference_seed"]) < 0:
            raise ValueError("inference_seed must be non-negative")

    def run_episode(self, request: EpisodeRequest) -> EpisodeOutcome:
        return run_episode(request)

    def build_metrics(self, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        scene_ids = sorted({str(row["scene_id"]) for row in rows})
        return {
            "by_scene": {
                scene_id: aggregate_metric(
                    [row for row in rows if row["scene_id"] == scene_id]
                )
                for scene_id in scene_ids
            }
        }


PLUGIN = Desk01V2Plugin()

__all__ = ["CONTROL_DEFAULTS", "PLUGIN", "Desk01V2Plugin"]
