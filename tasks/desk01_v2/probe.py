"""Small deterministic diagnostics for the active DESK01 pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.expert.fallback import execute_with_grasp_fallback
from tasks.desk01_v2.expert.reporting import reliability_status, summarize_timings
from tasks.desk01_v2.pipeline import prepare_episode
from tasks.desk01_v2.planning import EpisodePlan


def run_probe(
    *,
    scene_id: str,
    task_index: int,
    seed: int,
    attempts: int,
    settle_steps: int = 250,
    sampling_mode: str = "task_layout",
    layout_id: str | None = None,
    object_order: str = "left_to_right",
    plan_only: bool = False,
    max_grasp_attempts: int = 2,
    target_success_rate: float = 0.80,
    minimum_samples: int = 20,
    output: Path | None = None,
) -> dict[str, Any]:
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    if max_grasp_attempts <= 0:
        raise ValueError("max_grasp_attempts must be positive")
    scene = get_scene(scene_id)
    if not 0 <= task_index < len(scene["tasks"]):
        raise IndexError(f"task {task_index} is outside scene {scene_id}")
    targets = scene["tasks"][task_index]["targets"]
    rows: list[dict[str, Any]] = []
    prepared_count = 0
    top1 = 0
    success_at_2 = 0
    successes = 0
    dynamic_rollouts = 0
    for offset in range(attempts):
        layout_seed = seed + offset
        prepared = prepare_episode(
            scene,
            task_index,
            layout_seed,
            settle_steps=settle_steps,
            sampling_mode=sampling_mode,
            layout_id=layout_id,
            object_order=object_order,
        )
        row = prepared.to_dict()
        row["execution"] = None
        if prepared.success:
            prepared_count += 1
            if not plan_only:
                assert isinstance(prepared.plan, EpisodePlan)
                execution = execute_with_grasp_fallback(
                    prepared.instance,
                    targets,
                    prepared.plan,
                    max_grasp_attempts=max_grasp_attempts,
                )
                row["execution"] = execution.to_dict()
                row["timings_s"].update(execution.timings_s)
                top1 += int(execution.top1_success)
                success_at_2 += int(execution.success_at(2))
                successes += int(execution.success)
                dynamic_rollouts += execution.dynamic_rollouts
        rows.append(row)

    target_met, warning = (
        (None, None)
        if plan_only
        else reliability_status(
            success_at_2,
            prepared_count,
            target=target_success_rate,
            minimum_samples=minimum_samples,
        )
    )
    summary = {
        "scene_id": scene_id,
        "task_index": task_index,
        "seed": seed,
        "attempts": attempts,
        "sampling_mode": sampling_mode,
        "layout_id": layout_id,
        "object_order": object_order,
        "transition_mode": "continuous",
        "prepared": prepared_count,
        "planning_rate": prepared_count / attempts,
        "top1": None if plan_only else top1,
        "success_at_2": None if plan_only else success_at_2,
        "successes": None if plan_only else successes,
        "success_at_2_rate": (
            None
            if plan_only
            else success_at_2 / prepared_count
            if prepared_count
            else 0.0
        ),
        "dynamic_rollouts": None if plan_only else dynamic_rollouts,
        "target_success_rate": target_success_rate,
        "minimum_samples": minimum_samples,
        "reliability_target_met": target_met,
        "reliability_warning": warning,
        "timing_summary": summarize_timings(row["timings_s"] for row in rows),
        "plan_only": plan_only,
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            + json.dumps({"summary": summary}, ensure_ascii=False)
            + "\n"
        )
    return summary


__all__ = ["run_probe"]
