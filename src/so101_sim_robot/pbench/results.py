"""PBench result reuse checks and score aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from so101_sim_robot.protocol.telemetry import utc_now
from so101_sim_robot.simulation.video import VIDEO_LAYOUT

from .rules import ROUNDS, TASK_IDS

# v4: runner auto-home is home_return.auto_home (open, retreat, planned transit); auto_home rows carry
# "strategy" and "phases".
RESULT_SCHEMA = "so101-pbench-result-v4"
SUMMARY_SCHEMA = "so101-pbench-summary-v1"


def reusable_result(
    result: Mapping[str, Any],
    output_dir: Path,
    trial_hash: str,
) -> bool:
    path = result.get("video_path")
    physics = result.get("physics_trace")
    if physics is not None:
        directory = physics.get("directory")
        if not isinstance(directory, str) or physics.get("incomplete_step"):
            return False
        if any(
            not (output_dir / directory / name).is_file()
            or (output_dir / directory / name).stat().st_size == 0
            for name in ("model.mjb", "trace.npz")
        ):
            return False
    return bool(
        result.get("schema") == RESULT_SCHEMA
        and result.get("status") == "completed"
        and result.get("trial_hash") == trial_hash
        and isinstance(result.get("score"), (int, float))
        and result.get("video_layout") == VIDEO_LAYOUT
        and isinstance(path, str)
        and path
        and (output_dir / path).is_file()
        and (output_dir / path).stat().st_size > 0
    )


def build_summary(
    selected: Sequence[tuple[str, int]],
    results: Mapping[str, Mapping[str, Any]],
    *,
    provider_id: str,
    checkpoint: str,
) -> dict[str, Any]:
    rows = []
    missing = []
    for task_id, round_id in selected:
        trial_id = f"{task_id}_round{round_id}"
        result = results.get(trial_id)
        if result is None or result.get("status") != "completed":
            missing.append(trial_id)
        else:
            rows.append(result)
    if missing:
        raise RuntimeError(f"PBench evaluation is incomplete: {missing}")
    score = float(sum(float(row["score"]) for row in rows))
    selected_set = set(selected)
    complete_suite = selected_set == {
        (task_id, round_id) for task_id in TASK_IDS for round_id in ROUNDS
    }
    by_task = {
        task_id: {
            "score": float(
                sum(float(row["score"]) for row in rows if row["task_id"] == task_id)
            ),
            "out_of": sum(1 for item in selected if item[0] == task_id),
        }
        for task_id in TASK_IDS
        if any(item[0] == task_id for item in selected)
    }
    by_round = {
        str(round_id): {
            "score": float(
                sum(float(row["score"]) for row in rows if row["round"] == round_id)
            ),
            "out_of": sum(1 for item in selected if item[1] == round_id),
        }
        for round_id in ROUNDS
        if any(item[1] == round_id for item in selected)
    }
    row_by_trial = {(row["task_id"], row["round"]): row for row in rows}
    return {
        "schema": SUMMARY_SCHEMA,
        "suite_id": "pbench_v1",
        "provider_id": provider_id,
        "checkpoint": checkpoint,
        "generated_at": utc_now(),
        "selected": [
            {"task_id": task_id, "round": round_id} for task_id, round_id in selected
        ],
        "selected_score": {"score": score, "out_of": len(selected)},
        "official_score": {"score": score, "out_of": 27} if complete_suite else None,
        "full_suite_completed": complete_suite,
        "by_task": by_task,
        "by_round": by_round,
        "matrix": {
            task_id: {
                str(round_id): (
                    float(row_by_trial[(task_id, round_id)]["score"])
                    if (task_id, round_id) in row_by_trial
                    else None
                )
                for round_id in ROUNDS
            }
            for task_id in TASK_IDS
        },
    }


__all__ = ["RESULT_SCHEMA", "SUMMARY_SCHEMA", "build_summary", "reusable_result"]
