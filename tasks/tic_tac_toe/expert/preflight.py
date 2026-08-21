"""Physics-only exhaustive expert gate before rendering production data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tasks.tic_tac_toe.environment import make_env
from tasks.tic_tac_toe.expert.config import shard_schedule
from tasks.tic_tac_toe.expert.planning import resolve_expert_plan
from tasks.tic_tac_toe.expert.probe import execute_pick_place
from tasks.tic_tac_toe.expert.quality import (
    MAXIMUM_GRIPPER_PENETRATION_M,
    is_recoverable_candidate_failure,
)
from tasks.tic_tac_toe.layout import SAMPLING_MODE, scene_config, scene_config_sha256
from tasks.tic_tac_toe.split import load_split_manifest, production_rows


def _hard_failures(result: dict[str, Any]) -> list[str]:
    diagnostics = result.get("diagnostics", {})
    failures = []
    if diagnostics.get("unexpected_contacts"):
        failures.append("unexpected_robot_contact")
    if float(diagnostics.get("maximum_penetration_m", 0.0)) > (
        MAXIMUM_GRIPPER_PENETRATION_M
    ):
        failures.append("excessive_penetration")
    if diagnostics.get("pre_release_loss"):
        failures.append("pre_release_loss")
    if "error" in result:
        failures.append("execution_exception")
    return failures


def run_production_preflight(
    output_dir: Path,
    *,
    split_manifest_path: Path,
    shard_index: int,
    num_shards: int,
    limit: int | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    split_manifest = load_split_manifest(split_manifest_path)
    full_schedule = production_rows(split_manifest)
    schedule = shard_schedule(
        full_schedule,
        shard_index=shard_index,
        num_shards=num_shards,
        limit=limit,
    )
    trial_rows = []
    passed_instances = 0
    hard_failure_rows = []
    recovered_candidate_failures = []
    stop_reason = None
    for selection_index, row in schedule:
        state_success = False
        state_hard_failures = []
        try:
            resolved = resolve_expert_plan(
                row["state_id"],
                int(row["layout_seed"]),
            )
        except Exception as error:
            stop_reason = f"expert_planning_failed:{row['state_id']}"
            hard_failure_rows.append(
                {
                    "selection_index": selection_index,
                    "state_id": row["state_id"],
                    "layout_seed": row["layout_seed"],
                    "failures": ["expert_planning"],
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            break
        for rank, candidate in enumerate(resolved.candidates, start=1):
            env = make_env(resolved.instance)
            try:
                result = execute_pick_place(env, candidate=candidate)
            finally:
                env.close()
            hard_failures = _hard_failures(result)
            state_hard_failures.extend(hard_failures)
            trial_rows.append(
                {
                    "selection_index": selection_index,
                    **row,
                    "grasp_rank": rank,
                    "grasp_axis": candidate.name,
                    "expert_candidate": candidate.to_dict(),
                    "initial_state": resolved.instance.to_dict(),
                    "planning_report": resolved.planning_report,
                    "success": bool(result.get("success")),
                    "hard_failures": hard_failures,
                    "result": result,
                }
            )
            if result.get("success"):
                state_success = True
                break
        state_failure_row = {
            "selection_index": selection_index,
            "state_id": row["state_id"],
            "layout_seed": row["layout_seed"],
            "failures": state_hard_failures,
        }
        recovered = is_recoverable_candidate_failure(
            state_hard_failures,
            state_success=state_success,
        )
        if recovered:
            recovered_candidate_failures.append(state_failure_row)
        elif state_hard_failures:
            hard_failure_rows.append(state_failure_row)
        if not state_success or (state_hard_failures and not recovered):
            stop_reason = f"preflight_failed:{row['state_id']}"
            break
        passed_instances += 1
        print(
            f"passed selection={selection_index} state={row['state_id']} "
            f"completed={passed_instances}/{len(schedule)}",
            flush=True,
        )
    with (output_dir / "trials.jsonl").open("w", encoding="utf-8") as handle:
        for trial in trial_rows:
            handle.write(json.dumps(trial, ensure_ascii=False) + "\n")
    report = {
        "gate": f"{SAMPLING_MODE}_production_expert_preflight",
        "task": "tic_tac_toe",
        "sampling_mode": SAMPLING_MODE,
        "scene_config": scene_config(),
        "scene_config_sha256": scene_config_sha256(),
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "shard_index": shard_index,
        "num_shards": num_shards,
        "limit": limit,
        "scheduled_instances": len(schedule),
        "passed_instances": passed_instances,
        "attempts": len(trial_rows),
        "hard_failures": hard_failure_rows,
        "recovered_candidate_failures": recovered_candidate_failures,
        "stop_reason": stop_reason,
        "automatic_checks_passed": bool(
            passed_instances == len(schedule) and not hard_failure_rows
        ),
        "manual_review_status": "not_required",
    }
    report["next_stage_allowed"] = report["automatic_checks_passed"]
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    if not report["automatic_checks_passed"]:
        raise RuntimeError(f"production preflight failed; evidence at {output_dir}")
    return report


__all__ = ["run_production_preflight"]
