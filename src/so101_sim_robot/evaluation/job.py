"""One control-pair simulation subprocess for an automatic sweep."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from so101_sim_robot.evaluation.plans import canonical_sha256, validate_episode_plan
from so101_sim_robot.evaluation.report import write_summary_markdown
from so101_sim_robot.evaluation.results import (
    build_summary,
    completed_sweep_result_is_reusable,
)
from so101_sim_robot.evaluation.storage import (
    append_jsonl,
    latest_results,
    load_json,
    write_json_atomic,
)
from so101_sim_robot.runtime.broker import InferenceBrokerClient
from so101_sim_robot.tasks.api import EpisodeRequest
from so101_sim_robot.tasks.registry import load_task

JOB_SCHEMA = "so101-sim-evaluation-job-v1"


def run_job(config_path: Path) -> None:
    config = load_json(config_path)
    if config.get("schema") != JOB_SCHEMA:
        raise ValueError(f"job config schema must be {JOB_SCHEMA}")
    source_root = Path(__file__).resolve().parents[2]
    repo_root = source_root.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    plan_path = Path(config["episode_plan"])
    plan = validate_episode_plan(load_json(plan_path))
    if canonical_sha256(plan) != config["episode_plan_sha256"]:
        raise ValueError("job episode plan hash does not match")
    run_config = load_json(Path(config["run_config"]))
    output_dir = Path(config["output_dir"])
    results_path = output_dir / "results.jsonl"
    existing = latest_results(results_path)
    metadata = config["provider_metadata"]
    video_policy = config["video_policy"]
    broker_path = Path(os.environ["SO101_SIM_BROKER_SOCKET"])
    broker_token = os.environ["SO101_SIM_BROKER_TOKEN"]
    session_id = config["control_id"]
    total = len(plan["episodes"])
    task = load_task(plan["task"])
    with InferenceBrokerClient(
        broker_path,
        broker_token,
        session_id,
        timeout=float(os.environ["SO101_SIM_BROKER_TIMEOUT"]),
    ) as worker:
        for index, spec in enumerate(plan["episodes"], start=1):
            old = existing.get(spec["episode_id"])
            if old is not None and completed_sweep_result_is_reusable(
                old,
                output_dir,
                video_policy,
            ):
                print(f"[{index}/{total}] skip {spec['episode_id']} (complete)", flush=True)
                continue
            print(f"[{index}/{total}] run {spec['episode_id']}", flush=True)
            outcome = task.run_episode(
                EpisodeRequest(
                    spec=spec,
                    worker=worker,
                    metadata=metadata,
                    output_dir=output_dir,
                    control=config["control_profile"],
                    video_prefix=Path(spec["dataset_key"]) / spec["split"],
                    video_policy=video_policy,
                )
            )
            outcome.result.update(
                {
                    "schema": "so101-sim-sweep-result-v1",
                    "control_id": config["control_id"],
                    "dataset": spec["dataset"],
                    "dataset_key": spec["dataset_key"],
                    "split": spec["split"],
                    "sampling_mode": spec["sampling_mode"],
                    "source_episode_index": spec.get("source_episode_index"),
                }
            )
            append_jsonl(results_path, outcome.result)
            existing[spec["episode_id"]] = outcome.result
            print(
                f"  success={outcome.result['success']} "
                f"termination={outcome.result['termination']} "
                f"video={outcome.result['video_path']}",
                flush=True,
            )
            if outcome.error is not None:
                raise RuntimeError(
                    f"episode {spec['episode_id']} failed: {outcome.result['error']}"
                ) from outcome.error
    summary = build_summary(
        plan,
        latest_results(results_path),
        run_config,
        config,
    )
    write_json_atomic(output_dir / "summary.json", summary)
    write_summary_markdown(output_dir / "summary.md", summary)
    print(json.dumps(summary["overall"], indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-config", type=Path, required=True)
    args = parser.parse_args()
    run_job(args.job_config)


if __name__ == "__main__":
    main()
