"""One PBench trial subprocess using the shared inference broker."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from so101_sim_robot.evaluation.storage import load_json, write_json_atomic
from so101_sim_robot.runtime.broker import InferenceBrokerClient

from .runner import run_trial

JOB_SCHEMA = "so101-pbench-trial-job-v1"


def run_job(config_path: Path) -> None:
    config = load_json(config_path)
    if config.get("schema") != JOB_SCHEMA:
        raise ValueError(f"job config schema must be {JOB_SCHEMA}")
    trial_id = str(config["trial_id"])
    broker_path = Path(os.environ["SO101_SIM_BROKER_SOCKET"])
    broker_token = os.environ["SO101_SIM_BROKER_TOKEN"]
    with InferenceBrokerClient(
        broker_path,
        broker_token,
        trial_id,
        timeout=float(os.environ["SO101_SIM_BROKER_TIMEOUT"]),
    ) as worker:
        result, error = run_trial(
            task_id=str(config["task_id"]),
            round_id=int(config["round"]),
            rule=config["rule"],
            layout=config["layout"],
            trial_hash=str(config["trial_hash"]),
            worker=worker,
            metadata=config["provider_metadata"],
            output_dir=Path(config["output_dir"]),
            control=config["control"],
        )
    write_json_atomic(Path(config["result_path"]), result)
    if error is not None:
        raise RuntimeError(
            f"PBench trial {trial_id} infrastructure error: {result['error']}"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-config", type=Path, required=True)
    args = parser.parse_args()
    run_job(args.job_config)


if __name__ == "__main__":
    main()


__all__ = ["JOB_SCHEMA", "run_job"]
