"""Fixed benchmark evaluation orchestration."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from so101_sim_robot.evaluation.control import (
    CONTROL_SEMANTICS,
    build_control_profile,
    control_id,
)
from so101_sim_robot.evaluation.plans import (
    canonical_sha256,
    manifest_hashes,
    validate_episode_plan,
)
from so101_sim_robot.evaluation.report import write_summary_markdown
from so101_sim_robot.evaluation.results import (
    build_summary,
    completed_result_is_reusable,
)
from so101_sim_robot.evaluation.session import (
    build_provenance,
    checkpoint_output_parts,
    load_resume_config,
    new_run_config,
    prepare_provider,
    repository_paths,
)
from so101_sim_robot.evaluation.storage import (
    append_jsonl,
    latest_results,
    load_json,
    utc_now,
    write_json_atomic,
)
from so101_sim_robot.evaluation.suites import compile_suite
from so101_sim_robot.runtime.supervisor import WorkerSupervisor
from so101_sim_robot.simulation.video import VIDEO_CONTRACT
from so101_sim_robot.tasks.api import EpisodeRequest
from so101_sim_robot.tasks.registry import load_task


def _new_output_dir(
    root: Path,
    task_id: str,
    suite_id: str,
    provider_id: str,
    checkpoint: Path,
    execute_horizon: int,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    model_config_id, model_run_id, checkpoint_id = checkpoint_output_parts(checkpoint)
    run_id = f"{timestamp}_{checkpoint_id}_h{execute_horizon}"
    return (
        root
        / task_id
        / suite_id
        / provider_id
        / model_config_id
        / model_run_id
        / run_id
    )


def run_evaluation(args: Any, deployment: dict[str, Any]) -> Path:
    paths = repository_paths()
    plan, suite_path = compile_suite(args.suite)
    if plan["task"] != args.task:
        raise ValueError(
            f"CLI task {args.task!r} does not match benchmark task {plan['task']!r}"
        )
    task = load_task(args.task)
    prepared = prepare_provider(args, deployment)
    control = build_control_profile(
        plan["control_defaults"],
        {
            "execute_horizon": args.execute_horizon,
            "action_ema_alpha": args.action_ema_alpha,
            "max_policy_steps": args.max_policy_steps,
            "final_settle_steps": args.final_settle_steps,
            "inference_seed": args.inference_seed,
        },
        task,
    )
    control_config = {
        "control_id": control_id(control),
        "control_profile": control,
    }
    output_root = Path(deployment["output_root"])
    output_dir = (
        args.resume.expanduser().resolve()
        if args.resume is not None
        else (
            args.output_dir.expanduser().resolve()
            if args.output_dir is not None
            else _new_output_dir(
                output_root,
                args.task,
                plan["source"]["id"],
                args.provider,
                prepared.checkpoint,
                control["execute_horizon"],
            )
        )
    )
    config_path = output_dir / "config.json"
    plan_path = output_dir / "episode_plan.json"
    results_path = output_dir / "results.jsonl"
    if args.resume is not None:
        if not config_path.is_file() or not plan_path.is_file():
            raise FileNotFoundError("--resume requires config.json and episode_plan.json")
        previous_plan = validate_episode_plan(load_json(plan_path))
        if canonical_sha256(previous_plan) != canonical_sha256(plan):
            raise ValueError("resume benchmark plan does not match the selected suite")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(plan_path, plan)

    supervisor = WorkerSupervisor(
        prepared.plugin.build_worker_launch(
            prepared.config,
            prepared.checkpoint,
            prepared.gpus,
        ),
        paths.source_root,
        args.provider,
        prepared.checkpoint,
        output_dir / "worker.log",
        args.response_timeout,
    )
    try:
        supervisor.start()
        metadata = supervisor.metadata
        training_data = metadata.get("training_data")
        if isinstance(training_data, dict) and training_data.get("task") != args.task:
            raise ValueError(
                f"CLI task {args.task!r} does not match checkpoint training task "
                f"{training_data.get('task')!r}"
            )
        if task.descriptor.benchmark_requires_training_data and not isinstance(
            training_data, dict
        ):
            raise ValueError(f"{args.task} benchmark requires checkpoint training_data")
        if control["execute_horizon"] > int(metadata["chunk_size"]):
            raise ValueError(
                f"execute_horizon={control['execute_horizon']} exceeds Provider "
                f"chunk_size={metadata['chunk_size']}"
            )

        plan_sha256 = canonical_sha256(plan)
        immutable = {
            "task": args.task,
            "provider_id": args.provider,
            "checkpoint": str(prepared.checkpoint),
            "episode_plan_sha256": plan_sha256,
            "manifest_hashes": manifest_hashes(plan),
            "control_semantics": {
                **CONTROL_SEMANTICS,
                **dict(task.descriptor.control_semantics),
            },
            "controls": [control_config],
            "video_policy": "all",
            "video_contract": VIDEO_CONTRACT,
        }
        scheduling = {
            "model_gpus": list(prepared.gpus),
            "egl_devices": [int(args.egl_device)],
            "parallel_runs": 1,
            "response_timeout": args.response_timeout,
            "started_at": utc_now(),
        }
        current = new_run_config(
            mode="benchmark",
            immutable=immutable,
            provider_metadata=metadata,
            warmup=supervisor.warmup,
            provenance=build_provenance(
                paths.repo_root,
                Path(prepared.config["project_root"]),
            ),
            scheduling=scheduling,
        )
        current["source_benchmark"] = str(suite_path)
        run_config = (
            load_resume_config(
                config_path,
                immutable=immutable,
                provider_metadata=metadata,
                scheduling=scheduling,
            )
            if args.resume is not None
            else current
        )
        write_json_atomic(config_path, run_config)

        existing = latest_results(results_path)
        total = len(plan["episodes"])
        reusable = sum(
            completed_result_is_reusable(existing.get(item["episode_id"], {}), output_dir)
            for item in plan["episodes"]
        )
        print(
            f"suite={plan['source']['id']} provider={args.provider} "
            f"checkpoint={prepared.checkpoint}\noutput_dir={output_dir}\n"
            f"planned={total} reusable={reusable} control={control}",
            flush=True,
        )
        for index, spec in enumerate(plan["episodes"], start=1):
            old = existing.get(spec["episode_id"])
            if old is not None and completed_result_is_reusable(old, output_dir):
                print(f"[{index}/{total}] skip {spec['episode_id']} (complete)", flush=True)
                continue
            print(f"[{index}/{total}] run {spec['episode_id']}", flush=True)
            outcome = task.run_episode(
                EpisodeRequest(
                    spec=spec,
                    worker=supervisor,
                    metadata=metadata,
                    output_dir=output_dir,
                    control=control,
                )
            )
            append_jsonl(results_path, outcome.result)
            existing[spec["episode_id"]] = outcome.result
            print(
                f"  success={outcome.result['success']} "
                f"termination={outcome.result['termination']} "
                f"steps={outcome.result['policy_steps']} "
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
            control_config,
        )
        write_json_atomic(output_dir / "summary.json", summary)
        write_summary_markdown(output_dir / "summary.md", summary)
        print(json.dumps(summary["overall"], indent=2, ensure_ascii=False), flush=True)
        return output_dir
    finally:
        supervisor.close()


__all__ = ["run_evaluation"]
