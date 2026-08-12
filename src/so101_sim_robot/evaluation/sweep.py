"""Checkpoint-driven automatic train/heldout control sweep orchestration."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from so101_sim_robot.evaluation.control import (
    CONTROL_SEMANTICS,
    build_control_profile,
    control_id,
)
from so101_sim_robot.evaluation.job import JOB_SCHEMA
from so101_sim_robot.evaluation.plans import (
    canonical_sha256,
    finalize_plan,
    manifest_hashes,
    validate_episode_plan,
)
from so101_sim_robot.evaluation.report import write_summary_markdown
from so101_sim_robot.evaluation.results import completed_sweep_result_is_reusable
from so101_sim_robot.evaluation.selection import deterministic_sample
from so101_sim_robot.evaluation.session import (
    build_provenance,
    checkpoint_output_parts,
    load_resume_config,
    new_run_config,
    prepare_provider,
    repository_paths,
)
from so101_sim_robot.evaluation.storage import (
    latest_results,
    load_json,
    utc_now,
    write_json_atomic,
)
from so101_sim_robot.providers.registry import load_provider
from so101_sim_robot.runtime.broker import InferenceBroker
from so101_sim_robot.runtime.supervisor import WorkerSupervisor
from so101_sim_robot.simulation.video import VIDEO_CONTRACT
from so101_sim_robot.tasks.api import PlanRequest
from so101_sim_robot.tasks.registry import load_task

SWEEP_SUMMARY_SCHEMA = "so101-sim-sweep-summary-v2"


def _progress(message: str, *, control_id: str | None = None) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    prefix = f"[{control_id}]" if control_id else "[so101-sim]"
    print(f"{timestamp} {prefix} {message}", flush=True)


def _emit_job_output(config: dict, emitted: int, *, force: bool = False) -> int:
    path = Path(config["output_dir"]) / "runner.log"
    if not path.is_file():
        return emitted
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    complete = len(lines)
    if text and not force and not text.endswith(("\n", "\r")):
        complete -= 1
    for line in lines[emitted:complete]:
        _progress(line, control_id=config["control_id"])
    return complete


def _new_output_dir(
    root: Path,
    task_id: str,
    provider_id: str,
    checkpoint: Path,
) -> Path:
    model_config_id, model_run_id, checkpoint_id = checkpoint_output_parts(checkpoint)
    run_id = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{checkpoint_id}"
    return (
        root
        / task_id
        / "auto"
        / provider_id
        / model_config_id
        / model_run_id
        / run_id
    )


def _control_profile(args: Any, value: tuple[int, float]) -> dict[str, Any]:
    horizon, alpha = value
    task = load_task(args.task)
    return build_control_profile(
        task.descriptor.control_defaults,
        {
            "execute_horizon": horizon,
            "action_ema_alpha": alpha,
            "max_policy_steps": int(args.max_policy_steps),
            "final_settle_steps": int(args.final_settle_steps),
            "inference_seed": int(args.inference_seed),
        },
        task,
    )


def _job_config(
    output_dir: Path,
    plan_path: Path,
    run_config_path: Path,
    plan_sha256: str,
    provider_metadata: dict,
    args: Any,
    value: tuple[int, float],
) -> dict[str, Any]:
    profile = _control_profile(args, value)
    identifier = control_id(profile)
    return {
        "schema": JOB_SCHEMA,
        "control_id": identifier,
        "control_profile": profile,
        "episode_plan": str(plan_path),
        "episode_plan_sha256": plan_sha256,
        "run_config": str(run_config_path),
        "provider_metadata": provider_metadata,
        "video_policy": args.video_policy,
        "output_dir": str(output_dir / "controls" / identifier),
    }


def _control_is_complete(plan: dict, config: dict) -> bool:
    output_dir = Path(config["output_dir"])
    if not (output_dir / "summary.json").is_file():
        return False
    results = latest_results(output_dir / "results.jsonl")
    return all(
        completed_sweep_result_is_reusable(
            results.get(item["episode_id"], {}),
            output_dir,
            config["video_policy"],
        )
        for item in plan["episodes"]
    )


def _write_top_summary(
    output_dir: Path,
    plan: dict,
    run_config: dict,
    control_configs: list[dict],
) -> None:
    controls = []
    for config in control_configs:
        control_dir = Path(config["output_dir"])
        complete = _control_is_complete(plan, config)
        summary_path = control_dir / "summary.json"
        results = latest_results(control_dir / "results.jsonl")
        control_summary = load_json(summary_path) if complete else None
        if control_summary is not None:
            write_summary_markdown(control_dir / "summary.md", control_summary)
        controls.append(
            {
                "control_id": config["control_id"],
                "control_profile": config["control_profile"],
                "status": "complete" if complete else "incomplete",
                "completed_episodes": sum(
                    completed_sweep_result_is_reusable(
                        results.get(item["episode_id"], {}),
                        control_dir,
                        config["video_policy"],
                    )
                    for item in plan["episodes"]
                ),
                "planned_episodes": len(plan["episodes"]),
                "summary": control_summary,
            }
        )
    summary = {
        "schema": SWEEP_SUMMARY_SCHEMA,
        "mode": "automatic",
        "task": run_config["immutable"]["task"],
        "source_id": plan["source"]["id"],
        "provider_id": run_config["immutable"]["provider_id"],
        "checkpoint": run_config["immutable"]["checkpoint"],
        "episode_plan_sha256": run_config["immutable"]["episode_plan_sha256"],
        "generated_at": utc_now(),
        "complete": all(item["status"] == "complete" for item in controls),
        "controls": controls,
    }
    write_json_atomic(output_dir / "summary.json", summary)
    write_summary_markdown(output_dir / "summary.md", summary)


def _terminate_jobs(active: dict[subprocess.Popen, tuple[IO[str], dict, int]]) -> None:
    for process in active:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10
    for process, (log, config, emitted) in active.items():
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        _emit_job_output(config, emitted, force=True)
        log.close()


def _run_jobs(
    repo_root: Path,
    source_root: Path,
    output_dir: Path,
    plan: dict,
    run_config: dict,
    control_configs: list[dict],
    args: Any,
    broker: InferenceBroker,
    supervisor: WorkerSupervisor,
) -> None:
    pending = [config for config in control_configs if not _control_is_complete(plan, config)]
    active: dict[subprocess.Popen, tuple[IO[str], dict, int]] = {}

    def launch(config: dict, index: int) -> None:
        control_dir = Path(config["output_dir"])
        control_dir.mkdir(parents=True, exist_ok=True)
        log = (control_dir / "runner.log").open("a", encoding="utf-8")
        env = dict(os.environ)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(source_root) + (os.pathsep + existing if existing else "")
        env["SO101_SIM_BROKER_SOCKET"] = str(broker.path)
        env["SO101_SIM_BROKER_TOKEN"] = broker.token
        env["SO101_SIM_BROKER_TIMEOUT"] = str(
            float(args.response_timeout) * max(1, int(args.parallel_runs)) + 5.0
        )
        env["MUJOCO_GL"] = "egl"
        env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_device[index % len(args.egl_device)])
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "so101_sim_robot.evaluation.job",
                "--job-config",
                str(control_dir / "config.json"),
            ],
            cwd=repo_root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        active[process] = (log, config, 0)
        _progress(
            f"started on EGL device {env['MUJOCO_EGL_DEVICE_ID']}",
            control_id=config["control_id"],
        )

    next_device = 0
    try:
        pending_ids = {config["control_id"] for config in pending}
        for config in control_configs:
            if config["control_id"] not in pending_ids:
                _progress("already complete; skipping", control_id=config["control_id"])
        while pending or active:
            while pending and len(active) < min(args.parallel_runs, len(control_configs)):
                launch(pending.pop(0), next_device)
                next_device += 1
            for process, (log, config, emitted) in list(active.items()):
                active[process] = (log, config, _emit_job_output(config, emitted))
            if supervisor.process is None or supervisor.process.poll() is not None:
                raise RuntimeError("shared model Worker exited during sweep")
            if broker.errors:
                raise RuntimeError(f"inference broker failed: {broker.errors[0]}")
            completed = [process for process in active if process.poll() is not None]
            for process in completed:
                log, config, emitted = active.pop(process)
                _emit_job_output(config, emitted, force=True)
                log.close()
                if process.returncode != 0:
                    raise RuntimeError(
                        f"control job {config['control_id']} exited {process.returncode}; "
                        f"see {Path(config['output_dir']) / 'runner.log'}"
                    )
                if not _control_is_complete(plan, config):
                    raise RuntimeError(
                        f"control job {config['control_id']} exited without complete results"
                    )
                _progress("complete", control_id=config["control_id"])
                _write_top_summary(output_dir, plan, run_config, control_configs)
            if not completed:
                time.sleep(0.2)
    except BaseException:
        _terminate_jobs(active)
        active.clear()
        raise


def run_sweep(args: Any, deployment: dict) -> Path:
    paths = repository_paths()
    provider = load_provider(args.provider)
    if args.inference_batch_size not in provider.descriptor.inference_batch_sizes:
        raise ValueError(
            f"Provider {args.provider} supports inference batch sizes "
            f"{provider.descriptor.inference_batch_sizes}, got "
            f"{args.inference_batch_size}"
        )
    prepared = prepare_provider(args, deployment)
    task = load_task(args.task)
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
                args.provider,
                prepared.checkpoint,
            )
        )
    )
    if args.resume is None:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
    elif not output_dir.is_dir():
        raise FileNotFoundError(output_dir)

    _progress(f"output directory: {output_dir}")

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
        inference_batch_size=args.inference_batch_size,
    )
    broker: InferenceBroker | None = None
    run_config: dict | None = None
    plan: dict | None = None
    control_configs: list[dict] = []
    try:
        worker_started = time.monotonic()
        _progress(
            f"loading provider={args.provider} checkpoint={prepared.checkpoint} "
            f"model_gpus={list(prepared.gpus)}"
        )
        supervisor.start()
        metadata = supervisor.metadata
        if args.inference_batch_size > 1:
            expected_batching = {
                "mode": "fixed_padded",
                "batch_size": args.inference_batch_size,
                "padding": "repeat_last",
            }
            if metadata.get("batching") != expected_batching:
                raise ValueError(
                    "Provider batching handshake does not match the requested "
                    f"configuration: {metadata.get('batching')!r}"
                )
        _progress(
            f"worker ready in {time.monotonic() - worker_started:.1f}s; "
            f"chunk_size={metadata['chunk_size']}"
        )
        capabilities = metadata["capabilities"]
        if capabilities.get("inference_seed") is not True:
            raise ValueError("automatic run requires request-local inference_seed support")
        if capabilities.get("multiplex_sessions") is not True:
            raise ValueError("automatic run requires multiplex_sessions support")
        training_data = metadata.get("training_data")
        if not isinstance(training_data, dict):
            raise ValueError("automatic run requires checkpoint training_data")
        if training_data.get("task") != args.task:
            raise ValueError(
                f"CLI task {args.task!r} does not match checkpoint training task "
                f"{training_data.get('task')!r}"
            )
        dataset_root_value = deployment["dataset_roots"].get(args.task)
        if dataset_root_value is None:
            raise ValueError(f"deployment does not configure dataset_roots.{args.task}")
        dataset_names = [item["name"] for item in training_data["datasets"]]
        _progress(f"checkpoint training datasets: {', '.join(dataset_names)}")
        controls = [_control_profile(args, value) for value in args.controls]
        for control in controls:
            if control["execute_horizon"] > int(metadata["chunk_size"]):
                raise ValueError(
                    f"execute_horizon={control['execute_horizon']} exceeds Provider chunk_size="
                    f"{metadata['chunk_size']}"
                )
        _progress(
            f"building train-seen/heldout plan: "
            f"{args.episodes_per_dataset}+{args.episodes_per_dataset} per dataset"
        )
        generated_plan = finalize_plan(
            task.build_plan(
                PlanRequest(
                    dataset_root=Path(dataset_root_value),
                    training_data=training_data,
                    episodes_per_dataset=args.episodes_per_dataset,
                    selection_seed=args.selection_seed,
                    test_seed_offset=args.test_seed_offset,
                    splits=args.splits,
                    deterministic_sample=deterministic_sample,
                )
            )
        )
        if generated_plan.get("task") != args.task:
            raise ValueError("task planner returned a plan for a different task")
        _progress(
            f"episode plan ready: {len(generated_plan['episodes'])} episodes, "
            f"{len(generated_plan['datasets'])} datasets"
        )
        plan_path = output_dir / "episode_plan.json"
        if args.resume is not None:
            if not plan_path.is_file() or not (output_dir / "config.json").is_file():
                raise FileNotFoundError("--resume requires config.json and episode_plan.json")
            plan = validate_episode_plan(load_json(plan_path))
            if canonical_sha256(plan) != canonical_sha256(generated_plan):
                raise ValueError("resume training manifests or episode plan have changed")
        else:
            plan = generated_plan
            write_json_atomic(plan_path, plan)
        plan_sha256 = canonical_sha256(plan)
        immutable = {
            "task": args.task,
            "provider_id": args.provider,
            "checkpoint": str(prepared.checkpoint),
            "training_data": training_data,
            "manifest_hashes": manifest_hashes(plan),
            "episode_plan_sha256": plan_sha256,
            "control_semantics": {
                **CONTROL_SEMANTICS,
                **dict(task.descriptor.control_semantics),
            },
            "controls": [
                {
                    "control_id": control_id(control),
                    "control_profile": control,
                }
                for control in controls
            ],
            "episodes_per_dataset": args.episodes_per_dataset,
            "selection_seed": args.selection_seed,
            "test_seed_offset": args.test_seed_offset,
            "inference_seed": args.inference_seed,
            "video_policy": args.video_policy,
            "video_contract": VIDEO_CONTRACT,
            "splits": list(args.splits),
        }
        if args.inference_batch_size > 1:
            immutable["inference_batching"] = {
                "mode": "fixed_padded",
                "batch_size": args.inference_batch_size,
                "wait_ms": args.inference_batch_wait_ms,
                "padding": "repeat_last",
            }
        scheduling = {
            "model_gpus": list(prepared.gpus),
            "egl_devices": list(args.egl_device),
            "parallel_runs": args.parallel_runs,
            "response_timeout": args.response_timeout,
            "started_at": utc_now(),
        }
        current_config = new_run_config(
            mode="automatic",
            immutable=immutable,
            provider_metadata=metadata,
            warmup=supervisor.warmup,
            provenance=build_provenance(
                paths.repo_root,
                Path(prepared.config["project_root"]),
            ),
            scheduling=scheduling,
        )
        config_path = output_dir / "config.json"
        run_config = (
            load_resume_config(
                config_path,
                immutable=immutable,
                provider_metadata=metadata,
                scheduling=scheduling,
            )
            if args.resume is not None
            else current_config
        )
        write_json_atomic(config_path, run_config)

        control_configs = [
            _job_config(
                output_dir,
                plan_path,
                config_path,
                plan_sha256,
                metadata,
                args,
                value,
            )
            for value in args.controls
        ]
        for config in control_configs:
            control_dir = Path(config["output_dir"])
            control_dir.mkdir(parents=True, exist_ok=True)
            job_path = control_dir / "config.json"
            if args.resume is not None and job_path.is_file():
                previous_job = load_json(job_path)
                if previous_job.get("schema") != JOB_SCHEMA:
                    raise ValueError(
                        f"resume job schema must be {JOB_SCHEMA}; legacy runs require "
                        "the old checkout or a new output directory"
                    )
                if previous_job != config:
                    raise ValueError(
                        f"resume control configuration does not match: {config['control_id']}"
                    )
            write_json_atomic(job_path, config)
        _write_top_summary(output_dir, plan, run_config, control_configs)
        broker = InferenceBroker(
            supervisor,
            inference_batch_size=args.inference_batch_size,
            inference_batch_wait_ms=args.inference_batch_wait_ms,
        )
        broker.start()
        _progress(
            f"starting {len(control_configs)} controls with "
            f"parallel_runs={min(args.parallel_runs, len(control_configs))}"
        )
        _run_jobs(
            paths.repo_root,
            paths.source_root,
            output_dir,
            plan,
            run_config,
            control_configs,
            args,
            broker,
            supervisor,
        )
        _write_top_summary(output_dir, plan, run_config, control_configs)
        _progress(f"sweep complete: {output_dir}")
        return output_dir
    except BaseException as error:
        _progress(f"aborted: {type(error).__name__}: {error}")
        raise
    finally:
        if run_config is not None and plan is not None and control_configs:
            try:
                _write_top_summary(output_dir, plan, run_config, control_configs)
            except Exception:
                pass
        if broker is not None:
            broker.close()
        supervisor.close()
