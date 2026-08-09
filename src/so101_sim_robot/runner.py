"""Top-level evaluation orchestration."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

from . import __version__
from .benchmark import canonical_sha256, load_benchmark
from .registry import load_provider
from .results import (
    append_jsonl,
    build_summary,
    completed_result_is_reusable,
    git_metadata,
    latest_results,
    load_json,
    utc_now,
    write_json_atomic,
)
from .runtime.supervisor import WorkerSupervisor
from .tasks.registry import load_task

RUN_SCHEMA = "so101-sim-run-v2"


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return normalized or "checkpoint"


def _new_output_dir(
    root: Path,
    task_id: str,
    suite_id: str,
    provider_id: str,
    checkpoint: Path,
    execute_horizon: int,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    run_id = f"{timestamp}_{_slug(checkpoint.stem)}_h{execute_horizon}"
    return root / task_id / suite_id / provider_id / run_id


def _control_profile(plan: dict, overrides: dict) -> dict:
    control = dict(plan["control_profile"])
    for key, value in overrides.items():
        if value is not None:
            control[key] = value
    if control["execute_horizon"] <= 0:
        raise ValueError("execute_horizon must be positive")
    if control["max_policy_steps"] <= 0 or control["final_settle_steps"] <= 0:
        raise ValueError("policy and settle step counts must be positive")
    alpha = float(control["action_ema_alpha"])
    if not 0.0 < alpha <= 1.0:
        raise ValueError("action_ema_alpha must be in (0, 1]")
    if int(control["inference_seed"]) < 0:
        raise ValueError("inference_seed must be non-negative")
    return control


def _build_provenance(repo_root: Path, provider_root: Path) -> dict:
    stack_path = repo_root / "stack.lock.yaml"
    stack_lock = yaml.safe_load(stack_path.read_text(encoding="utf-8"))
    if not isinstance(stack_lock, dict):
        raise ValueError(f"stack lock must be an object: {stack_path}")
    project = git_metadata(repo_root)
    project["package_version"] = __version__
    return {
        "project": project,
        "stack_lock": stack_lock,
        "provider_project": git_metadata(provider_root),
    }


def run_evaluation(args, deployment: dict) -> Path:
    source_root = Path(__file__).resolve().parents[1]
    repo_root = source_root.parent
    if not (repo_root / "tasks").is_dir():
        raise FileNotFoundError(f"project tasks directory does not exist: {repo_root / 'tasks'}")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    plan, plan_path = load_benchmark(args.suite)
    if plan["task"] != args.task:
        raise ValueError(
            f"CLI task {args.task!r} does not match benchmark task {plan['task']!r}"
        )
    task_driver = load_task(args.task)
    plugin = load_provider(args.provider)
    raw_provider = deployment["providers"].get(args.provider)
    if raw_provider is None:
        raise ValueError(f"deployment does not configure Provider {args.provider}")
    provider_config = plugin.validate_config(raw_provider)
    checkpoint = plugin.validate_checkpoint(provider_config, args.checkpoint)
    gpus = tuple(args.model_gpu or ())
    if len(gpus) not in plugin.descriptor.gpu_counts:
        raise ValueError(
            f"Provider {args.provider} requires GPU count {plugin.descriptor.gpu_counts}, "
            f"got {len(gpus)}"
        )
    control = _control_profile(
        plan,
        {
            "execute_horizon": args.execute_horizon,
            "action_ema_alpha": args.action_ema_alpha,
            "max_policy_steps": args.max_policy_steps,
            "final_settle_steps": args.final_settle_steps,
            "inference_seed": args.inference_seed,
        },
    )
    validate_control = getattr(task_driver, "validate_control", None)
    if validate_control is not None:
        validate_control(control)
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
                plan["suite_id"],
                args.provider,
                checkpoint,
                control["execute_horizon"],
            )
        )
    )
    config_path = output_dir / "config.json"
    saved_plan_path = output_dir / "episode_plan.json"
    results_path = output_dir / "results.jsonl"
    if args.resume is not None:
        if not config_path.is_file() or not saved_plan_path.is_file():
            raise FileNotFoundError("--resume requires config.json and episode_plan.json")
        previous_plan = load_json(saved_plan_path)
        if canonical_sha256(previous_plan) != canonical_sha256(plan):
            raise ValueError("resume benchmark plan does not match the selected suite")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(saved_plan_path, plan)

    launch = plugin.build_worker_launch(provider_config, checkpoint, gpus)
    supervisor = WorkerSupervisor(
        launch,
        source_root,
        args.provider,
        checkpoint,
        output_dir / "worker.log",
        args.response_timeout,
    )
    try:
        supervisor.start()
        training_data = supervisor.metadata.get("training_data")
        if isinstance(training_data, dict) and training_data.get("task") != args.task:
            raise ValueError(
                f"CLI task {args.task!r} does not match checkpoint training task "
                f"{training_data.get('task')!r}"
            )
        if args.task == "tic_tac_toe" and not isinstance(training_data, dict):
            raise ValueError("tic-tac-toe benchmark requires checkpoint training_data")
        if control["execute_horizon"] > int(supervisor.metadata["chunk_size"]):
            raise ValueError(
                f"execute_horizon={control['execute_horizon']} exceeds Provider chunk_size="
                f"{supervisor.metadata['chunk_size']}"
            )
        immutable = {
            "task": args.task,
            "suite_id": plan["suite_id"],
            "suite_sha256": canonical_sha256(plan),
            "provider_id": args.provider,
            "checkpoint": str(checkpoint),
            "control_profile": control,
            "egl_device": int(args.egl_device),
        }
        provenance = _build_provenance(
            repo_root,
            Path(provider_config["project_root"]),
        )
        run_config = {
            "schema": RUN_SCHEMA,
            "created_at": utc_now(),
            "immutable": immutable,
            "provider_metadata": supervisor.metadata,
            "warmup": supervisor.warmup,
            "provenance": provenance,
            "source_benchmark": str(plan_path),
        }
        if args.resume is not None:
            previous = load_json(config_path)
            if previous.get("immutable") != immutable:
                raise ValueError("resume configuration does not match the existing run")
            if previous.get("provider_metadata") != supervisor.metadata:
                raise ValueError("resume Provider handshake does not match the existing run")
            run_config = previous
        else:
            write_json_atomic(config_path, run_config)

        existing = latest_results(results_path)
        total = len(plan["episodes"])
        reusable = sum(
            completed_result_is_reusable(existing.get(item["episode_id"], {}), output_dir)
            for item in plan["episodes"]
        )
        print(
            f"suite={plan['suite_id']} provider={args.provider} checkpoint={checkpoint}\n"
            f"output_dir={output_dir}\nplanned={total} reusable={reusable} control={control}",
            flush=True,
        )
        for index, spec in enumerate(plan["episodes"], start=1):
            old = existing.get(spec["episode_id"])
            if old is not None and completed_result_is_reusable(old, output_dir):
                print(f"[{index}/{total}] skip {spec['episode_id']} (complete)", flush=True)
                continue
            print(f"[{index}/{total}] run {spec['episode_id']}", flush=True)
            result, error = task_driver.run_episode(
                spec,
                sampling_mode=plan["sampling_mode"],
                worker=supervisor,
                metadata=supervisor.metadata,
                output_dir=output_dir,
                control=control,
            )
            if args.task == "tic_tac_toe":
                result.setdefault("split", str(plan["generation"].get("split", "benchmark")))
            append_jsonl(results_path, result)
            existing[spec["episode_id"]] = result
            print(
                f"  success={result['success']} termination={result['termination']} "
                f"steps={result['policy_steps']} video={result['video_path']}",
                flush=True,
            )
            if error is not None:
                raise RuntimeError(
                    f"episode {spec['episode_id']} failed: {result['error']}"
                ) from error
        final_results = latest_results(results_path)
        summary = build_summary(plan, final_results, run_config)
        write_json_atomic(output_dir / "summary.json", summary)
        print(json.dumps(summary["overall"], indent=2, ensure_ascii=False), flush=True)
        return output_dir
    finally:
        supervisor.close()
