"""PBench v1 evaluation orchestration."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from tasks.common.scene_base import CONTACT_PHYSICS_VERSION

from so101_sim_robot.evaluation.session import (
    build_provenance,
    checkpoint_output_parts,
    prepare_provider,
    repository_paths,
)
from so101_sim_robot.evaluation.storage import (
    append_jsonl,
    load_json,
    load_jsonl,
    utc_now,
    write_json_atomic,
)
from so101_sim_robot.pbench.job import JOB_SCHEMA
from so101_sim_robot.pbench.layouts import canonical_sha256, load_layouts
from so101_sim_robot.pbench.results import build_summary, reusable_result
from so101_sim_robot.pbench.rules import SUITE_ID, rule_for, rules_payload
from so101_sim_robot.providers.registry import load_provider
from so101_sim_robot.runtime.broker import InferenceBroker
from so101_sim_robot.runtime.supervisor import WorkerSupervisor
from so101_sim_robot.simulation.video import VIDEO_CONTRACT

RUN_SCHEMA = "so101-pbench-run-v1"
PLAN_SCHEMA = "so101-pbench-plan-v1"


def _new_output_dir(
    root: Path,
    suite_id: str,
    provider_id: str,
    checkpoint: Path,
    execute_horizon: int,
) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d%H%M%S")
    model_config_id, model_run_id, checkpoint_id = checkpoint_output_parts(checkpoint)
    return (
        root
        / suite_id
        / provider_id
        / model_config_id
        / model_run_id
        / f"{timestamp}_{checkpoint_id}_h{execute_horizon}"
    )


def _latest_results(path: Path) -> dict[str, dict[str, Any]]:
    return {row["trial_id"]: row for row in load_jsonl(path)}


def _selected_rules(selected: tuple[tuple[str, int], ...]) -> dict[str, Any]:
    return {
        f"{task_id}_round{round_id}": rule_for(task_id, round_id)
        for task_id, round_id in selected
    }


def _summary_markdown(summary: dict[str, Any]) -> str:
    selected = summary["selected_score"]
    lines = [
        "# PBench v1",
        "",
        f"Selected score: **{selected['score']:.3f}/{selected['out_of']}**",
    ]
    official = summary["official_score"]
    if official is not None:
        lines.append(f"Official score: **{official['score']:.3f}/27**")
    lines.extend(["", "| Task | R1 | R2 | R3 |", "| --- | ---: | ---: | ---: |"])
    for task_id, rounds in summary["matrix"].items():
        values = [
            "-" if rounds[str(index)] is None else f"{rounds[str(index)]:.3f}"
            for index in (1, 2, 3)
        ]
        lines.append(f"| {task_id} | {values[0]} | {values[1]} | {values[2]} |")
    return "\n".join(lines) + "\n"


def _trial_job_config(
    *,
    output_dir: Path,
    task_id: str,
    round_id: int,
    rule: dict[str, Any],
    layout: dict[str, Any],
    trial_hash: str,
    provider_metadata: dict[str, Any],
    control: dict[str, Any],
) -> dict[str, Any]:
    trial_id = f"{task_id}_round{round_id}"
    return {
        "schema": JOB_SCHEMA,
        "trial_id": trial_id,
        "task_id": task_id,
        "round": round_id,
        "rule": rule,
        "layout": layout,
        "trial_hash": trial_hash,
        "provider_metadata": provider_metadata,
        "control": control,
        "output_dir": str(output_dir),
        "result_path": str(output_dir / "jobs" / trial_id / "result.json"),
    }


def _terminate_jobs(
    active: dict[subprocess.Popen, tuple[IO[str], dict[str, Any]]],
) -> None:
    for process in active:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10.0
    for process, (log, _) in active.items():
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        log.close()


def _run_trial_jobs(
    *,
    repo_root: Path,
    source_root: Path,
    output_dir: Path,
    results_path: Path,
    job_configs: list[dict[str, Any]],
    args: Any,
    broker: InferenceBroker,
    supervisor: WorkerSupervisor,
    existing: dict[str, dict[str, Any]],
) -> None:
    active: dict[subprocess.Popen, tuple[IO[str], dict[str, Any]]] = {}
    pending = list(job_configs)
    total = len(job_configs)
    launched = 0

    def launch(config: dict[str, Any]) -> None:
        nonlocal launched
        launched += 1
        trial_id = config["trial_id"]
        job_dir = Path(config["result_path"]).parent
        job_dir.mkdir(parents=True, exist_ok=True)
        Path(config["result_path"]).unlink(missing_ok=True)
        job_path = job_dir / "config.json"
        write_json_atomic(job_path, config)
        log = (job_dir / "runner.log").open("a", encoding="utf-8")
        env = dict(os.environ)
        current_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(source_root) + (
            os.pathsep + current_pythonpath if current_pythonpath else ""
        )
        env["SO101_SIM_BROKER_SOCKET"] = str(broker.path)
        env["SO101_SIM_BROKER_TOKEN"] = broker.token
        env["SO101_SIM_BROKER_TIMEOUT"] = str(
            float(args.response_timeout) * max(1, int(args.parallel_trials)) + 5.0
        )
        env["MUJOCO_GL"] = "egl"
        egl_device = args.egl_device[(launched - 1) % len(args.egl_device)]
        env["MUJOCO_EGL_DEVICE_ID"] = str(egl_device)
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "so101_sim_robot.pbench.job",
                "--job-config",
                str(job_path),
            ],
            cwd=repo_root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        active[process] = (log, config)
        print(
            f"[{launched}/{total}] start {trial_id} egl_device={egl_device}",
            flush=True,
        )

    try:
        while pending or active:
            while pending and len(active) < min(args.parallel_trials, total):
                launch(pending.pop(0))
            if supervisor.process is None or supervisor.process.poll() is not None:
                raise RuntimeError("shared model Worker exited during PBench")
            if broker.errors:
                raise RuntimeError(f"inference broker failed: {broker.errors[0]}")
            completed = [process for process in active if process.poll() is not None]
            for process in completed:
                log, config = active.pop(process)
                log.close()
                result_path = Path(config["result_path"])
                result = load_json(result_path) if result_path.is_file() else None
                if result is not None:
                    if (
                        result.get("trial_id") != config["trial_id"]
                        or result.get("trial_hash") != config["trial_hash"]
                    ):
                        raise RuntimeError(
                            f"PBench job returned mismatched result: {config['trial_id']}"
                        )
                    append_jsonl(results_path, result)
                    existing[config["trial_id"]] = result
                if process.returncode != 0:
                    detail = None if result is None else result.get("error")
                    raise RuntimeError(
                        f"PBench job {config['trial_id']} exited {process.returncode}: "
                        f"{detail or 'see runner.log'}"
                    )
                if result is None or not reusable_result(
                    result, output_dir, config["trial_hash"]
                ):
                    raise RuntimeError(
                        f"PBench job {config['trial_id']} exited without reusable results"
                    )
                print(
                    f"  complete {config['trial_id']} score={result['score']:.3f}/1 "
                    f"success={result['success']} video={result['video_path']}",
                    flush=True,
                )
            if not completed:
                time.sleep(0.2)
    except BaseException:
        _terminate_jobs(active)
        active.clear()
        raise


def run_evaluation(args: Any, deployment: dict[str, Any]) -> Path:
    if args.suite != SUITE_ID:
        raise ValueError(f"only {SUITE_ID} is supported")
    provider = load_provider(args.provider)
    if args.inference_batch_size not in provider.descriptor.inference_batch_sizes:
        raise ValueError(
            f"Provider {args.provider} supports inference batch sizes "
            f"{provider.descriptor.inference_batch_sizes}, got "
            f"{args.inference_batch_size}"
        )
    paths = repository_paths()
    selected = tuple(args.selected_trials)
    layouts = load_layouts(args.layout_file, selected)
    selected_rules = _selected_rules(selected)
    prepared = prepare_provider(args, deployment)
    control = {
        "execute_horizon": int(args.execute_horizon),
        "action_ema_alpha": float(args.action_ema_alpha),
        "inference_seed": int(args.inference_seed),
        "home_tolerances_rad": list(args.home_tolerances_rad),
        "max_duration_s": args.max_duration_s,
        "record_physics": bool(getattr(args, "record_physics", False)),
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
                SUITE_ID,
                args.provider,
                prepared.checkpoint,
                control["execute_horizon"],
            )
        )
    )
    config_path = output_dir / "config.json"
    plan_path = output_dir / "pbench_plan.json"
    results_path = output_dir / "results.jsonl"
    if args.resume is None:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path.touch()
    else:
        if not config_path.is_file() or not plan_path.is_file():
            raise FileNotFoundError(
                "--resume requires PBench config.json and pbench_plan.json"
            )

    supervisor = WorkerSupervisor(
        prepared.plugin.build_worker_launch(
            prepared.config, prepared.checkpoint, prepared.gpus
        ),
        paths.source_root,
        args.provider,
        prepared.checkpoint,
        output_dir / "worker.log",
        args.response_timeout,
        inference_batch_size=args.inference_batch_size,
    )
    broker: InferenceBroker | None = None
    try:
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
        if args.parallel_trials > 1:
            capabilities = metadata["capabilities"]
            if capabilities.get("multiplex_sessions") is not True:
                raise ValueError("parallel PBench requires multiplex_sessions support")
            if capabilities.get("inference_seed") is not True:
                raise ValueError(
                    "parallel PBench requires request-local inference_seed support"
                )
        if control["execute_horizon"] > int(metadata["chunk_size"]):
            raise ValueError(
                f"execute_horizon={control['execute_horizon']} exceeds Provider chunk_size={metadata['chunk_size']}"
            )
        provider_control_hz = int(metadata["control_hz"])
        requested_control_hz = getattr(args, "control_hz", None)
        control["control_hz"] = (
            provider_control_hz
            if requested_control_hz is None
            else int(requested_control_hz)
        )
        effective_metadata = dict(metadata)
        effective_metadata["control_hz"] = control["control_hz"]
        control_hz_selection = {
            "provider_declared": provider_control_hz,
            "requested_override": requested_control_hz,
            "effective": control["control_hz"],
            "source": "provider" if requested_control_hz is None else "cli_override",
        }
        video_contract = {**VIDEO_CONTRACT, "fps": control["control_hz"]}
        immutable = {
            "contact_physics_version": CONTACT_PHYSICS_VERSION,
            "suite_id": SUITE_ID,
            "provider_id": args.provider,
            "checkpoint": str(prepared.checkpoint),
            "selected_trials": [list(item) for item in selected],
            "rules_sha256": canonical_sha256(rules_payload()),
            "selected_rules_sha256": canonical_sha256(selected_rules),
            "layouts_sha256": canonical_sha256(layouts),
            "control": control,
            "control_hz_selection": control_hz_selection,
            "video_contract": video_contract,
        }
        if args.inference_batch_size > 1:
            immutable["inference_batching"] = {
                "mode": "fixed_padded",
                "batch_size": args.inference_batch_size,
                "wait_ms": args.inference_batch_wait_ms,
                "padding": "repeat_last",
            }
        plan = {
            "schema": PLAN_SCHEMA,
            "suite_id": SUITE_ID,
            "selected_trials": [
                {
                    "trial_id": f"{task_id}_round{round_id}",
                    "task_id": task_id,
                    "round": round_id,
                    "trial_hash": canonical_sha256(
                        {
                            "contact_physics_version": CONTACT_PHYSICS_VERSION,
                            "task_id": task_id,
                            "round": round_id,
                            "rule": selected_rules[f"{task_id}_round{round_id}"],
                            "layout": layouts["trials"][task_id][str(round_id)],
                            "control": control,
                        }
                    ),
                }
                for task_id, round_id in selected
            ],
            "rules": selected_rules,
            "layouts": layouts,
        }
        if args.resume is None:
            write_json_atomic(plan_path, plan)
        else:
            previous_plan = load_json(plan_path)
            if previous_plan.get("schema") != PLAN_SCHEMA or previous_plan != plan:
                raise ValueError(
                    "resume PBench plan does not match; legacy outputs are not resumable"
                )
        scheduling = {
            "model_gpus": list(prepared.gpus),
            "egl_devices": list(args.egl_device),
            "parallel_trials": int(args.parallel_trials),
            "inference_batch_size": int(args.inference_batch_size),
            "inference_batch_wait_ms": float(args.inference_batch_wait_ms),
            "response_timeout": float(args.response_timeout),
            "started_at": utc_now(),
        }
        if args.resume is None:
            run_config = {
                "schema": RUN_SCHEMA,
                "created_at": utc_now(),
                "immutable": immutable,
                "provider_metadata": effective_metadata,
                "provider_declared_control_hz": provider_control_hz,
                "warmup": supervisor.warmup,
                "provenance": build_provenance(
                    paths.repo_root, Path(prepared.config["project_root"])
                ),
                "layout_file": str(args.layout_file.expanduser().resolve()),
                "scheduling_history": [scheduling],
            }
        else:
            run_config = load_json(config_path)
            if run_config.get("schema") != RUN_SCHEMA:
                raise ValueError(
                    "legacy evaluation outputs are not resumable as PBench"
                )
            if run_config.get("immutable") != immutable:
                raise ValueError("resume immutable PBench configuration does not match")
            if run_config.get("provider_metadata") != effective_metadata:
                raise ValueError("resume Provider handshake does not match")
            run_config.setdefault("scheduling_history", []).append(scheduling)
        write_json_atomic(config_path, run_config)

        existing = _latest_results(results_path)
        by_id = {item["trial_id"]: item for item in plan["selected_trials"]}
        reusable = sum(
            reusable_result(existing.get(trial_id, {}), output_dir, item["trial_hash"])
            for trial_id, item in by_id.items()
        )
        print(
            f"suite={SUITE_ID} provider={args.provider} checkpoint={prepared.checkpoint}\n"
            f"output_dir={output_dir}\nplanned={len(selected)} reusable={reusable} "
            f"parallel_trials={min(args.parallel_trials, len(selected))} "
            f"inference_batch_size={args.inference_batch_size} "
            f"control_hz={control['control_hz']} "
            f"control_hz_source={control_hz_selection['source']}",
            flush=True,
        )
        job_configs = []
        for index, (task_id, round_id) in enumerate(selected, start=1):
            trial_id = f"{task_id}_round{round_id}"
            item = by_id[trial_id]
            if reusable_result(
                existing.get(trial_id, {}), output_dir, item["trial_hash"]
            ):
                print(
                    f"[{index}/{len(selected)}] skip {trial_id} (complete)", flush=True
                )
                continue
            job_configs.append(
                _trial_job_config(
                    output_dir=output_dir,
                    task_id=task_id,
                    round_id=round_id,
                    rule=selected_rules[trial_id],
                    layout=layouts["trials"][task_id][str(round_id)],
                    trial_hash=item["trial_hash"],
                    provider_metadata=effective_metadata,
                    control=control,
                )
            )

        if job_configs:
            broker = InferenceBroker(
                supervisor,
                inference_batch_size=args.inference_batch_size,
                inference_batch_wait_ms=args.inference_batch_wait_ms,
            )
            broker.start()
            _run_trial_jobs(
                repo_root=paths.repo_root,
                source_root=paths.source_root,
                output_dir=output_dir,
                results_path=results_path,
                job_configs=job_configs,
                args=args,
                broker=broker,
                supervisor=supervisor,
                existing=existing,
            )

        summary = build_summary(
            selected,
            _latest_results(results_path),
            provider_id=args.provider,
            checkpoint=str(prepared.checkpoint),
        )
        write_json_atomic(output_dir / "summary.json", summary)
        (output_dir / "summary.md").write_text(
            _summary_markdown(summary), encoding="utf-8"
        )
        print(json.dumps(summary["selected_score"], indent=2), flush=True)
        return output_dir
    except BaseException as error:
        rows = _latest_results(results_path)
        incomplete = {
            "schema": "so101-pbench-incomplete-summary-v1",
            "status": "incomplete",
            "provider_id": args.provider,
            "checkpoint": str(prepared.checkpoint),
            "error": f"{type(error).__name__}: {error}",
            "official_score": None,
            "full_suite_completed": False,
            "completed_trials": [
                key for key, value in rows.items() if value.get("status") == "completed"
            ],
            "results_path": str(results_path),
        }
        write_json_atomic(output_dir / "incomplete_summary.json", incomplete)
        if not (output_dir / "summary.json").exists():
            write_json_atomic(output_dir / "summary.json", incomplete)
        raise
    finally:
        if broker is not None:
            broker.close()
        supervisor.close()


__all__ = ["PLAN_SCHEMA", "RUN_SCHEMA", "_new_output_dir", "run_evaluation"]
