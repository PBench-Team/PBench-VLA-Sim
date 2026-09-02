"""PBench v1 evaluation orchestration."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
from so101_sim_robot.pbench.layouts import canonical_sha256, load_layouts
from so101_sim_robot.pbench.results import build_summary, reusable_result
from so101_sim_robot.pbench.rules import SUITE_ID, rule_for, rules_payload
from so101_sim_robot.pbench.runner import run_trial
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
    timestamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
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
        values = ["-" if rounds[str(index)] is None else f"{rounds[str(index)]:.3f}" for index in (1, 2, 3)]
        lines.append(f"| {task_id} | {values[0]} | {values[1]} | {values[2]} |")
    return "\n".join(lines) + "\n"


def run_evaluation(args: Any, deployment: dict[str, Any]) -> Path:
    if args.suite != SUITE_ID:
        raise ValueError(f"only {SUITE_ID} is supported")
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
    immutable = {
        "suite_id": SUITE_ID,
        "provider_id": args.provider,
        "checkpoint": str(prepared.checkpoint),
        "selected_trials": [list(item) for item in selected],
        "rules_sha256": canonical_sha256(rules_payload()),
        "selected_rules_sha256": canonical_sha256(selected_rules),
        "layouts_sha256": canonical_sha256(layouts),
        "control": control,
        "video_contract": VIDEO_CONTRACT,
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
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(plan_path, plan)
    else:
        if not config_path.is_file() or not plan_path.is_file():
            raise FileNotFoundError("--resume requires PBench config.json and pbench_plan.json")
        previous_plan = load_json(plan_path)
        if previous_plan.get("schema") != PLAN_SCHEMA or previous_plan != plan:
            raise ValueError("resume PBench plan does not match; legacy outputs are not resumable")

    supervisor = WorkerSupervisor(
        prepared.plugin.build_worker_launch(prepared.config, prepared.checkpoint, prepared.gpus),
        paths.source_root,
        args.provider,
        prepared.checkpoint,
        output_dir / "worker.log",
        args.response_timeout,
    )
    try:
        supervisor.start()
        metadata = supervisor.metadata
        if control["execute_horizon"] > int(metadata["chunk_size"]):
            raise ValueError(
                f"execute_horizon={control['execute_horizon']} exceeds Provider chunk_size={metadata['chunk_size']}"
            )
        scheduling = {
            "model_gpus": list(prepared.gpus),
            "egl_device": int(args.egl_device),
            "response_timeout": float(args.response_timeout),
            "started_at": utc_now(),
        }
        if args.resume is None:
            run_config = {
                "schema": RUN_SCHEMA,
                "created_at": utc_now(),
                "immutable": immutable,
                "provider_metadata": metadata,
                "warmup": supervisor.warmup,
                "provenance": build_provenance(paths.repo_root, Path(prepared.config["project_root"])),
                "layout_file": str(args.layout_file.expanduser().resolve()),
                "scheduling_history": [scheduling],
            }
        else:
            run_config = load_json(config_path)
            if run_config.get("schema") != RUN_SCHEMA:
                raise ValueError("legacy evaluation outputs are not resumable as PBench")
            if run_config.get("immutable") != immutable:
                raise ValueError("resume immutable PBench configuration does not match")
            if run_config.get("provider_metadata") != metadata:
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
            f"output_dir={output_dir}\nplanned={len(selected)} reusable={reusable}",
            flush=True,
        )
        for index, (task_id, round_id) in enumerate(selected, start=1):
            trial_id = f"{task_id}_round{round_id}"
            item = by_id[trial_id]
            if reusable_result(existing.get(trial_id, {}), output_dir, item["trial_hash"]):
                print(f"[{index}/{len(selected)}] skip {trial_id} (complete)", flush=True)
                continue
            print(f"[{index}/{len(selected)}] run {trial_id}", flush=True)
            result, error = run_trial(
                task_id=task_id,
                round_id=round_id,
                rule=selected_rules[trial_id],
                layout=layouts["trials"][task_id][str(round_id)],
                trial_hash=item["trial_hash"],
                worker=supervisor,
                metadata=metadata,
                output_dir=output_dir,
                control=control,
            )
            append_jsonl(results_path, result)
            existing[trial_id] = result
            print(
                f"  score={result['score']:.3f}/1 success={result['success']} video={result['video_path']}",
                flush=True,
            )
            if error is not None:
                raise RuntimeError(f"PBench trial {trial_id} infrastructure error: {result['error']}") from error

        summary = build_summary(
            selected,
            _latest_results(results_path),
            provider_id=args.provider,
            checkpoint=str(prepared.checkpoint),
        )
        write_json_atomic(output_dir / "summary.json", summary)
        (output_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
        print(json.dumps(summary["selected_score"], indent=2), flush=True)
        return output_dir
    finally:
        supervisor.close()


__all__ = ["PLAN_SCHEMA", "RUN_SCHEMA", "_new_output_dir", "run_evaluation"]
