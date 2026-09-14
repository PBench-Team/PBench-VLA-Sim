"""Run the 25/25 and 50/50 collection campaigns with memory guarding."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

COLLECTION_TASKS = (
    ("desk01", 3),
    ("microwave", 7),
    ("toaster", 6),
    ("tic_tac_toe", 4),
)
REPLAY_TASKS = ("desk01", "microwave", "toaster", "tic_tac_toe")
MICROWAVE_EVIDENCE_FILES = (
    "validation_report.json",
    "suite_manifest.json",
    "results.jsonl",
)


@dataclass(frozen=True)
class Lane:
    name: str
    expert_hz: int
    dataset_fps: int
    egl_device: int
    output_root: Path
    work_root: Path
    evidence_root: Path


@dataclass(frozen=True)
class Job:
    phase: str
    task: str
    command: tuple[str, ...]
    log_path: Path


@dataclass
class LaneState:
    lane: Lane
    jobs: list[Job]
    next_job: int = 0
    status: str = "queued"
    completed: list[str] = field(default_factory=list)
    failure: dict[str, Any] | None = None


@dataclass
class ActiveJob:
    lane_state: LaneState
    job: Job
    process: subprocess.Popen[str]
    log_handle: Any
    started_at: str
    paused: bool = False


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _memory_used_gib() -> float:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.strip().split()[0])
    return (values["MemTotal"] - values["MemAvailable"]) / 1024**2


def _prepare_evidence(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"microwave evidence already exists: {destination}")
    destination.mkdir(parents=True)
    for name in MICROWAVE_EVIDENCE_FILES:
        source_path = source / name
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        shutil.copy2(source_path, destination / name)
    _write_json(
        destination / "source_validation.json",
        {
            "source": str(source.resolve()),
            "copied_at": datetime.now().astimezone().isoformat(),
            "purpose": "cadence-specific collection preflight and shards",
        },
    )


def _jobs(
    project_root: Path,
    python_command: tuple[str, ...],
    lane: Lane,
) -> list[Job]:
    jobs = []
    logs = lane.work_root / "logs"
    for task, workers in COLLECTION_TASKS:
        command = [
            *python_command,
            "-m",
            "tasks.collection",
            "collect",
            "--output-root",
            str(lane.output_root),
            "--work-root",
            str(lane.work_root),
            "--task",
            task,
            "--max-workers",
            str(workers),
            "--expert-hz",
            str(lane.expert_hz),
            "--dataset-fps",
            str(lane.dataset_fps),
            "--microwave-evidence-root",
            str(lane.evidence_root),
        ]
        if task == "microwave":
            command.append("--allow-failed-microwave-validation")
        jobs.append(
            Job(
                phase="collect",
                task=task,
                command=tuple(command),
                log_path=logs / f"collect_{task}.log",
            )
        )
    for task in REPLAY_TASKS:
        jobs.append(
            Job(
                phase="replay_action",
                task=task,
                command=(
                    *python_command,
                    str(project_root / "tools/replay_dataset_actions.py"),
                    task,
                    "--dataset-root",
                    str(lane.output_root / task),
                    "--output-dir",
                    str(
                        lane.output_root
                        / task
                        / "meta/replay_pos_action"
                    ),
                    "--workers",
                    "4",
                    "--control-key",
                    "pos_action",
                ),
                log_path=logs / f"replay_{task}.log",
            )
        )
    return jobs


def _status_payload(
    lanes: list[LaneState],
    active: dict[str, ActiveJob],
    *,
    memory_used_gib: float,
    memory_limit_gib: float,
) -> dict[str, Any]:
    return {
        "schema": "so101_dual_collection_campaign_v1",
        "updated_at": datetime.now().astimezone().isoformat(),
        "memory_used_gib": round(memory_used_gib, 2),
        "memory_limit_gib": memory_limit_gib,
        "lanes": {
            state.lane.name: {
                "status": state.status,
                "expert_hz": state.lane.expert_hz,
                "dataset_fps": state.lane.dataset_fps,
                "egl_device": state.lane.egl_device,
                "output_root": str(state.lane.output_root),
                "work_root": str(state.lane.work_root),
                "completed": state.completed,
                "next_job": (
                    None
                    if state.next_job >= len(state.jobs)
                    else {
                        "phase": state.jobs[state.next_job].phase,
                        "task": state.jobs[state.next_job].task,
                    }
                ),
                "failure": state.failure,
            }
            for state in lanes
        },
        "active": {
            name: {
                "pid": job.process.pid,
                "phase": job.job.phase,
                "task": job.job.task,
                "started_at": job.started_at,
                "paused": job.paused,
                "log_path": str(job.job.log_path),
            }
            for name, job in active.items()
        },
    }


def _launch(project_root: Path, state: LaneState) -> ActiveJob:
    job = state.jobs[state.next_job]
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = job.log_path.open("a", encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "MUJOCO_GL": "egl",
            "MUJOCO_EGL_DEVICE_ID": str(state.lane.egl_device),
            "PYTHONPATH": str(project_root),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    started_at = datetime.now().astimezone().isoformat()
    handle.write(
        f"\n[{started_at}] START {' '.join(job.command)}\n"
    )
    handle.flush()
    process = subprocess.Popen(
        job.command,
        cwd=project_root,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    state.status = "running"
    return ActiveJob(state, job, process, handle, started_at)


def _signal_job(active: ActiveJob, sig: signal.Signals) -> None:
    os.killpg(active.process.pid, sig)


def _finish_lane(state: LaneState) -> None:
    state.status = "complete"
    summaries = {}
    for task in REPLAY_TASKS:
        path = (
            state.lane.output_root
            / task
            / "meta/replay_pos_action/summary.json"
        )
        summaries[task] = json.loads(path.read_text(encoding="utf-8"))
    _write_json(
        state.lane.output_root / "campaign_complete.json",
        {
            "schema": "so101_collection_campaign_result_v1",
            "completed_at": datetime.now().astimezone().isoformat(),
            "expert_hz": state.lane.expert_hz,
            "dataset_fps": state.lane.dataset_fps,
            "replay_control_key": "pos_action",
            "replay": summaries,
        },
    )


def _all_collections_complete(lanes: list[LaneState]) -> bool:
    collection_jobs = len(COLLECTION_TASKS)
    return all(
        state.status != "failed" and state.next_job >= collection_jobs
        for state in lanes
    )


def run(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    if args.uv is not None:
        python_command = (
            str(Path(args.uv).resolve()),
            "run",
            "--locked",
            "python",
        )
    elif args.python is not None:
        python_command = (str(Path(args.python).resolve()),)
    else:
        raise ValueError("one of --uv or --python is required")
    campaign_root = Path(args.campaign_root).resolve()
    output_base = Path(args.output_base).resolve()
    validation_source = Path(args.microwave_validation_source).resolve()
    campaign_root.mkdir(parents=True, exist_ok=False)
    lanes = []
    for name, expert_hz, dataset_fps, egl_device in (
        ("sim_25_25", 25, 25, args.egl_device_25),
        ("sim_50_50", 50, 50, args.egl_device_50),
    ):
        output_root = output_base / name
        work_root = campaign_root / name
        if output_root.exists():
            raise FileExistsError(f"output already exists: {output_root}")
        work_root.mkdir(parents=True)
        evidence_root = work_root / "microwave_evidence"
        _prepare_evidence(validation_source, evidence_root)
        lane = Lane(
            name=name,
            expert_hz=expert_hz,
            dataset_fps=dataset_fps,
            egl_device=egl_device,
            output_root=output_root,
            work_root=work_root,
            evidence_root=evidence_root,
        )
        lanes.append(
            LaneState(
                lane=lane,
                jobs=_jobs(project_root, python_command, lane),
            )
        )

    active: dict[str, ActiveJob] = {}
    state_path = campaign_root / "status.json"
    hard_limit = float(args.memory_limit_gib)
    launch_limit = float(args.launch_limit_gib)
    resume_limit = float(args.resume_limit_gib)

    while True:
        used = _memory_used_gib()
        for name, job in list(active.items()):
            returncode = job.process.poll()
            if returncode is None:
                continue
            finished_at = datetime.now().astimezone().isoformat()
            job.log_handle.write(
                f"[{finished_at}] EXIT returncode={returncode}\n"
            )
            job.log_handle.close()
            state = job.lane_state
            del active[name]
            if returncode:
                state.status = "failed"
                state.failure = {
                    "phase": job.job.phase,
                    "task": job.job.task,
                    "returncode": returncode,
                    "log_path": str(job.job.log_path),
                }
                continue
            state.completed.append(f"{job.job.phase}:{job.job.task}")
            state.next_job += 1
            if state.next_job >= len(state.jobs):
                _finish_lane(state)
            else:
                state.status = "queued"

        used = _memory_used_gib()
        if used >= hard_limit:
            for job in active.values():
                if not job.paused:
                    _signal_job(job, signal.SIGSTOP)
                    job.paused = True
        elif used <= resume_limit:
            for job in active.values():
                if job.paused:
                    _signal_job(job, signal.SIGCONT)
                    job.paused = False

        if used <= launch_limit:
            for state in lanes:
                if state.status == "queued" and state.lane.name not in active:
                    next_job = state.jobs[state.next_job]
                    if (
                        next_job.phase == "replay_action"
                        and not _all_collections_complete(lanes)
                    ):
                        continue
                    active[state.lane.name] = _launch(project_root, state)
                    used = _memory_used_gib()
                    if used > launch_limit:
                        break

        if not active and any(state.status == "failed" for state in lanes):
            for state in lanes:
                if state.status == "queued":
                    state.status = "failed"
                    state.failure = {
                        "phase": "replay_action",
                        "task": None,
                        "reason": (
                            "peer collection lane failed before replay barrier"
                        ),
                    }

        _write_json(
            state_path,
            _status_payload(
                lanes,
                active,
                memory_used_gib=_memory_used_gib(),
                memory_limit_gib=hard_limit,
            ),
        )
        if not active and all(
            state.status in {"complete", "failed"} for state in lanes
        ):
            return int(any(state.status == "failed" for state in lanes))
        time.sleep(float(args.poll_seconds))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--uv", type=Path)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    parser.add_argument("--microwave-validation-source", type=Path, required=True)
    parser.add_argument("--egl-device-25", type=int, default=0)
    parser.add_argument("--egl-device-50", type=int, default=5)
    parser.add_argument("--memory-limit-gib", type=float, default=480.0)
    parser.add_argument("--launch-limit-gib", type=float, default=460.0)
    parser.add_argument("--resume-limit-gib", type=float, default=470.0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    return parser


def main() -> None:
    raise SystemExit(run(_parser().parse_args()))


if __name__ == "__main__":
    main()
