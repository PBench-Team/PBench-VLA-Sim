from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from so101_sim_robot.evaluation import benchmark
from so101_sim_robot.evaluation.storage import load_jsonl, write_json_atomic
from so101_sim_robot.pbench import job
from so101_sim_robot.pbench.results import RESULT_SCHEMA
from so101_sim_robot.simulation.video import VIDEO_LAYOUT


def test_trial_job_uses_trial_session_and_writes_result(
    monkeypatch, tmp_path: Path
) -> None:
    sessions = []

    class FakeClient:
        def __init__(self, path, token, session_id, *, timeout):
            sessions.append((path, token, session_id, timeout))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return None

    result_path = tmp_path / "result.json"
    config = {
        "schema": job.JOB_SCHEMA,
        "trial_id": "1-1_round1",
        "task_id": "1-1",
        "round": 1,
        "rule": {"prompts": []},
        "layout": {"board": {}},
        "trial_hash": "hash",
        "provider_metadata": {"provider_id": "test"},
        "control": {"execute_horizon": 8},
        "output_dir": str(tmp_path),
        "result_path": str(result_path),
    }
    config_path = tmp_path / "config.json"
    write_json_atomic(config_path, config)
    monkeypatch.setenv("SO101_SIM_BROKER_SOCKET", str(tmp_path / "broker.sock"))
    monkeypatch.setenv("SO101_SIM_BROKER_TOKEN", "secret")
    monkeypatch.setenv("SO101_SIM_BROKER_TIMEOUT", "12.5")
    monkeypatch.setattr(job, "InferenceBrokerClient", FakeClient)
    monkeypatch.setattr(
        job,
        "run_trial",
        lambda **kwargs: ({"trial_id": "1-1_round1", "status": "completed"}, None),
    )

    job.run_job(config_path)

    assert sessions == [(tmp_path / "broker.sock", "secret", "1-1_round1", 12.5)]
    assert json.loads(result_path.read_text(encoding="utf-8"))["status"] == "completed"


def test_parallel_scheduler_limits_processes_and_serializes_results(
    monkeypatch, tmp_path: Path
) -> None:
    running = 0
    max_running = 0
    egl_devices = []

    class FakeTrialProcess:
        next_pid = 100

        def __init__(self, argv, **kwargs):
            nonlocal running, max_running
            self.pid = FakeTrialProcess.next_pid
            FakeTrialProcess.next_pid += 1
            self.returncode = None
            self.finished = False
            running += 1
            max_running = max(max_running, running)
            egl_devices.append(kwargs["env"]["MUJOCO_EGL_DEVICE_ID"])
            config = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
            video_path = (
                Path(config["output_dir"]) / "videos" / f"{config['trial_id']}.mp4"
            )
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_path.write_bytes(b"video")
            write_json_atomic(
                Path(config["result_path"]),
                {
                    "schema": RESULT_SCHEMA,
                    "trial_id": config["trial_id"],
                    "trial_hash": config["trial_hash"],
                    "status": "completed",
                    "score": 0.5,
                    "success": False,
                    "video_layout": VIDEO_LAYOUT,
                    "video_path": str(video_path.relative_to(config["output_dir"])),
                },
            )

        def poll(self):
            nonlocal running
            if not self.finished:
                self.finished = True
                self.returncode = 0
                running -= 1
            return self.returncode

    monkeypatch.setattr(benchmark.subprocess, "Popen", FakeTrialProcess)
    output_dir = tmp_path / "output"
    job_configs = [
        benchmark._trial_job_config(
            output_dir=output_dir,
            task_id=f"1-{index}",
            round_id=1,
            rule={"prompts": []},
            layout={},
            trial_hash=f"hash-{index}",
            provider_metadata={},
            control={},
        )
        for index in (1, 2, 3)
    ]
    existing = {}
    benchmark._run_trial_jobs(
        repo_root=tmp_path,
        source_root=tmp_path,
        output_dir=output_dir,
        results_path=output_dir / "results.jsonl",
        job_configs=job_configs,
        args=SimpleNamespace(
            response_timeout=10.0,
            parallel_trials=2,
            egl_device=[3, 4],
        ),
        broker=SimpleNamespace(
            path=tmp_path / "broker.sock", token="secret", errors=[]
        ),
        supervisor=SimpleNamespace(process=SimpleNamespace(poll=lambda: None)),
        existing=existing,
    )

    assert max_running == 2
    assert egl_devices == ["3", "4", "3"]
    assert len(load_jsonl(output_dir / "results.jsonl")) == 3
    assert set(existing) == {"1-1_round1", "1-2_round1", "1-3_round1"}
