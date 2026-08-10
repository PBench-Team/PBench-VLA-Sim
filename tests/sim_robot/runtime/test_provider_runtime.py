from __future__ import annotations

import sys
from pathlib import Path

import pytest

from so101_sim_robot.providers.api import WorkerLaunch
from so101_sim_robot.runtime.supervisor import WorkerSupervisor


def worker_launch(root: Path, checkpoint: Path, chunk_size: int) -> WorkerLaunch:
    return WorkerLaunch(
        argv=(
            sys.executable,
            str(root / "tests/sim_robot/runtime/support_worker.py"),
            "--model-path",
            str(checkpoint),
            "--chunk-size",
            str(chunk_size),
        ),
        cwd=str(root),
        env={},
        startup_timeout=10,
    )


def test_worker_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[3]
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text("{}", encoding="utf-8")
    supervisor = WorkerSupervisor(
        worker_launch(root, checkpoint, 4),
        root / "src",
        "test_runtime",
        checkpoint,
        tmp_path / "worker.log",
        5,
    )
    monkeypatch.setenv("SO101_SIM_INFERENCE_BATCH_SIZE", "4")
    socket_path = None
    try:
        supervisor.start()
        assert supervisor.listener is not None
        socket_path = supervisor.listener.path
        assert supervisor.metadata["chunk_size"] == 4
        assert "batching" not in supervisor.metadata
        supervisor.request(
            "reset",
            {"session_id": "test-session", "episode_id": "e1", "prompt": "test"},
        )
        result = supervisor.request(
            "infer",
            {
                "session_id": "test-session",
                "images": {role: b"image" for role in ("wrist", "left_rear", "right_rear")},
                "states": {"joint_position": [1, 2, 3, 4, 5, 6]},
                "prompt": "test",
                "inference_seed": 42,
            },
        )
        assert result["actions"] == [[1, 2, 3, 4, 5, 6]] * 4
    finally:
        supervisor.close()
    assert socket_path is not None and not socket_path.exists()


def test_worker_batch_round_trip_preserves_order_and_blobs(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text("{}", encoding="utf-8")
    supervisor = WorkerSupervisor(
        worker_launch(root, checkpoint, 3),
        root / "src",
        "test_runtime",
        checkpoint,
        tmp_path / "worker.log",
        5,
        inference_batch_size=2,
    )
    try:
        supervisor.start()
        assert supervisor.metadata["batching"]["batch_size"] == 2
        results = supervisor.request_batch(
            [
                {
                    "session_id": f"session-{index}",
                    "images": {"wrist": f"image-{index}".encode("ascii")},
                    "states": {"joint_position": [index] * 6},
                    "prompt": "test",
                    "inference_seed": 40 + index,
                }
                for index in range(2)
            ]
        )
    finally:
        supervisor.close()

    assert [item["diagnostics"]["session_id"] for item in results] == [
        "session-0",
        "session-1",
    ]
    assert [item["diagnostics"]["inference_seed"] for item in results] == [40, 41]
    assert [item["diagnostics"]["images"]["wrist"] for item in results] == [
        "image-0",
        "image-1",
    ]
    assert results[1]["actions"] == [[1, 1, 1, 1, 1, 1]] * 3


def test_crashed_worker_is_detected_and_cleaned_up(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text("{}", encoding="utf-8")
    supervisor = WorkerSupervisor(
        worker_launch(root, checkpoint, 2),
        root / "src",
        "test_runtime",
        checkpoint,
        tmp_path / "worker.log",
        5,
    )
    socket_path = None
    try:
        supervisor.start()
        assert supervisor.listener is not None
        assert supervisor.process is not None
        socket_path = supervisor.listener.path
        supervisor.process.kill()
        supervisor.process.wait(timeout=5)
        with pytest.raises(RuntimeError, match="exited"):
            supervisor.request("ping")
    finally:
        supervisor.close()
    assert socket_path is not None and not socket_path.exists()
