from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from so101_sim_robot.protocol.contracts import validate_actions, validate_handshake
from so101_sim_robot.providers.dummy.spec import DummyPlugin
from so101_sim_robot.providers.dummy.worker import DummyWorkerAdapter


def test_dummy_plugin_config_checkpoint_and_launch(tmp_path: Path) -> None:
    plugin = DummyPlugin()
    ckpt = tmp_path / "dummy_ckpt"
    ckpt.mkdir()
    config = plugin.validate_config(
        {
            "project_root": str(tmp_path),
            "python": sys.executable,
            "checkpoint_roots": [str(tmp_path)],
            "options": {"control_hz": 30, "chunk_size": 4},
        }
    )
    resolved = plugin.validate_checkpoint(config, ckpt)
    assert resolved == ckpt.resolve()
    launch = plugin.build_worker_launch(config, resolved, (0,))
    assert launch.argv[:3] == (
        sys.executable,
        "-m",
        "so101_sim_robot.providers.dummy.worker",
    )
    assert "--control-hz" in launch.argv
    assert "--chunk-size" in launch.argv

    with pytest.raises(ValueError, match="chunk_size"):
        plugin.validate_config(
            {
                "project_root": str(tmp_path),
                "python": sys.executable,
                "checkpoint_roots": [str(tmp_path)],
                "options": {"chunk_size": 0},
            }
        )


def test_dummy_worker_handshake_and_hold_pose(tmp_path: Path) -> None:
    adapter = DummyWorkerAdapter(tmp_path, control_hz=30, chunk_size=4)
    adapter.load()
    handshake = validate_handshake(adapter.metadata)
    assert handshake["provider_id"] == "dummy"
    assert handshake["control_hz"] == 30
    assert handshake["chunk_size"] == 4

    pose = [0.1, -0.2, 0.3, 0.4, -0.5, 0.2]
    result = adapter.infer(
        "bench",
        {
            "states": {"joint_position": pose},
            "images": {},
            "prompt": "place cube",
        },
    )
    actions = validate_actions(result["actions"], chunk_size=4)
    np.testing.assert_allclose(actions, np.tile(pose, (4, 1)), atol=1e-6)


def test_dummy_worker_supervisor_ipc_and_clean_teardown(tmp_path: Path) -> None:
    from so101_sim_robot.runtime.supervisor import WorkerSupervisor

    plugin = DummyPlugin()
    ckpt = tmp_path / "dummy_ckpt"
    ckpt.mkdir()
    config = plugin.validate_config(
        {
            "project_root": str(tmp_path),
            "python": sys.executable,
            "checkpoint_roots": [str(tmp_path)],
            "options": {"control_hz": 30, "chunk_size": 4},
        }
    )
    resolved = plugin.validate_checkpoint(config, ckpt)
    launch = plugin.build_worker_launch(config, resolved, ())
    source_root = Path(__file__).resolve().parents[3] / "src"
    log_path = tmp_path / "worker.log"

    supervisor = WorkerSupervisor(
        launch,
        source_root=source_root,
        provider_id="dummy",
        checkpoint=resolved,
        log_path=log_path,
        response_timeout=15.0,
    )
    supervisor.start()
    try:
        assert supervisor.request("ping")["pong"] is True
        assert supervisor.request("reset", {"episode_id": "ep0", "prompt": "place"})[
            "reset"
        ] is True
        pose = [0.1, -0.2, 0.3, 0.4, -0.5, 0.2]
        result = supervisor.request(
            "infer",
            {"states": {"joint_position": pose}, "image_roles": [], "prompt": "place"},
        )
        np.testing.assert_allclose(
            validate_actions(result["actions"], chunk_size=4),
            np.tile(pose, (4, 1)),
            atol=1e-6,
        )
        process = supervisor.process
        assert process is not None
        assert supervisor.worker is not None
        assert supervisor.worker.request("shutdown")["shutdown"] is True
        assert process.wait(timeout=5) == 0
    finally:
        supervisor.close()

    log_text = log_path.read_text(encoding="utf-8")
    assert "Traceback" not in log_text
    assert "AttributeError" not in log_text
