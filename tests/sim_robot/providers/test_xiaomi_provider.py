from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from so101_sim_robot.providers.xiaomi.spec import XiaomiPlugin
from so101_sim_robot.providers.xiaomi.worker import (
    CHUNK_SIZE,
    MODEL_DIM,
    compose_xr0_state,
    recover_canonical_actions,
)


def _checkpoint(root: Path) -> Path:
    run = root / "checkpoints/sim_desk01_dit_v1"
    checkpoint = run / "epoch=4-step=10000.ckpt"
    weights = checkpoint / "checkpoint/mp_rank_00_model_states.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    (checkpoint / "latest").write_text("checkpoint\n", encoding="utf-8")
    (run / "config.py").write_text("model = {}\n", encoding="utf-8")
    return checkpoint


def _raw_config(root: Path, mode: str = "joint") -> dict:
    qwen = root / "qwen"
    qwen.mkdir(exist_ok=True)
    (qwen / "config.json").write_text("{}", encoding="utf-8")
    return {
        "project_root": str(root),
        "python": sys.executable,
        "checkpoint_roots": [str(root / "checkpoints")],
        "startup_timeout": 1800,
        "options": {
            "control_mode": mode,
            "training_task": "desk01",
            "qwen_model_path": str(qwen),
            "use_bf16": True,
        },
    }


@pytest.mark.parametrize("mode", ["joint", "eef"])
def test_xiaomi_validates_directory_checkpoint_and_launch(tmp_path: Path, mode: str) -> None:
    checkpoint = _checkpoint(tmp_path)
    plugin = XiaomiPlugin()
    config = plugin.validate_config(_raw_config(tmp_path, mode))
    assert plugin.validate_checkpoint(config, checkpoint) == checkpoint.resolve()
    launch = plugin.build_worker_launch(config, checkpoint, (7,))
    assert launch.env["CUDA_VISIBLE_DEVICES"] == "7"
    assert launch.env["QWEN3_VL_MODEL"] == str((tmp_path / "qwen").resolve())
    assert launch.argv[launch.argv.index("--control-mode") + 1] == mode
    assert launch.argv[-1] == "--use-bf16"
    assert launch.env["MIBOT_VLM_PATH"] == str((tmp_path / "qwen").resolve())
    assert launch.env["PYTHONPATH"] == str(tmp_path.resolve())
    assert launch.env["MPLCONFIGDIR"] == str(
        Path(tempfile.gettempdir()) / f"so101-xiaomi-matplotlib-{os.getuid()}"
    )


def test_xiaomi_rejects_invalid_mode_and_incomplete_checkpoint(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    plugin = XiaomiPlugin()
    with pytest.raises(ValueError, match="control_mode"):
        plugin.validate_config(_raw_config(tmp_path, "cartesian"))
    fp32 = _raw_config(tmp_path)
    fp32["options"]["use_bf16"] = False
    with pytest.raises(ValueError, match="must be true"):
        plugin.validate_config(fp32)
    config = plugin.validate_config(_raw_config(tmp_path))
    (checkpoint / "checkpoint/mp_rank_00_model_states.pt").unlink()
    with pytest.raises(FileNotFoundError, match="model weights"):
        plugin.validate_checkpoint(config, checkpoint)


def test_compose_xr0_state_uses_left_joint_and_gripper_slots() -> None:
    joints = np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)
    state = compose_xr0_state(joints)
    assert state.shape == (1, MODEL_DIM)
    assert state[0, 6] == 6
    assert np.array_equal(state[0, 7:12], joints[:5])
    assert state[0, 12] == 0
    assert np.count_nonzero(state) == 6


def test_recover_joint_actions_uses_joint_and_shared_gripper_deltas() -> None:
    raw = np.zeros((CHUNK_SIZE, MODEL_DIM), dtype=np.float32)
    raw[:, 6] = 0.25
    raw[:, 7:12] = np.arange(1, 6, dtype=np.float32)
    joints = np.array([10, 20, 30, 40, 50, 0.5], dtype=np.float32)
    eef = np.array([0.1, 0.2, 0.3, 0, 0, 0, 0.5], dtype=np.float32)
    actions = recover_canonical_actions(raw, joints, eef, "joint")
    assert actions.shape == (CHUNK_SIZE, 6)
    assert np.allclose(actions[:, :5], [11, 22, 33, 44, 55])
    assert np.allclose(actions[:, 5], 0.75)


def test_recover_eef_actions_rotates_local_translation_and_unwraps_rpy() -> None:
    raw = np.zeros((CHUNK_SIZE, MODEL_DIM), dtype=np.float32)
    raw[:, 0] = 0.1
    raw[:, 5] = 0.2
    raw[:, 6] = -0.1
    joints = np.array([0, 0, 0, 0, 0, 0.5], dtype=np.float32)
    eef = np.array([1, 2, 3, 0, 0, np.pi / 2, 0.5], dtype=np.float32)
    actions = recover_canonical_actions(raw, joints, eef, "eef")
    assert actions.shape == (CHUNK_SIZE, 7)
    assert np.allclose(actions[:, :3], [1, 2.1, 3], atol=1e-6)
    assert np.allclose(actions[:, 3:6], [0, 0, np.pi / 2 + 0.2], atol=1e-6)
    assert np.allclose(actions[:, 6], 0.4)


def test_recover_actions_rejects_disagreeing_gripper_state() -> None:
    with pytest.raises(ValueError, match="gripper values disagree"):
        recover_canonical_actions(
            np.zeros((CHUNK_SIZE, MODEL_DIM)),
            np.zeros(6),
            np.array([0, 0, 0, 0, 0, 0, 1]),
            "joint",
        )


def test_xiaomi_adapter_is_session_stateless() -> None:
    from so101_sim_robot.providers.xiaomi.worker import XiaomiWorkerAdapter

    adapter = XiaomiWorkerAdapter("/checkpoint", "/config.py")
    assert adapter.reset("session-a", "episode-1", "task") == {
        "episode_id": "episode-1",
        "reset": True,
    }
    assert adapter.reset("session-b", "episode-2", "task") == {
        "episode_id": "episode-2",
        "reset": True,
    }


def test_xiaomi_metadata_survives_removal_of_training_files():
    from types import SimpleNamespace

    from so101_sim_robot.providers.xiaomi.worker import _training_data
    contract = {
        "schema": "xr0-so101-sim-training-v1", "robot_type": "sim_so101",
        "joint_unit": "radian", "gripper_unit": "radian", "coordinate_frame": "robot_base",
        "control_hz": 30,
        "datasets": [{"name": "desk01", "robot_type": "sim_so101", "weight": 1.0}],
    }
    cfg = SimpleNamespace(data=SimpleNamespace(params=SimpleNamespace(train_datasets={
        "train_path": ["/nonexistent/training/json"], "training_contract": contract, "control_hz": 30,
    })))
    assert _training_data(cfg, "pbench_v1")["data_mix"] == "desk01"
    cfg.data.params.train_datasets["control_hz"] = 25
    with pytest.raises(ValueError, match="disagree"):
        _training_data(cfg, "pbench_v1")
    del cfg.data.params.train_datasets["control_hz"]
    with pytest.raises(ValueError, match="control_hz"):
        _training_data(cfg, "pbench_v1")
    cfg.data.params.train_datasets["control_hz"] = 30
    contract["joint_unit"] = "normalized_-100_100"
    with pytest.raises(ValueError, match="radians"):
        _training_data(cfg, "pbench_v1")


def test_xiaomi_rejects_legacy_config_without_explicit_contract():
    from types import SimpleNamespace

    from so101_sim_robot.providers.xiaomi.worker import _training_data
    cfg = SimpleNamespace(data=SimpleNamespace(params=SimpleNamespace(train_datasets={})))
    with pytest.raises(ValueError, match="training_contract"):
        _training_data(cfg, "pbench_v1")
