from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from so101_sim_robot.providers.smolvla.spec import SmolVLAPlugin
from so101_sim_robot.providers.smolvla.worker import _seeded_noise, _training_data


def _policy_config(mode: str = "eef") -> dict:
    dim = 7 if mode == "eef" else 6
    mapping = (
        {
            "observation.eef_state": "observation.state",
            "eef_action": "action",
        }
        if mode == "eef"
        else {
            "observation.pos_state": "observation.state",
            "pos_action": "action",
        }
    )
    return {
        "type": "smolvla",
        "input_features": {
            f"observation.images.{role}": {
                "type": "VISUAL",
                "shape": [3, 480, 640],
            }
            for role in ("wrist", "left_rear", "right_rear")
        }
        | {"observation.state": {"type": "STATE", "shape": [dim]}},
        "output_features": {"action": {"type": "ACTION", "shape": [dim]}},
        "chunk_size": 50,
        "n_action_steps": 50,
        "max_action_dim": 32,
        "dataset_control_contract": {
            "robot_type": "sim_so101",
            "fps": 25,
            "control_mode": mode,
            "semantic_space": "sim_radian_unwrapped",
            "state_shape": [dim],
            "action_shape": [dim],
            "feature_mapping": mapping,
            "kinematics": None,
        },
    }


def _checkpoint(root: Path, mode: str = "eef") -> Path:
    checkpoint = root / "run/output/checkpoints/020000/pretrained_model"
    checkpoint.mkdir(parents=True)
    policy = _policy_config(mode)
    (checkpoint / "config.json").write_text(json.dumps(policy), encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    (checkpoint / "train_config.json").write_text(
        json.dumps(
            {
                "policy": policy,
                "dataset": {"root": ["/datasets/d1", "/datasets/d2"]},
                "steps": 20000,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint


def _raw_config(root: Path) -> dict:
    return {
        "project_root": str(root),
        "python": sys.executable,
        "checkpoint_roots": [str(root)],
        "startup_timeout": 1200,
        "options": {"training_task": "desk01_v2", "use_amp": True},
    }


@pytest.mark.parametrize("mode", ["joint", "eef"])
def test_smolvla_checkpoint_auto_detects_joint_and_eef(tmp_path: Path, mode: str) -> None:
    checkpoint = _checkpoint(tmp_path, mode)
    plugin = SmolVLAPlugin()
    config = plugin.validate_config(_raw_config(tmp_path))
    assert plugin.validate_checkpoint(config, checkpoint) == checkpoint.resolve()
    assert plugin.validate_checkpoint(config, checkpoint.parent) == checkpoint.resolve()
    last = checkpoint.parents[1] / "last"
    last.symlink_to(checkpoint.parent.name)
    assert plugin.validate_checkpoint(config, last) == checkpoint.resolve()
    launch = plugin.build_worker_launch(config, checkpoint, (7,))
    assert launch.env["CUDA_VISIBLE_DEVICES"] == "7"
    assert launch.argv[-1] == "--use-amp"


def test_smolvla_checkpoint_accepts_50_hz_contract(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    for name in ("config.json", "train_config.json"):
        path = checkpoint / name
        value = json.loads(path.read_text(encoding="utf-8"))
        policy = value if name == "config.json" else value["policy"]
        policy["dataset_control_contract"]["fps"] = 50
        path.write_text(json.dumps(value), encoding="utf-8")
    plugin = SmolVLAPlugin()
    config = plugin.validate_config(_raw_config(tmp_path))
    assert plugin.validate_checkpoint(config, checkpoint) == checkpoint.resolve()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("dataset_control_contract", "robot_type"), "so101"),
        (("dataset_control_contract", "fps"), 30),
        (("dataset_control_contract", "action_shape"), [6]),
        (("output_features", "action", "shape"), [6]),
    ],
)
def test_smolvla_rejects_non_sim_or_wrong_shape_contract(
    tmp_path: Path,
    path: tuple[str, ...],
    value,
) -> None:
    checkpoint = _checkpoint(tmp_path)
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cursor = config
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    config_path.write_text(json.dumps(config), encoding="utf-8")
    plugin = SmolVLAPlugin()
    deployment = plugin.validate_config(_raw_config(tmp_path))
    with pytest.raises(ValueError):
        plugin.validate_checkpoint(deployment, checkpoint)


def test_smolvla_rejects_missing_checkpoint_file(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    (checkpoint / "model.safetensors").unlink()
    plugin = SmolVLAPlugin()
    config = plugin.validate_config(_raw_config(tmp_path))
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        plugin.validate_checkpoint(config, checkpoint)


def test_training_data_uses_directory_names_and_frame_weights(tmp_path: Path) -> None:
    roots = [tmp_path / "dataset_d1", tmp_path / "dataset_d2"]
    for root, frames in zip(roots, (100, 300), strict=True):
        info = root / "meta/info.json"
        info.parent.mkdir(parents=True)
        info.write_text(json.dumps({"total_frames": frames}), encoding="utf-8")
    value = _training_data(
        {"job_name": "desk01_mix", "dataset": {"root": [str(path) for path in roots]}},
        "desk01_v2",
    )
    assert [item["name"] for item in value["datasets"]] == ["dataset_d1", "dataset_d2"]
    assert [item["weight"] for item in value["datasets"]] == pytest.approx([0.25, 0.75])


def test_request_local_noise_is_seed_deterministic() -> None:
    torch = pytest.importorskip("torch")
    first = _seeded_noise(torch, 17, torch.device("cpu")).numpy()
    repeated = _seeded_noise(torch, 17, torch.device("cpu")).numpy()
    different = _seeded_noise(torch, 18, torch.device("cpu")).numpy()
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, different)
