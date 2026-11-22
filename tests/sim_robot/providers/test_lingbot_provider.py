from __future__ import annotations

import hashlib
import io
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from so101_sim_robot.providers.lingbot_common import read_contract
from so101_sim_robot.providers.lingbot_worker import LingBotWorkerAdapter


def checkpoint(tmp_path, generation="v2"):
    model = tmp_path / "checkpoints" / "global_step_20" / "hf_ckpt"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"weights")
    data = {
        "schema": "so101-lingbot-sim-v1",
        "generation": generation,
        "robot_type": "sim_so101",
        "fps": 30,
        "units": "radian",
        "action_key": "pos_action",
        "state_key": "observation.pos_state",
        "robot_profile": "so101_train",
        "chunk_size": 50,
    }
    for name in ("norm_stats", "robot_config"):
        file = tmp_path / name
        file.write_text("{}")
        data[name] = str(file)
        data[name + "_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    (tmp_path / "so101_sim_contract.json").write_text(json.dumps(data))
    return model, data


def test_sim_contract_rejects_real_units_and_changed_statistics(tmp_path):
    model, data = checkpoint(tmp_path)
    assert read_contract(model, "v2")["fps"] == 30
    with pytest.raises(ValueError, match="mismatch"):
        read_contract(model, "v1")
    Path = type(tmp_path)
    Path(data["norm_stats"]).write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        read_contract(model, "v2")


def test_worker_preserves_radians_and_full_chunk_without_session_cache():
    adapter = LingBotWorkerAdapter("/tmp/model", "/tmp/qwen", "v2")
    adapter.contract = {"robot_profile": "so101_train"}
    resets = []
    observed = []

    def infer(batch):
        observed.append(batch)
        return {"pos_action": np.tile(batch["observation.pos_state"], (50, 1))}

    adapter.policy = SimpleNamespace(reset=resets.append, infer=infer)
    adapter.torch = SimpleNamespace(
        random=SimpleNamespace(fork_rng=nullcontext),
        inference_mode=nullcontext,
        manual_seed=lambda seed: None,
    )
    stream = io.BytesIO()
    Image.new("RGB", (640, 480)).save(stream, format="PNG")
    observation = {
        "states": {"joint_position": [0.1, -0.2, 0.3, -0.4, 0.5, 0.6]},
        "images": {r: stream.getvalue() for r in ("wrist", "left_rear", "right_rear")},
        "prompt": "pick the red block",
        "inference_seed": 42,
    }
    result = adapter.infer("a", observation)
    assert result["actions"].shape == (50, 6)
    np.testing.assert_allclose(
        result["actions"][0], observation["states"]["joint_position"]
    )
    adapter.infer("b", observation)
    assert len(resets) == 2
    assert observed[0]["observation.images.wrist"].shape == (480, 640, 3)
    observation["states"]["joint_position"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        adapter.infer("a", observation)


@pytest.mark.parametrize("generation", ["v1", "v2"])
def test_plugin_accepts_only_matching_training_assets(tmp_path, generation):
    import sys

    import yaml
    from so101_sim_robot.providers.lingbot_common import LingBotPlugin

    model, data = checkpoint(tmp_path, generation)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen2_5_vl" if generation == "v1" else "qwen3_vl"})
    )
    plugin = LingBotPlugin(generation)
    training_path = (
        model / "lingbotvla_cli.yaml"
        if generation == "v1"
        else tmp_path / "lingbotvla_cli.yaml"
    )
    trained = {
        "data": {
            "data_name": "so101_train" if generation == "v1" else "multi",
            "norm_stats_file": data["norm_stats"],
            "robot_config_root": str(tmp_path),
        }
    }
    training_path.write_text(yaml.safe_dump(trained))
    config = plugin.validate_config(
        {
            "project_root": str(tmp_path),
            "python": sys.executable,
            "checkpoint_roots": [str(tmp_path)],
            "options": {"base_model_path": str(tmp_path)},
        }
    )
    assert plugin.validate_checkpoint(config, model) == model
    launch = plugin.build_worker_launch(config, model, (3,))
    assert launch.env["CUDA_VISIBLE_DEVICES"] == "3"
    assert plugin.descriptor.id in launch.argv[2]
    trained["data"]["norm_stats_file"] = "/tmp/other_stats.json"
    training_path.write_text(yaml.safe_dump(trained))
    with pytest.raises(ValueError, match="normalization differs"):
        plugin.validate_checkpoint(config, model)


def test_checkpoint_rejects_missing_shard(tmp_path):
    model, _ = checkpoint(tmp_path)
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "missing.safetensors"}})
    )
    with pytest.raises(ValueError, match="missing weight shards"):
        read_contract(model, "v2")


@pytest.mark.parametrize("generation", ["v1", "v2"])
def test_worker_load_declares_simulation_handshake(monkeypatch, tmp_path, generation):
    import sys
    from types import ModuleType

    from so101_sim_robot.protocol.contracts import validate_handshake

    model, data = checkpoint(tmp_path, generation)
    data["training_data"] = {
        "task": "so101_train",
        "data_mix": "so101_train",
        "datasets": [{"name": "desk01", "weight": 1.0, "robot_type": "sim_so101"}],
    }
    (tmp_path / "so101_sim_contract.json").write_text(json.dumps(data))

    class Policy:
        def __init__(self, **kwargs):
            self.config = SimpleNamespace(chunk_size=50)
            self.data_config = SimpleNamespace()

        def reset(self, profile):
            assert profile == "so101_train"

    module = ModuleType("fake_lingbot_policy")
    if generation == "v1":
        module.LingbotVLAServer = Policy
        name = "deploy.lingbot_vla_policy"
    else:
        module.LingbotVLAv2Server = Policy
        name = "deploy.lingbot_vla_v2_policy"
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    adapter = LingBotWorkerAdapter(model, tmp_path, generation)
    adapter.load()
    handshake = validate_handshake(adapter.metadata)
    assert handshake["control_hz"] == 30
    assert handshake["action_spec"]["units"] == "mujoco_radians"
    assert handshake["capabilities"]["multiplex_sessions"] is True
