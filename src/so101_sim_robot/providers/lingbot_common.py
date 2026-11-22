"""Simulation checkpoint contracts shared by the two LingBot providers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from so101_sim_robot.providers.api import ProviderDescriptor, WorkerLaunch
from so101_sim_robot.providers.common import offline_env, validate_base_config


def read_contract(checkpoint: Path, generation: str) -> dict:
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_dir() or not (checkpoint / "config.json").is_file():
        raise ValueError("LingBot requires an exported HF checkpoint with config.json")
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(not (checkpoint / name).is_file() for name in shards):
            raise ValueError("LingBot checkpoint has missing weight shards")
    if not list(checkpoint.glob("*.safetensors")):
        raise ValueError("LingBot HF checkpoint has no safetensors weights")
    candidates = [checkpoint, *list(checkpoint.parents)[:3]]
    contract_path = next(
        (
            p / "so101_sim_contract.json"
            for p in candidates
            if (p / "so101_sim_contract.json").is_file()
        ),
        None,
    )
    if contract_path is None:
        raise ValueError(
            "Missing so101_sim_contract.json; real/legacy checkpoints are not simulation checkpoints"
        )
    data = json.loads(contract_path.read_text())
    expected = {
        "schema": "so101-lingbot-sim-v1",
        "generation": generation,
        "robot_type": "sim_so101",
        "fps": 30,
        "units": "radian",
        "action_key": "pos_action",
        "state_key": "observation.pos_state",
    }
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("LingBot simulation contract mismatch")
    if data.get("robot_profile") != "so101_train" or data.get("chunk_size") != 50:
        raise ValueError("LingBot requires the so101_train profile and chunk_size=50")
    for key in ("norm_stats", "robot_config"):
        path = Path(data[key])
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != data[key + "_sha256"]
        ):
            raise ValueError(f"LingBot {key} changed since data preparation")
    return data


class LingBotPlugin:
    def __init__(self, generation):
        self.generation = generation
        self.descriptor = ProviderDescriptor(
            id="lingbot_vla" if generation == "v1" else "lingbot_vla_v2",
            label="LingBot-VLA " + generation,
            gpu_counts=(1,),
        )

    def validate_config(self, raw):
        config = validate_base_config(
            raw, self.descriptor.id, {"base_model_path", "use_compile"}
        )
        options = config["options"]
        path = Path(str(options.get("base_model_path", ""))).expanduser()
        if not str(options.get("base_model_path", "")) or not path.is_dir():
            raise ValueError(
                "LingBot base_model_path must be a local Qwen model directory"
            )
        base_config = path / "config.json"
        expected_type = "qwen2_5_vl" if self.generation == "v1" else "qwen3_vl"
        if (
            not base_config.is_file()
            or json.loads(base_config.read_text()).get("model_type") != expected_type
        ):
            raise ValueError(
                f"LingBot base_model_path must contain a {expected_type} config"
            )
        options["base_model_path"] = str(path.resolve())
        if not isinstance(options.get("use_compile", False), bool):
            raise TypeError("use_compile must be boolean")
        options.setdefault("use_compile", False)
        return config

    def validate_checkpoint(self, config, checkpoint):
        path = checkpoint.expanduser().resolve()
        if not any(
            path.is_relative_to(Path(root).resolve())
            for root in config["checkpoint_roots"]
        ):
            raise ValueError("checkpoint is outside configured roots")
        contract = read_contract(path, self.generation)
        training_config = (
            path / "lingbotvla_cli.yaml"
            if self.generation == "v1"
            else path.parent.parent.parent / "lingbotvla_cli.yaml"
        )
        if not training_config.is_file():
            raise ValueError(f"Missing training config: {training_config}")
        trained = yaml.safe_load(training_config.read_text())
        data = trained["data"]
        if (
            Path(data["norm_stats_file"]).resolve()
            != Path(contract["norm_stats"]).resolve()
        ):
            raise ValueError(
                "Training config normalization differs from simulation contract"
            )
        if (
            Path(data["robot_config_root"]).resolve()
            != Path(contract["robot_config"]).parent.resolve()
        ):
            raise ValueError(
                "Training config robot mapping differs from simulation contract"
            )
        if data["data_name"] != ("so101_train" if self.generation == "v1" else "multi"):
            raise ValueError("Training config is not a so101_train simulation recipe")
        return path

    def build_worker_launch(self, config, checkpoint, gpus):
        if len(gpus) != 1:
            raise ValueError("LingBot requires exactly one GPU")
        argv = [
            config["python"],
            "-m",
            f"so101_sim_robot.providers.{self.descriptor.id}.worker",
            "--model-path",
            str(checkpoint),
            "--base-model-path",
            config["options"]["base_model_path"],
        ]
        if config["options"]["use_compile"]:
            argv.append("--use-compile")
        return WorkerLaunch(
            tuple(argv),
            config["project_root"],
            offline_env(gpus),
            float(config["startup_timeout"]),
        )
