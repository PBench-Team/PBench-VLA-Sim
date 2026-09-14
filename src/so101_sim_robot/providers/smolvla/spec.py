"""SmolVLA checkpoint validation and Worker launch."""

from __future__ import annotations

import json
from pathlib import Path

from so101_sim_robot.providers.api import ProviderDescriptor, WorkerLaunch
from so101_sim_robot.providers.common import (
    offline_env,
    validate_base_config,
    validate_control_hz,
)

CHECKPOINT_FILES = ("config.json", "model.safetensors", "train_config.json")
CAMERA_FEATURES = {
    "observation.images.wrist",
    "observation.images.left_rear",
    "observation.images.right_rear",
}
CONTROL_DIMS = {"joint": 6, "eef": 7}
FEATURE_MAPPINGS = {
    "joint": {
        "observation.pos_state": "observation.state",
        "pos_action": "action",
    },
    "eef": {
        "observation.eef_state": "observation.state",
        "eef_action": "action",
    },
}


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid SmolVLA JSON file: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"SmolVLA JSON file must contain an object: {path}")
    return value


def _resolve_pretrained_model(checkpoint: Path) -> Path:
    path = checkpoint.expanduser().resolve()
    if path.is_dir() and path.name != "pretrained_model":
        candidate = path / "pretrained_model"
        if candidate.is_dir():
            path = candidate.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"SmolVLA checkpoint directory does not exist: {path}")
    return path


def _shape(feature: object) -> list[int] | None:
    return feature.get("shape") if isinstance(feature, dict) else None


def _validate_control_contract(config: dict) -> str:
    if config.get("type") != "smolvla":
        raise ValueError("SmolVLA config.type must be smolvla")
    contract = config.get("dataset_control_contract")
    if not isinstance(contract, dict):
        raise ValueError("SmolVLA config is missing dataset_control_contract")
    if contract.get("robot_type") != "sim_so101":
        raise ValueError("SmolVLA checkpoint must target robot_type=sim_so101")
    validate_control_hz(
        contract.get("fps"), context="SmolVLA simulation checkpoint fps"
    )
    mode = contract.get("control_mode")
    if mode not in CONTROL_DIMS:
        raise ValueError("SmolVLA control_mode must be joint or eef")
    dim = CONTROL_DIMS[mode]
    if contract.get("semantic_space") != "sim_radian_unwrapped":
        raise ValueError("SmolVLA checkpoint must use sim_radian_unwrapped")
    if contract.get("state_shape") != [dim] or contract.get("action_shape") != [dim]:
        raise ValueError(f"SmolVLA {mode} checkpoint state/action must both be [{dim}]")
    if contract.get("feature_mapping") != FEATURE_MAPPINGS[mode]:
        raise ValueError(f"SmolVLA {mode} feature_mapping does not match the SO101 contract")

    inputs = config.get("input_features")
    outputs = config.get("output_features")
    if not isinstance(inputs, dict) or set(inputs) != CAMERA_FEATURES | {"observation.state"}:
        raise ValueError("SmolVLA checkpoint must declare the three SO101 cameras and state")
    if any(_shape(inputs[name]) != [3, 480, 640] for name in CAMERA_FEATURES):
        raise ValueError("SmolVLA SO101 camera features must have shape [3, 480, 640]")
    if _shape(inputs["observation.state"]) != [dim]:
        raise ValueError(f"SmolVLA observation.state must have shape [{dim}]")
    if not isinstance(outputs, dict) or set(outputs) != {"action"}:
        raise ValueError("SmolVLA checkpoint must declare only the action output")
    if _shape(outputs["action"]) != [dim]:
        raise ValueError(f"SmolVLA action must have shape [{dim}]")
    if config.get("chunk_size") != 50 or config.get("n_action_steps") != 50:
        raise ValueError("SmolVLA simulation checkpoint must use a 50-step action chunk")
    if config.get("max_action_dim") != 32:
        raise ValueError("SmolVLA simulation checkpoint max_action_dim must be 32")
    return mode


class SmolVLAPlugin:
    descriptor = ProviderDescriptor(id="smolvla", label="SmolVLA", gpu_counts=(1,))

    def validate_config(self, raw: dict) -> dict:
        config = validate_base_config(
            raw,
            self.descriptor.id,
            {"training_task", "use_amp"},
        )
        options = config["options"]
        training_task = options.get("training_task", "desk01_v2")
        if not isinstance(training_task, str) or not training_task.strip():
            raise ValueError("smolvla.options.training_task must be non-empty")
        if "use_amp" in options and not isinstance(options["use_amp"], bool):
            raise ValueError("smolvla.options.use_amp must be a boolean")
        options["training_task"] = training_task.strip()
        options["use_amp"] = options.get("use_amp", True)
        return config

    def validate_checkpoint(self, config: dict, checkpoint: Path) -> Path:
        path = _resolve_pretrained_model(checkpoint)
        roots = [Path(value).resolve() for value in config["checkpoint_roots"]]
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError(f"checkpoint is outside configured roots: {path}")
        for name in CHECKPOINT_FILES:
            marker = path / name
            if not marker.is_file():
                raise FileNotFoundError(f"SmolVLA checkpoint file is missing: {marker}")
        model_config = _read_json(path / "config.json")
        mode = _validate_control_contract(model_config)
        train_config = _read_json(path / "train_config.json")
        train_policy = train_config.get("policy")
        if not isinstance(train_policy, dict):
            raise ValueError("SmolVLA train_config.policy must be an object")
        if _validate_control_contract(train_policy) != mode:
            raise ValueError("SmolVLA checkpoint and train config control modes differ")
        if (
            train_policy["dataset_control_contract"]["fps"]
            != model_config["dataset_control_contract"]["fps"]
        ):
            raise ValueError("SmolVLA checkpoint and train config fps differ")
        return path

    def build_worker_launch(
        self,
        config: dict,
        checkpoint: Path,
        gpus: tuple[int, ...],
    ) -> WorkerLaunch:
        if len(gpus) not in self.descriptor.gpu_counts:
            raise ValueError(f"SmolVLA requires one model GPU, got {len(gpus)}")
        options = config["options"]
        argv = [
            config["python"],
            "-m",
            "so101_sim_robot.providers.smolvla.worker",
            "--model-path",
            str(checkpoint),
            "--training-task",
            options["training_task"],
        ]
        if options["use_amp"]:
            argv.append("--use-amp")
        env = offline_env(gpus)
        env["PYTHONUNBUFFERED"] = "1"
        return WorkerLaunch(
            argv=tuple(argv),
            cwd=config["project_root"],
            env=env,
            startup_timeout=float(config["startup_timeout"]),
        )


PLUGIN = SmolVLAPlugin()


__all__ = ["PLUGIN", "SmolVLAPlugin", "_validate_control_contract"]
