"""OpenPI adapter for SO101 MuJoCo-radian simulation checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from so101_sim_robot.providers.common import validate_control_hz
from so101_sim_robot.runtime.worker import run_worker

CAMERA_ROLES = ("wrist", "left_rear", "right_rear")
IMAGE_SIZE = 224
ACTION_DIM = 6
ADAPTER_VERSION = "openpi-sim-so101-radian-v2"
BATCH_ADAPTER_VERSIONS = {
    2: "openpi-sim-so101-radian-batch2-v2",
    4: "openpi-sim-so101-radian-batch4-v2",
}
TASK_BY_CONFIG = {
    "pi0_so101_train_joint_full": "pbench_v1",
    "pi05_so101_train_joint_full": "pbench_v1",
    "pi0_sim_so101_desk01": "desk01",
    "pi0_sim_so101_desk01_v2": "desk01",
    "pi0_sim_so101_tic_tac_toe_full": "tic_tac_toe",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_assets(model_path: str | Path) -> Path:
    model = Path(model_path).expanduser().resolve()
    if not model.is_dir():
        raise FileNotFoundError(f"OpenPI checkpoint directory does not exist: {model}")
    for marker in (model / "_CHECKPOINT_METADATA", model / "params" / "_METADATA"):
        if not marker.is_file():
            raise FileNotFoundError(f"OpenPI checkpoint marker is missing: {marker}")
    if not any((model / "assets").glob("*/norm_stats.json")):
        raise FileNotFoundError(f"OpenPI checkpoint norm stats are missing: {model / 'assets'}")
    data_home = Path(
        os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")
    ).expanduser().resolve()
    tokenizer = data_home / "big_vision" / "paligemma_tokenizer.model"
    if not tokenizer.is_file():
        raise FileNotFoundError(f"OpenPI tokenizer is missing: {tokenizer}")
    return model


def _decode_image(value: bytes, role: str) -> np.ndarray:
    with Image.open(io.BytesIO(value)) as image:
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(
            f"{role} image must be [{IMAGE_SIZE}, {IMAGE_SIZE}, 3], got {array.shape}"
        )
    return array


def _transform_names(group, direction: str) -> list[str]:
    return [type(value).__name__ for value in getattr(group, direction, ())]


def _seeded_noise(seed: int, action_horizon: int, model_action_dim: int) -> np.ndarray:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("OpenPI inference_seed must be a non-negative integer")
    import jax
    import jax.numpy as jnp

    key = jax.random.key(seed)
    return np.asarray(
        jax.random.normal(
            key,
            (int(action_horizon), int(model_action_dim)),
            dtype=jnp.float32,
        )
    )


def _model_observation(
    images: dict[str, np.ndarray],
    state: np.ndarray,
    prompt: str,
) -> dict:
    return {
        "observation.images.left_rear": images["left_rear"],
        "observation.images.wrist": images["wrist"],
        "observation.images.right_rear": images["right_rear"],
        "observation.pos_state": state.copy(),
        "prompt": prompt,
    }


def _validate_dataset_names(values) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError("OpenPI simulation config repo_ids must be a non-empty sequence")
    names = list(values or ())
    if (
        not names
        or any(
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            for name in names
        )
        or len(names) != len(set(names))
    ):
        raise ValueError("OpenPI simulation config repo_ids are invalid or duplicated")
    return names


class OpenPIWorkerAdapter:
    def __init__(self, model_path, config_name):
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.config_name = str(config_name)
        try:
            self.inference_batch_size = int(
                os.environ.get("SO101_SIM_INFERENCE_BATCH_SIZE", "1")
            )
        except ValueError as error:
            raise ValueError("OpenPI inference batch size must be an integer") from error
        if self.inference_batch_size not in {1, 2, 4}:
            raise ValueError("OpenPI inference batch size must be 1, 2, or 4")
        self.policy = None
        self.model_module = None
        self.metadata = {}
        self.chunk_size = 0
        self.model_action_dim = 0

    def load(self):
        from openpi.models import model as model_module
        from openpi.policies import policy_config
        from openpi.policies import so101_policy as so101_policy_module
        from openpi.training import config as config_module

        model_path = _validate_assets(self.model_path)
        if len(model_path.parents) < 2 or model_path.parents[1].name != self.config_name:
            raise ValueError("OpenPI checkpoint path does not match the requested TrainConfig")
        train_config = config_module.get_config(self.config_name)
        if str(getattr(train_config, "name", "")) != self.config_name:
            raise ValueError("OpenPI TrainConfig name does not match the checkpoint config")
        model_type = train_config.model.model_type
        if model_type not in {model_module.ModelType.PI0, model_module.ModelType.PI05}:
            raise ValueError(f"unsupported OpenPI model type for SO101 simulation: {model_type}")
        if getattr(train_config.data, "sim_units", False) is not True:
            raise ValueError("OpenPI SO101 simulation config must declare sim_units=True")
        repo_id = str(getattr(train_config.data, "repo_id", "") or "").strip()
        if not repo_id:
            raise ValueError("OpenPI simulation config repo_id must be non-empty")
        configured_repo_ids = getattr(train_config.data, "repo_ids", ())
        repo_ids = _validate_dataset_names(configured_repo_ids or (repo_id,))
        control_hz = validate_control_hz(
            getattr(
                train_config.data,
                "control_hz",
                getattr(
                    train_config.data,
                    "dataset_fps",
                    getattr(train_config.data, "fps", 25),
                ),
            ),
            context="OpenPI simulation TrainConfig control_hz",
        )
        try:
            task = TASK_BY_CONFIG[self.config_name]
        except KeyError as error:
            raise ValueError(
                f"OpenPI simulation config {self.config_name!r} has no task mapping"
            ) from error

        data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
        input_names = _transform_names(data_config.data_transforms, "inputs")
        output_names = _transform_names(data_config.data_transforms, "outputs")
        required_inputs = {"SimSO101Inputs", "DeltaActions"}
        required_outputs = {"AbsoluteActions", "SimSO101Outputs"}
        if not required_inputs.issubset(input_names) or not required_outputs.issubset(
            output_names
        ):
            raise ValueError(
                f"OpenPI config {self.config_name} is not a MuJoCo-radian SO101 config: "
                f"inputs={input_names}, outputs={output_names}"
            )

        self.chunk_size = int(train_config.model.action_horizon)
        self.model_action_dim = int(train_config.model.action_dim)
        if self.chunk_size <= 0 or self.model_action_dim < ACTION_DIM:
            raise ValueError("OpenPI action horizon/dimension is incompatible with SO101")
        self.policy = policy_config.create_trained_policy(train_config, model_path)
        self.model_module = model_module
        if self.inference_batch_size > 1:
            required_policy_attributes = (
                "_input_transform",
                "_output_transform",
                "_sample_actions",
                "_sample_kwargs",
                "_is_pytorch_model",
                "_rng",
            )
            missing = [
                name
                for name in required_policy_attributes
                if not hasattr(self.policy, name)
            ]
            if missing:
                raise RuntimeError(
                    "OpenPI Policy is incompatible with deterministic batching; "
                    f"missing internal attributes: {missing}"
                )
            if self.policy._is_pytorch_model:
                raise RuntimeError(
                    "OpenPI deterministic batching is currently certified only for JAX "
                    "checkpoints"
                )
        print("OPENPI_PROVIDER_LOAD", flush=True)

        config_source = Path(config_module.__file__).resolve()
        policy_source = Path(so101_policy_module.__file__).resolve()
        self.metadata = {
            "protocol_version": "so101-sim-policy-v1",
            "provider_id": "openpi",
            "adapter_version": (
                ADAPTER_VERSION
                if self.inference_batch_size == 1
                else BATCH_ADAPTER_VERSIONS[self.inference_batch_size]
            ),
            "model_path": str(model_path),
            "robot_type": "so101",
            "observation_spec": {
                "images": [
                    {
                        "role": role,
                        "target_size": [IMAGE_SIZE, IMAGE_SIZE],
                        "geometry": "letterbox",
                        "color_space": "RGB",
                        "encoding": {"format": "png"},
                    }
                    for role in CAMERA_ROLES
                ],
                "states": ["joint_position"],
                "prompt": True,
            },
            "action_spec": {
                "representation": "joint_position",
                "kind": "absolute",
                "dim": ACTION_DIM,
                "units": "mujoco_radians",
            },
            "chunk_size": self.chunk_size,
            "control_hz": control_hz,
            "capabilities": {
                "reset": True,
                "inference_seed": True,
                "multiplex_sessions": True,
            },
            "training_data": {
                "task": task,
                "data_mix": repo_id,
                "datasets": [
                    {"name": name, "weight": 1.0, "robot_type": "sim_so101"}
                    for name in repo_ids
                ],
            },
            "model_metadata": {
                "model_type": model_type.value,
                "config_name": self.config_name,
                "sim_units": True,
                "model_action_dim": self.model_action_dim,
                "input_transforms": input_names,
                "output_transforms": output_names,
                "training_config_source": str(config_source),
                "training_config_sha256": _sha256(config_source),
                "so101_policy_source": str(policy_source),
                "so101_policy_sha256": _sha256(policy_source),
            },
        }
        if self.inference_batch_size > 1:
            self.metadata["batching"] = {
                "mode": "fixed_padded",
                "batch_size": self.inference_batch_size,
                "padding": "repeat_last",
            }

    def warmup(self):
        image = Image.fromarray(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        payload = stream.getvalue()
        observation = {
            "images": {role: payload for role in CAMERA_ROLES},
            "states": {"joint_position": np.zeros(ACTION_DIM, dtype=np.float32)},
            "prompt": "pick up the object",
        }
        timings = []
        for seed in range(3):
            if self.inference_batch_size == 1:
                observation["inference_seed"] = seed
                result = self.infer("warmup", observation)
            else:
                requests = []
                for index in range(self.inference_batch_size):
                    item = dict(observation)
                    item["inference_seed"] = seed * self.inference_batch_size + index
                    requests.append((f"warmup-{index}", item))
                result = self.infer_batch(requests)[0]
            timings.append(result["timing"]["model_inference_ms"])
        self.reset("warmup", "warmup", observation["prompt"])
        print("OPENPI_PROVIDER_WARMUP", flush=True)
        return {"model_inference_ms": timings}

    def reset(self, session_id, episode_id, prompt):
        if self.policy is None:
            raise RuntimeError("OpenPI adapter is not loaded")
        return {
            "session_id": str(session_id),
            "episode_id": str(episode_id),
            "config_name": self.config_name,
            "reset": True,
        }

    def infer(self, session_id, observation):
        if self.policy is None:
            raise RuntimeError("OpenPI adapter is not loaded")
        if self.inference_batch_size > 1:
            return self.infer_batch([(session_id, observation)])[0]
        prepared = self._prepare_request(observation)
        started = time.perf_counter()
        output = self.policy.infer(
            prepared["model_observation"],
            noise=prepared["noise"],
        )
        model_ms = (time.perf_counter() - started) * 1000.0
        return self._result(session_id, prepared, output, model_ms)

    def _prepare_request(self, observation):
        images = observation.get("images")
        if not isinstance(images, dict) or list(images) != list(CAMERA_ROLES):
            raise ValueError(f"images must be ordered as {list(CAMERA_ROLES)}")
        state = np.asarray(
            (observation.get("states") or {}).get("joint_position"),
            dtype=np.float32,
        ).reshape(-1)
        if state.shape != (ACTION_DIM,) or not np.isfinite(state).all():
            raise ValueError(f"state must be finite [{ACTION_DIM}], got {state.shape}")
        prompt = str(observation.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        inference_seed = observation.get("inference_seed")
        decoded = {role: _decode_image(images[role], role) for role in CAMERA_ROLES}
        noise = _seeded_noise(inference_seed, self.chunk_size, self.model_action_dim)
        return {
            "decoded": decoded,
            "state": state,
            "prompt": prompt,
            "inference_seed": inference_seed,
            "noise": noise,
            "model_observation": _model_observation(decoded, state, prompt),
        }

    def _result(self, session_id, prepared, output, model_ms, *, policy_ms=None):
        actions = np.asarray(output.get("actions"), dtype=np.float32)
        expected = (self.chunk_size, ACTION_DIM)
        if actions.shape != expected:
            raise ValueError(f"OpenPI returned {actions.shape}, expected {expected}")
        if not np.isfinite(actions).all():
            raise ValueError("OpenPI returned NaN or Inf actions")
        diagnostics = {
            "session_id": str(session_id),
            "config_name": self.config_name,
            "model_type": self.metadata["model_metadata"]["model_type"],
            "inference_seed": prepared["inference_seed"],
            "input_image_shapes": {
                role: list(prepared["decoded"][role].shape) for role in CAMERA_ROLES
            },
            "action_min": actions.min(axis=0).astype(float).tolist(),
            "action_max": actions.max(axis=0).astype(float).tolist(),
        }
        policy_timing = output.get("policy_timing")
        if isinstance(policy_timing, dict) and policy_timing.get("infer_ms") is not None:
            diagnostics["policy_infer_ms"] = float(policy_timing["infer_ms"])
        elif policy_ms is not None:
            diagnostics["policy_infer_ms"] = float(policy_ms)
        timing = {"model_inference_ms": model_ms}
        if self.inference_batch_size > 1:
            timing.update(
                {
                    "inference_batch_size_actual": 1,
                    "inference_batch_size_fixed": self.inference_batch_size,
                }
            )
        return {
            "actions": actions,
            "timing": timing,
            "diagnostics": diagnostics,
        }

    def infer_batch(self, requests):
        if self.policy is None or self.model_module is None:
            raise RuntimeError("OpenPI adapter is not loaded")
        if self.inference_batch_size == 1:
            raise ValueError("OpenPI B1 adapter does not accept infer_batch")
        if not 1 <= len(requests) <= self.inference_batch_size:
            raise ValueError(
                f"OpenPI batch must contain 1..{self.inference_batch_size} requests"
            )

        import jax
        import jax.numpy as jnp

        started = time.perf_counter()
        prepared = [self._prepare_request(observation) for _, observation in requests]
        transformed = [
            self.policy._input_transform(
                jax.tree.map(lambda value: value, item["model_observation"])
            )
            for item in prepared
        ]
        padded_inputs = list(transformed)
        padded_noises = [item["noise"] for item in prepared]
        while len(padded_inputs) < self.inference_batch_size:
            padded_inputs.append(padded_inputs[-1])
            padded_noises.append(padded_noises[-1])
        batched_inputs = jax.tree.map(
            lambda *values: jnp.asarray(np.stack(values, axis=0)),
            *padded_inputs,
        )
        noise = jnp.asarray(np.stack(padded_noises, axis=0))
        observation = self.model_module.Observation.from_dict(batched_inputs)
        sample_kwargs = dict(self.policy._sample_kwargs)
        sample_kwargs["noise"] = noise
        self.policy._rng, sample_rng = jax.random.split(self.policy._rng)
        policy_started = time.perf_counter()
        sampled_actions = np.asarray(
            self.policy._sample_actions(sample_rng, observation, **sample_kwargs)
        )
        policy_ms = (time.perf_counter() - policy_started) * 1000.0
        expected_batch_shape = (
            self.inference_batch_size,
            self.chunk_size,
            self.model_action_dim,
        )
        if sampled_actions.shape != expected_batch_shape:
            raise ValueError(
                f"OpenPI sampler returned {sampled_actions.shape}, "
                f"expected {expected_batch_shape}"
            )

        outputs = []
        for index in range(len(requests)):
            outputs.append(
                self.policy._output_transform(
                    {
                        "state": np.asarray(batched_inputs["state"][index]),
                        "actions": sampled_actions[index],
                    }
                )
            )
        model_ms = (time.perf_counter() - started) * 1000.0
        results = [
            self._result(
                requests[index][0],
                prepared[index],
                outputs[index],
                model_ms,
                policy_ms=policy_ms,
            )
            for index in range(len(requests))
        ]
        for result in results:
            result["timing"]["inference_batch_size_actual"] = len(requests)
        return results

    def close(self):
        self.policy = None
        self.model_module = None


def main():
    parser = argparse.ArgumentParser(description="OpenPI SO101 simulation Worker")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--config-name", required=True)
    args = parser.parse_args()
    run_worker(OpenPIWorkerAdapter(args.model_path, args.config_name))


if __name__ == "__main__":
    main()
