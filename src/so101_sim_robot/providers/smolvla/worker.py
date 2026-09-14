"""SmolVLA adapter for joint- and EEF-controlled SO101 simulation checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from so101_sim_robot.protocol.contracts import EEF_ACTION_SPEC
from so101_sim_robot.providers.smolvla.spec import (
    CAMERA_FEATURES,
    CONTROL_DIMS,
    _validate_control_contract,
)
from so101_sim_robot.runtime.worker import run_worker

CAMERA_ROLES = ("wrist", "left_rear", "right_rear")
IMAGE_SIZE = (480, 640)
CHUNK_SIZE = 50
MODEL_ACTION_DIM = 32


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"SmolVLA JSON file must contain an object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_roots(train_config: dict) -> list[Path]:
    dataset = train_config.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("SmolVLA train_config.dataset must be an object")
    values = dataset.get("root")
    if isinstance(values, (str, Path)):
        values = [values]
    if not isinstance(values, list) or not values:
        raise ValueError("SmolVLA train_config.dataset.root must be non-empty")
    roots = [Path(str(value)).expanduser().resolve() for value in values]
    if len({path.name for path in roots}) != len(roots):
        raise ValueError("SmolVLA training dataset directory names must be unique")
    return roots


def _training_data(train_config: dict, task: str) -> dict:
    roots = _dataset_roots(train_config)
    frames: list[int] = []
    for root in roots:
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"SmolVLA training dataset info is missing: {info_path}")
        info = _read_json(info_path)
        total_frames = info.get("total_frames")
        if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames <= 0:
            raise ValueError(f"invalid total_frames in {info_path}: {total_frames!r}")
        frames.append(total_frames)
    total = sum(frames)
    return {
        "task": task,
        "data_mix": str(train_config.get("job_name") or "+".join(path.name for path in roots)),
        "datasets": [
            {
                "name": root.name,
                "weight": count / total,
                "robot_type": "sim_so101",
            }
            for root, count in zip(roots, frames, strict=True)
        ],
    }


def _decode_image(value: bytes, role: str) -> np.ndarray:
    with Image.open(io.BytesIO(value)) as image:
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    expected = (*IMAGE_SIZE, 3)
    if array.shape != expected:
        raise ValueError(f"{role} image must be {expected}, got {array.shape}")
    return array


def _seeded_noise(torch, seed: int, device) -> object:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("SmolVLA inference_seed must be a non-negative integer")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(
        (1, CHUNK_SIZE, MODEL_ACTION_DIM),
        generator=generator,
        dtype=torch.float32,
    ).to(device=device)


class SmolVLAWorkerAdapter:
    def __init__(self, model_path, training_task="desk01_v2", use_amp=True):
        self.model_path = Path(model_path).expanduser().resolve()
        self.training_task = str(training_task)
        self.use_amp = bool(use_amp)
        self.policy = None
        self.torch = None
        self.device = None
        self.control_mode = ""
        self.action_dim = 0
        self.metadata: dict = {}

    def load(self):
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        for name in ("config.json", "model.safetensors", "train_config.json"):
            path = self.model_path / name
            if not path.is_file():
                raise FileNotFoundError(f"SmolVLA checkpoint file is missing: {path}")
        config_path = self.model_path / "config.json"
        train_config_path = self.model_path / "train_config.json"
        config = _read_json(config_path)
        train_config = _read_json(train_config_path)
        self.control_mode = _validate_control_contract(config)
        train_policy = train_config.get("policy")
        if not isinstance(train_policy, dict) or _validate_control_contract(train_policy) != self.control_mode:
            raise ValueError("SmolVLA checkpoint and train config control modes differ")
        self.action_dim = CONTROL_DIMS[self.control_mode]
        if set(config["input_features"]) != CAMERA_FEATURES | {"observation.state"}:
            raise ValueError("SmolVLA feature set changed after checkpoint validation")

        self.torch = torch
        self.device = torch.device("cuda")
        self.policy = SmolVLAPolicy.from_pretrained(
            self.model_path,
            local_files_only=True,
        )
        self.policy.to(self.device).eval()

        images = [
            {
                "role": role,
                "target_size": list(IMAGE_SIZE),
                "geometry": "resize",
                "color_space": "RGB",
                "encoding": {"format": "png"},
            }
            for role in CAMERA_ROLES
        ]
        if self.control_mode == "joint":
            protocol_version = "so101-sim-policy-v1"
            robot_type = "so101"
            state_name = "joint_position"
            action_spec = {
                "representation": "joint_position",
                "kind": "absolute",
                "dim": 6,
                "units": "mujoco_radians",
            }
        else:
            protocol_version = "so101-sim-policy-v2"
            robot_type = "sim_so101"
            state_name = "eef_pose"
            action_spec = dict(EEF_ACTION_SPEC)

        dataset_config = train_config.get("dataset") or {}
        self.metadata = {
            "protocol_version": protocol_version,
            "provider_id": "smolvla",
            "adapter_version": "smolvla-sim-so101-joint-eef-v1",
            "model_path": str(self.model_path),
            "robot_type": robot_type,
            "observation_spec": {
                "images": images,
                "states": [state_name],
                "prompt": True,
            },
            "action_spec": action_spec,
            "chunk_size": CHUNK_SIZE,
            "control_hz": int(config["dataset_control_contract"]["fps"]),
            "capabilities": {
                "reset": True,
                "inference_seed": True,
                "multiplex_sessions": True,
            },
            "training_data": _training_data(train_config, self.training_task),
            "model_metadata": {
                "control_contract": dict(config["dataset_control_contract"]),
                "dataset_repo_id": dataset_config.get("repo_id"),
                "dataset_roots": [str(path) for path in _dataset_roots(train_config)],
                "full_finetune": (
                    config.get("freeze_vision_encoder") is False
                    and config.get("train_expert_only") is False
                ),
                "training_steps": int(train_config.get("steps", 0)),
                "checkpoint_step": (
                    int(self.model_path.parent.name)
                    if self.model_path.parent.name.isdigit()
                    else None
                ),
                "batch_size": int(train_config.get("batch_size", 0)),
                "use_amp": self.use_amp,
                "amp_dtype": "bfloat16" if self.use_amp else None,
                "max_action_dim": int(config["max_action_dim"]),
                "config_sha256": _sha256(config_path),
                "train_config_sha256": _sha256(train_config_path),
            },
        }

    def _model_batch(self, images: dict[str, bytes], state: np.ndarray, prompt: str) -> dict:
        torch = self.torch
        if torch is None or self.device is None:
            raise RuntimeError("SmolVLA adapter is not loaded")
        batch = {
            f"observation.images.{role}": torch.from_numpy(
                _decode_image(images[role], role)
            )
            .permute(2, 0, 1)
            .to(device=self.device, dtype=torch.float32)
            .div_(255.0)
            .unsqueeze(0)
            for role in CAMERA_ROLES
        }
        batch["observation.state"] = torch.from_numpy(state).to(self.device).unsqueeze(0)
        batch["task"] = [prompt]
        return batch

    def warmup(self):
        image = Image.fromarray(np.zeros((*IMAGE_SIZE, 3), dtype=np.uint8))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        state_name = "joint_position" if self.control_mode == "joint" else "eef_pose"
        samples = []
        for seed in range(3):
            result = self.infer(
                "warmup",
                {
                    "images": {role: stream.getvalue() for role in CAMERA_ROLES},
                    "states": {state_name: np.zeros(self.action_dim, dtype=np.float32)},
                    "prompt": "pick up the object",
                    "inference_seed": seed,
                },
            )
            samples.append(result["timing"]["model_inference_ms"])
        return {"model_inference_ms": samples}

    def reset(self, session_id, episode_id, prompt):
        if self.policy is None:
            raise RuntimeError("SmolVLA adapter is not loaded")
        self.policy.reset()
        return {"episode_id": str(episode_id), "reset": True}

    def infer(self, session_id, observation):
        if self.policy is None or self.torch is None or self.device is None:
            raise RuntimeError("SmolVLA adapter is not loaded")
        images = observation.get("images")
        if not isinstance(images, dict) or list(images) != list(CAMERA_ROLES):
            raise ValueError(f"images must be ordered as {list(CAMERA_ROLES)}")
        state_name = "joint_position" if self.control_mode == "joint" else "eef_pose"
        state = np.asarray(
            (observation.get("states") or {}).get(state_name),
            dtype=np.float32,
        ).reshape(-1)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f"{state_name} must be finite [{self.action_dim}], got {state.shape}")
        prompt = str(observation.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        noise = _seeded_noise(
            self.torch,
            observation.get("inference_seed"),
            self.device,
        )
        batch = self._model_batch(images, state, prompt)
        started = time.perf_counter()
        with self.torch.inference_mode(), self.torch.autocast(
            device_type="cuda",
            dtype=self.torch.bfloat16,
            enabled=self.use_amp,
        ):
            output = self.policy.predict_action_chunk(batch, noise=noise)
        model_ms = (time.perf_counter() - started) * 1000.0
        actions = output.detach().to(device="cpu", dtype=self.torch.float32).numpy()
        expected = (1, CHUNK_SIZE, self.action_dim)
        if actions.shape != expected:
            raise ValueError(f"SmolVLA returned {actions.shape}, expected {expected}")
        actions = actions[0]
        if not np.isfinite(actions).all():
            raise ValueError("SmolVLA returned NaN or Inf actions")
        return {
            "actions": actions,
            "timing": {"model_inference_ms": model_ms},
            "diagnostics": {
                "action_min": actions.min(axis=0).astype(float).tolist(),
                "action_max": actions.max(axis=0).astype(float).tolist(),
            },
        }

    def close(self):
        self.policy = None
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="SmolVLA SO101 simulation Worker")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--training-task", default="desk01_v2")
    parser.add_argument("--use-amp", action="store_true")
    args = parser.parse_args()
    run_worker(SmolVLAWorkerAdapter(args.model_path, args.training_task, args.use_amp))


if __name__ == "__main__":
    main()
