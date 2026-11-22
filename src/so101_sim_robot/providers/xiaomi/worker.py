"""Xiaomi Robotics XR0 adapter for joint- and EEF-controlled SO101 simulation."""

from __future__ import annotations

import argparse
import io
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from so101_sim_robot.protocol.contracts import EEF_ACTION_SPEC
from so101_sim_robot.providers.common import validate_control_hz
from so101_sim_robot.runtime.worker import run_worker

CAMERA_ROLES = ("wrist", "left_rear", "right_rear")
IMAGE_SIZE = (480, 640)
CHUNK_SIZE = 30
MODEL_DIM = 32
ACTION_EPS = 1e-6


def _euler_to_mat(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64).reshape(3)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _mat_to_euler(matrix: np.ndarray) -> np.ndarray:
    rotation = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    return np.array(
        [
            np.arctan2(rotation[2, 1], rotation[2, 2]),
            -np.arcsin(np.clip(rotation[2, 0], -1.0, 1.0)),
            np.arctan2(rotation[1, 0], rotation[0, 0]),
        ],
        dtype=np.float64,
    )


def _unwrap_rpy(rpy: np.ndarray, reference: np.ndarray) -> np.ndarray:
    value = np.asarray(rpy, dtype=np.float64).reshape(3)
    previous = np.asarray(reference, dtype=np.float64).reshape(3)
    return previous + (value - previous + np.pi) % (2.0 * np.pi) - np.pi


def _axis_angle_to_mat(axis_angle: np.ndarray) -> np.ndarray:
    vector = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vector))
    if angle <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = vector / angle
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def compose_xr0_state(joint_state: np.ndarray) -> np.ndarray:
    joints = np.asarray(joint_state, dtype=np.float32).reshape(-1)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError(f"joint_position must be finite [6], got {joints.shape}")
    state = np.zeros((1, MODEL_DIM), dtype=np.float32)
    state[0, 6] = joints[5]
    state[0, 7:12] = joints[:5]
    return state


def recover_canonical_actions(
    raw_action: np.ndarray,
    joint_state: np.ndarray,
    eef_state: np.ndarray,
    control_mode: str,
) -> np.ndarray:
    raw = np.asarray(raw_action, dtype=np.float64)
    joints = np.asarray(joint_state, dtype=np.float64).reshape(-1)
    eef = np.asarray(eef_state, dtype=np.float64).reshape(-1)
    if raw.shape != (CHUNK_SIZE, MODEL_DIM) or not np.isfinite(raw).all():
        raise ValueError(f"XR0 action must be finite [{CHUNK_SIZE},{MODEL_DIM}], got {raw.shape}")
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError(f"joint_position must be finite [6], got {joints.shape}")
    if eef.shape != (7,) or not np.isfinite(eef).all():
        raise ValueError(f"eef_pose must be finite [7], got {eef.shape}")
    if not np.isclose(joints[5], eef[6], atol=1e-5):
        raise ValueError("joint_position and eef_pose gripper values disagree")

    gripper = joints[5] + raw[:, 6]
    if control_mode == "joint":
        return np.column_stack((joints[:5] + raw[:, 7:12], gripper)).astype(np.float32)
    if control_mode != "eef":
        raise ValueError("control_mode must be joint or eef")

    current_rotation = _euler_to_mat(eef[3:6])
    positions = eef[:3] + raw[:, :3] @ current_rotation.T
    rotations = np.stack(
        [current_rotation @ _axis_angle_to_mat(delta) for delta in raw[:, 3:6]],
        axis=0,
    )
    rpy = np.empty((CHUNK_SIZE, 3), dtype=np.float64)
    reference = eef[3:6]
    for index, rotation in enumerate(rotations):
        rpy[index] = _unwrap_rpy(_mat_to_euler(rotation), reference)
        reference = rpy[index]
    return np.column_stack((positions, rpy, gripper)).astype(np.float32)


def _decode_image(value: bytes, role: str) -> Image.Image:
    try:
        with Image.open(io.BytesIO(value)) as image:
            result = image.convert("RGB").copy()
    except Exception as error:
        raise ValueError(f"invalid {role} image") from error
    if result.size != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
        raise ValueError(f"{role} image must be {IMAGE_SIZE}, got {result.size[::-1]}")
    return result


def _training_data(cfg, task: str) -> dict:
    contract = dict(cfg.data.params.train_datasets.get("training_contract") or {})
    if contract.get("schema") != "xr0-so101-sim-training-v1":
        raise ValueError("XR0 checkpoint requires training_contract=xr0-so101-sim-training-v1; migrate legacy configs explicitly")
    if contract.get("robot_type") != "sim_so101" or contract.get("joint_unit") != "radian" or contract.get("gripper_unit") != "radian":
        raise ValueError("XR0 simulation checkpoint must use sim_so101 joint/gripper radians")
    if contract.get("coordinate_frame") != "robot_base":
        raise ValueError("XR0 simulation checkpoint must use robot_base EEF poses")
    hz = validate_control_hz(
        cfg.data.params.train_datasets.get("control_hz"),
        context="Xiaomi simulation training config control_hz",
    )
    if contract.get("control_hz") != hz:
        raise ValueError("XR0 training contract and data control_hz disagree")
    datasets = contract.get("datasets") or []
    if not datasets or any(not row.get("name") or not np.isfinite(row.get("weight", -1)) or row.get("weight", -1) <= 0 for row in datasets):
        raise ValueError("XR0 training_contract requires positive dataset weights")
    if not np.isclose(sum(row["weight"] for row in datasets), 1.0):
        raise ValueError("XR0 training_contract dataset weights must sum to one")
    return {"task": task, "data_mix": "+".join(row["name"] for row in datasets), "datasets": datasets}


class XiaomiWorkerAdapter:
    def __init__(
        self,
        model_path,
        config_path,
        control_mode="joint",
        training_task="desk01_v2",
        use_bf16=True,
    ):
        self.model_path = Path(model_path).expanduser().resolve()
        self.config_path = Path(config_path).expanduser().resolve()
        self.control_mode = str(control_mode)
        self.training_task = str(training_task)
        self.use_bf16 = bool(use_bf16)
        self.model = None
        self.processor = None
        self.mean = None
        self.std = None
        self.action_mask = None
        self.torch = None
        self.device = None
        self.resize_image = None
        self.metadata: dict = {}

    def load(self):
        import torch
        from mibot.models import MIMODEL
        from mibot.utils.io import build_action_mask, resize_image, validate_stats
        from mmengine import Config
        from transformers import AutoProcessor

        if self.control_mode not in {"joint", "eef"}:
            raise ValueError("Xiaomi control_mode must be joint or eef")
        weights_path = self.model_path / "checkpoint/mp_rank_00_model_states.pt"
        if not weights_path.is_file() or not self.config_path.is_file():
            raise FileNotFoundError("Xiaomi checkpoint or training config is incomplete")
        if not torch.cuda.is_available():
            raise RuntimeError("Xiaomi XR0 requires an available CUDA GPU")

        cfg = Config.fromfile(str(self.config_path))
        model_config = cfg.model.params.model
        if list(model_config.action_shape) != [CHUNK_SIZE, MODEL_DIM]:
            raise ValueError("Xiaomi checkpoint action_shape must be [30, 32]")
        if list(model_config.state_shape) != [1, MODEL_DIM]:
            raise ValueError("Xiaomi checkpoint state_shape must be [1, 32]")
        mean, std = validate_stats(
            cfg.data.params.train_datasets.mean,
            cfg.data.params.train_datasets.std,
            CHUNK_SIZE,
        )
        dataset_config = cfg.data.params.train_datasets
        training_data = _training_data(cfg, self.training_task)
        control_hz = validate_control_hz(
            dataset_config.get("control_hz"),
            context="Xiaomi simulation training config control_hz",
        )
        stats = np.asarray(std)
        if not np.isfinite(mean).all() or not np.isfinite(stats).all() or (stats < 0).any():
            raise ValueError("XR0 mean/std must be finite and std non-negative")

        model = MIMODEL.build(model_config).to(torch.bfloat16)
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)["module"]
        state_dict = {
            key[len("model.") :]: value
            for key, value in checkpoint.items()
            if key.startswith("model.")
        }
        if not state_dict:
            raise ValueError("Xiaomi checkpoint contains no model.* weights")
        incompatible = model.load_state_dict(state_dict, assign=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(
                "Xiaomi checkpoint state_dict mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )

        self.torch = torch
        self.device = torch.device("cuda:0")
        self.model = model.eval().to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            str(Path(os.environ["QWEN3_VL_MODEL"])),
            local_files_only=True,
        )
        self.processor.tokenizer.padding_side = "right"
        self.mean = torch.tensor(mean, device=self.device, dtype=torch.float32)
        self.std = torch.tensor(std, device=self.device, dtype=torch.float32)
        self.action_mask = torch.from_numpy(build_action_mask(CHUNK_SIZE)).to(self.device)
        self.resize_image = resize_image

        if self.control_mode == "joint":
            protocol_version = "so101-sim-policy-v1"
            robot_type = "so101"
            action_spec = {
                "representation": "joint_position",
                "kind": "absolute",
                "dim": 6,
                "units": "mujoco_radians",
            }
        else:
            protocol_version = "so101-sim-policy-v2"
            robot_type = "sim_so101"
            action_spec = dict(EEF_ACTION_SPEC)
        self.metadata = {
            "protocol_version": protocol_version,
            "provider_id": "xiaomi",
            "adapter_version": "xiaomi-xr0-sim-so101-joint-eef-v1",
            "model_path": str(self.model_path),
            "robot_type": robot_type,
            "observation_spec": {
                "images": [
                    {
                        "role": role,
                        "target_size": list(IMAGE_SIZE),
                        "geometry": "resize",
                        "color_space": "RGB",
                        "encoding": {"format": "png"},
                    }
                    for role in CAMERA_ROLES
                ],
                "states": ["joint_position", "eef_pose"],
                "prompt": True,
            },
            "action_spec": action_spec,
            "chunk_size": CHUNK_SIZE,
            "control_hz": control_hz,
            "capabilities": {
                "reset": True,
                "inference_seed": True,
                "multiplex_sessions": True,
            },
            "training_data": training_data,
            "model_metadata": {
                "control_mode": self.control_mode,
                "model_action_shape": [CHUNK_SIZE, MODEL_DIM],
                "model_state_shape": [1, MODEL_DIM],
                "use_bf16": self.use_bf16,
                "config_path": str(self.config_path),
            },
        }

    @staticmethod
    def _messages(prompt: str, images: list[Image.Image]) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "The following observations are captured from multiple views.\n# Ego View\n"},
                    {"type": "image", "image": images[0]},
                    {"type": "text", "text": "\n# Left-Wrist View\n"},
                    {"type": "image", "image": images[1]},
                    {"type": "text", "text": "\n# Right-Wrist View\n"},
                    {"type": "image", "image": images[2]},
                    {"type": "text", "text": f"\nGenerate robot actions for the task:\n{prompt} /no_cot"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
        ]

    def _model_batch(self, images: dict[str, bytes], joint_state: np.ndarray, prompt: str) -> dict:
        ordered = [
            _decode_image(images[role], role)
            for role in ("left_rear", "wrist", "right_rear")
        ]
        ordered = [self.resize_image(image, factor=32, max_pixels=90000) for image in ordered]
        batch = self.processor.apply_chat_template(
            [self._messages(prompt, ordered)],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            images_kwargs={"do_resize": False},
        )
        batch = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in batch.items()
        }
        batch["state"] = (
            self.torch.from_numpy(compose_xr0_state(joint_state))[None]
            .to(self.device, dtype=self.torch.bfloat16)
        )
        batch["action"] = self.torch.zeros(
            (1, CHUNK_SIZE, MODEL_DIM),
            device=self.device,
            dtype=self.torch.bfloat16,
        )
        batch["action_mask"] = self.action_mask[None]
        return batch

    def warmup(self):
        image = Image.fromarray(np.zeros((*IMAGE_SIZE, 3), dtype=np.uint8))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        observation = {
            "images": {role: stream.getvalue() for role in CAMERA_ROLES},
            "states": {
                "joint_position": np.zeros(6, dtype=np.float32),
                "eef_pose": np.zeros(7, dtype=np.float32),
            },
            "prompt": "pick up the object",
            "inference_seed": 0,
        }
        first = self.infer("warmup", observation)
        repeated = self.infer("warmup", observation)
        if not np.array_equal(first["actions"], repeated["actions"]):
            raise RuntimeError("Xiaomi request-local inference seed is not deterministic")
        return {
            "model_inference_ms": [
                first["timing"]["model_inference_ms"],
                repeated["timing"]["model_inference_ms"],
            ],
            "deterministic_repeat": True,
        }

    def reset(self, session_id, episode_id, prompt):
        return {"episode_id": str(episode_id), "reset": True}

    def infer(self, session_id, observation):
        if self.model is None or self.torch is None:
            raise RuntimeError("Xiaomi adapter is not loaded")
        images = observation.get("images")
        if not isinstance(images, dict) or list(images) != list(CAMERA_ROLES):
            raise ValueError(f"images must be ordered as {list(CAMERA_ROLES)}")
        states = observation.get("states") or {}
        joint_state = np.asarray(states.get("joint_position"), dtype=np.float32).reshape(-1)
        eef_state = np.asarray(states.get("eef_pose"), dtype=np.float32).reshape(-1)
        compose_xr0_state(joint_state)
        if eef_state.shape != (7,) or not np.isfinite(eef_state).all():
            raise ValueError(f"eef_pose must be finite [7], got {eef_state.shape}")
        prompt = str(observation.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        seed = observation.get("inference_seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Xiaomi inference_seed must be a non-negative integer")

        batch = self._model_batch(images, joint_state, prompt)
        started = time.perf_counter()
        devices = [self.device.index or 0]
        with self.torch.random.fork_rng(devices=devices), self.torch.inference_mode():
            self.torch.manual_seed(seed)
            self.torch.cuda.manual_seed(seed)
            autocast = (
                self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16)
                if self.use_bf16
                else nullcontext()
            )
            with autocast:
                normalized = self.model.generate(batch)
        model_ms = (time.perf_counter() - started) * 1000.0
        expected = (1, CHUNK_SIZE, MODEL_DIM)
        if tuple(normalized.shape) != expected:
            raise ValueError(f"Xiaomi XR0 returned {tuple(normalized.shape)}, expected {expected}")
        raw = (
            normalized.float() * (self.std + ACTION_EPS) * self.action_mask
            + self.mean * self.action_mask
        )[0].cpu().numpy()
        actions = recover_canonical_actions(raw, joint_state, eef_state, self.control_mode)
        if not np.isfinite(actions).all():
            raise ValueError("Xiaomi XR0 returned NaN or Inf canonical actions")
        return {
            "actions": actions,
            "timing": {"model_inference_ms": model_ms},
            "diagnostics": {
                "raw_action_min": raw.min(axis=0).astype(float).tolist(),
                "raw_action_max": raw.max(axis=0).astype(float).tolist(),
                "action_min": actions.min(axis=0).astype(float).tolist(),
                "action_max": actions.max(axis=0).astype(float).tolist(),
            },
        }

    def close(self):
        self.model = None
        self.processor = None
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Xiaomi Robotics XR0 SO101 simulation Worker")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--control-mode", choices=("joint", "eef"), default="joint")
    parser.add_argument("--training-task", default="desk01_v2")
    parser.add_argument("--use-bf16", action="store_true")
    args = parser.parse_args()
    run_worker(
        XiaomiWorkerAdapter(
            args.model_path,
            args.config_path,
            args.control_mode,
            args.training_task,
            args.use_bf16,
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "CHUNK_SIZE",
    "MODEL_DIM",
    "XiaomiWorkerAdapter",
    "compose_xr0_state",
    "recover_canonical_actions",
]
