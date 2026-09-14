"""StarVLA adapter for SO101 MuJoCo-radian simulation checkpoints."""

import argparse
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image

from so101_sim_robot.providers.common import validate_control_hz
from so101_sim_robot.runtime.worker import run_worker

CAMERA_ROLES = ("wrist", "left_rear", "right_rear")


def _image_shape(value):
    with Image.open(io.BytesIO(value)) as image:
        return [image.height, image.width, len(image.getbands())]


class StarVLAWorkerAdapter:
    def __init__(self, model_path, use_bf16=True, unnorm_key=None):
        self.requested_model_path = str(model_path)
        self.use_bf16 = bool(use_bf16)
        self.unnorm_key = unnorm_key
        self.wrapper = None
        self.metadata = {}

    def load(self):
        from deployment.model_server.checkpoint_utils import resolve_checkpoint
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        model_path = Path(resolve_checkpoint(self.requested_model_path)).resolve()
        self.wrapper = PolicyServerWrapper(
            ckpt_path=str(model_path),
            device="cuda",
            use_bf16=self.use_bf16,
            unnorm_key=self.unnorm_key,
        )
        legacy = dict(self.wrapper.metadata)
        action_dim = int(legacy.get("action_dim", 0))
        state_dim = int(legacy.get("state_dim", 0))
        if action_dim != 6 or state_dim != 6:
            raise ValueError(
                f"StarVLA simulation checkpoint must have six-dimensional state/action, "
                f"got {state_dim}/{action_dim}"
            )
        chunk_size = int(legacy.get("action_chunk_size", 0))
        if chunk_size <= 0:
            raise ValueError("StarVLA action_chunk_size must be positive")
        dataset_contract = legacy.get("dataset_control_contract") or {}
        control_hz = validate_control_hz(
            legacy.get(
                "control_hz",
                legacy.get(
                    "dataset_fps",
                    dataset_contract.get("fps", legacy.get("fps", 25)),
                ),
            ),
            context="StarVLA simulation checkpoint control_hz",
        )
        self.metadata = {
            "protocol_version": "so101-sim-policy-v1",
            "provider_id": "starvla",
            "adapter_version": "starvla-desk01-v2-radian-v1",
            "model_path": str(model_path),
            "robot_type": "so101",
            "observation_spec": {
                "images": [
                    {
                        "role": role,
                        "target_size": [224, 224],
                        "geometry": "resize",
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
                "dim": 6,
                "units": "mujoco_radians",
            },
            "chunk_size": chunk_size,
            "control_hz": control_hz,
            "capabilities": {
                "reset": True,
                "inference_seed": True,
                "multiplex_sessions": True,
            },
            "model_metadata": legacy,
        }
        if isinstance(legacy.get("training_data"), dict):
            training_data = dict(legacy["training_data"])
            training_data.setdefault("task", "desk01_v2")
            datasets = []
            for item in training_data.get("datasets", []):
                normalized = dict(item)
                normalized["robot_type"] = "sim_so101"
                datasets.append(normalized)
            training_data["datasets"] = datasets
            self.metadata["training_data"] = training_data

    def warmup(self):
        image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        observation = {
            "images": {role: stream.getvalue() for role in CAMERA_ROLES},
            "states": {"joint_position": np.zeros(6, dtype=np.float32)},
            "prompt": "pick up the object",
            "inference_seed": 0,
        }
        result = self.infer("warmup", observation)
        return {"model_inference_ms": [result["timing"]["model_inference_ms"]]}

    def reset(self, session_id, episode_id, prompt):
        return {"episode_id": str(episode_id), "reset": True}

    def infer(self, session_id, observation):
        if self.wrapper is None:
            raise RuntimeError("StarVLA adapter is not loaded")
        images = observation.get("images")
        if not isinstance(images, dict) or list(images) != list(CAMERA_ROLES):
            raise ValueError(f"images must be ordered as {list(CAMERA_ROLES)}")
        state = np.asarray(
            (observation.get("states") or {}).get("joint_position"),
            dtype=np.float32,
        ).reshape(-1)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError(f"state must be finite [6], got {state.shape}")
        prompt = str(observation.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        inference_seed = observation.get("inference_seed")
        started = time.perf_counter()
        output = self.wrapper.predict_action(
            examples=[
                {
                    "image": [images[role] for role in CAMERA_ROLES],
                    "lang": prompt,
                    "state": state.reshape(1, 6),
                }
            ],
            unnorm_key=self.unnorm_key,
            inference_seed=inference_seed,
        )
        model_ms = (time.perf_counter() - started) * 1000.0
        actions = np.asarray(output.get("actions"), dtype=np.float32)
        expected = (1, int(self.metadata["chunk_size"]), 6)
        if actions.shape != expected:
            raise ValueError(f"StarVLA returned {actions.shape}, expected {expected}")
        actions = actions[0]
        if not np.isfinite(actions).all():
            raise ValueError("StarVLA returned NaN or Inf actions")
        return {
            "actions": actions,
            "timing": {"model_inference_ms": model_ms},
            "diagnostics": {
                "input_image_shapes": {
                    role: _image_shape(images[role]) for role in CAMERA_ROLES
                },
                "action_min": actions.min(axis=0).astype(float).tolist(),
                "action_max": actions.max(axis=0).astype(float).tolist(),
            },
        }

    def close(self):
        self.wrapper = None


def main():
    parser = argparse.ArgumentParser(description="StarVLA SO101 simulation Worker")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--use-bf16", action="store_true")
    parser.add_argument("--unnorm-key")
    args = parser.parse_args()
    run_worker(StarVLAWorkerAdapter(args.model_path, args.use_bf16, args.unnorm_key))


if __name__ == "__main__":
    main()
