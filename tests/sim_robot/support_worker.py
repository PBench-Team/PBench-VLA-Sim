"""Test-only Worker used to exercise IPC lifecycle tests."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from so101_sim_robot.runtime.worker import run_worker


class TestWorkerAdapter:
    def __init__(self, model_path: str, chunk_size: int) -> None:
        self.model_path = str(Path(model_path).resolve())
        self.chunk_size = int(chunk_size)
        self.inference_batch_size = int(
            os.environ.get("SO101_SIM_INFERENCE_BATCH_SIZE", "1")
        )
        self.metadata: dict = {}

    def load(self) -> None:
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(self.model_path)
        self.metadata = {
            "protocol_version": "so101-sim-policy-v1",
            "provider_id": "test_runtime",
            "adapter_version": "test-runtime-v1",
            "model_path": self.model_path,
            "robot_type": "so101",
            "observation_spec": {
                "images": [
                    {
                        "role": role,
                        "target_size": [64, 64],
                        "geometry": "resize",
                        "color_space": "RGB",
                        "encoding": {"format": "png"},
                    }
                    for role in ("wrist", "left_rear", "right_rear")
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
            "chunk_size": self.chunk_size,
            "control_hz": 25,
            "capabilities": {
                "reset": True,
                "inference_seed": True,
                "multiplex_sessions": True,
            },
            "model_metadata": {"test_worker": True},
        }
        if self.inference_batch_size > 1:
            self.metadata["batching"] = {
                "mode": "fixed_padded",
                "batch_size": self.inference_batch_size,
                "padding": "repeat_last",
            }

    def warmup(self) -> dict:
        return {"model_inference_ms": [0.0]}

    def reset(self, session_id: str, episode_id: str, prompt: str) -> dict:
        return {"session_id": session_id, "episode_id": episode_id, "reset": True}

    def infer(self, session_id: str, observation: dict) -> dict:
        state = np.asarray(
            (observation.get("states") or {}).get("joint_position"),
            dtype=np.float32,
        ).reshape(-1)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("test state must be finite [6]")
        return {
            "actions": np.repeat(state[None, :], self.chunk_size, axis=0),
            "timing": {"model_inference_ms": 0.0},
            "diagnostics": {
                "session_id": session_id,
                "inference_seed": observation.get("inference_seed"),
                "images": {
                    role: value.decode("ascii")
                    for role, value in (observation.get("images") or {}).items()
                },
            },
        }

    def infer_batch(self, requests: list[tuple[str, dict]]) -> list[dict]:
        if len(requests) > self.inference_batch_size:
            raise ValueError("test batch exceeds configured size")
        return [self.infer(session_id, observation) for session_id, observation in requests]

    def close(self) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    args = parser.parse_args()
    run_worker(TestWorkerAdapter(args.model_path, args.chunk_size))


if __name__ == "__main__":
    main()
