"""Test-only Worker used to exercise IPC lifecycle tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from so101_sim_robot.runtime.worker import run_worker


class TestWorkerAdapter:
    def __init__(self, model_path: str, chunk_size: int) -> None:
        self.model_path = str(Path(model_path).resolve())
        self.chunk_size = int(chunk_size)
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
        }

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
