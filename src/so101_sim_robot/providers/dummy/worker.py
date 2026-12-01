"""Minimal reference Worker holding the observed 6-DOF joint position."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from so101_sim_robot.protocol.contracts import (
    ACTION_DIM,
    ACTION_REPRESENTATION,
    ACTION_UNITS,
    CAMERA_ROLES,
    PROTOCOL_VERSION,
    ROBOT_TYPE,
)
from so101_sim_robot.runtime.worker import run_worker


class DummyWorkerAdapter:
    def __init__(self, model_path: str | Path, control_hz: int = 30, chunk_size: int = 8) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.control_hz = int(control_hz)
        self.chunk_size = int(chunk_size)
        self.metadata: dict = {}

    def load(self) -> None:
        self.metadata = {
            "protocol_version": PROTOCOL_VERSION,
            "provider_id": "dummy",
            "adapter_version": "dummy-hold-pose-v1",
            "model_path": str(self.model_path),
            "robot_type": ROBOT_TYPE,
            "observation_spec": {
                "images": [
                    {
                        "role": role,
                        "target_size": [480, 640],
                        "geometry": "resize",
                        "color_space": "RGB",
                        "encoding": {"format": "png"},
                    }
                    for role in CAMERA_ROLES
                ],
                "states": [ACTION_REPRESENTATION],
                "prompt": True,
            },
            "action_spec": {
                "representation": ACTION_REPRESENTATION,
                "kind": "absolute",
                "dim": ACTION_DIM,
                "units": ACTION_UNITS,
            },
            "chunk_size": self.chunk_size,
            "control_hz": self.control_hz,
            "capabilities": {
                "reset": True,
                "inference_seed": False,
                "multiplex_sessions": True,
            },
        }

    def warmup(self) -> dict:
        return {"status": "ok"}

    def reset(self, session_id: str, episode_id: str, prompt: str) -> dict:
        return {"episode_id": str(episode_id), "reset": True}

    def infer(self, session_id: str, observation: dict) -> dict:
        states = observation.get("states") or {}
        joint = np.asarray(states.get(ACTION_REPRESENTATION), dtype=np.float64).reshape(-1)
        if joint.shape != (ACTION_DIM,) or not np.isfinite(joint).all():
            raise ValueError(
                f"{ACTION_REPRESENTATION} must be finite [{ACTION_DIM}], got {joint.shape}"
            )
        return {"actions": np.tile(joint, (self.chunk_size, 1))}

    def close(self) -> None:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="SO101 dummy hold-pose Worker")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--control-hz", type=int, default=30)
    parser.add_argument("--chunk-size", type=int, default=8)
    args = parser.parse_args()
    run_worker(DummyWorkerAdapter(args.model_path, args.control_hz, args.chunk_size))


if __name__ == "__main__":
    main()
