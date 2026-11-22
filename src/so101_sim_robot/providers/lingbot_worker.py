"""Model-domain bridge; LingBot owns normalization and absolute action reconstruction."""

from __future__ import annotations

import argparse
import importlib
import io
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from so101_sim_robot.providers.lingbot_common import read_contract
from so101_sim_robot.runtime.worker import run_worker

ROLES = ("wrist", "left_rear", "right_rear")


class LingBotWorkerAdapter:
    def __init__(self, model_path, base_model_path, generation="v1", use_compile=False):
        self.path = Path(model_path).resolve()
        self.base_model_path = str(base_model_path)
        self.generation = generation
        self.use_compile = use_compile
        self.policy = None
        self.metadata = {}

    def load(self):
        import torch

        self.torch = torch
        self.contract = read_contract(self.path, self.generation)
        os.environ["QWEN25_PATH" if self.generation == "v1" else "QWEN3VL_PATH"] = (
            self.base_model_path
        )
        module = importlib.import_module(
            "deploy.lingbot_vla_policy"
            if self.generation == "v1"
            else "deploy.lingbot_vla_v2_policy"
        )
        cls = getattr(
            module,
            "LingbotVLAServer" if self.generation == "v1" else "LingbotVLAv2Server",
        )
        options = {"chunk_ret": True} if self.generation == "v2" else {}
        self.policy = cls(
            path_to_pi_model=str(self.path),
            robot_norm_path=self.contract["norm_stats"],
            use_length=50,
            use_bf16=True,
            use_compile=self.use_compile,
            **options,
        )
        if self.policy.config.chunk_size != 50:
            raise ValueError("checkpoint chunk_size differs from simulation contract")
        self.policy.data_config.robot_config_root = str(
            Path(self.contract["robot_config"]).parent
        )
        self.policy.reset(self.contract["robot_profile"])
        self.metadata = {
            "protocol_version": "so101-sim-policy-v1",
            "robot_type": "so101",
            "provider_id": "lingbot_vla"
            if self.generation == "v1"
            else "lingbot_vla_v2",
            "adapter_version": "lingbot-sim-v1",
            "model_path": str(self.path),
            "observation_spec": {
                "images": [
                    {
                        "role": r,
                        "target_size": [480, 640],
                        "geometry": "resize",
                        "color_space": "RGB",
                        "encoding": {"format": "png"},
                    }
                    for r in ROLES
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
            "chunk_size": 50,
            "control_hz": 30,
            "capabilities": {
                "reset": True,
                "inference_seed": True,
                "multiplex_sessions": True,
            },
            "training_data": self.contract["training_data"],
            "model_metadata": {"contract": self.contract},
        }

    def reset(self, session_id, episode_id, prompt):
        # Each request predicts a whole chunk, with no session-specific cached actions.
        return {"episode_id": str(episode_id), "reset": True}

    def infer(self, session_id, observation):
        state = np.asarray(
            observation.get("states", {}).get("joint_position"), dtype=np.float32
        )
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("joint_position must be finite [6]")
        prompt = observation.get("prompt")
        seed = observation.get("inference_seed")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("inference_seed must be non-negative integer")
        batch = {"observation.pos_state": state.copy(), "task": prompt}
        for role in ROLES:
            with Image.open(io.BytesIO(observation["images"][role])) as image:
                array = np.array(image.convert("RGB"), copy=True)
            if array.shape != (480, 640, 3):
                raise ValueError("expected 480x640 RGB image")
            batch[f"observation.images.{role}"] = array
        self.policy.reset(self.contract["robot_profile"])
        started = time.perf_counter()
        with self.torch.random.fork_rng(), self.torch.inference_mode():
            self.torch.manual_seed(seed)
            # FeatureTransform.unapply restores arm deltas (v1 pbenchv1_2 recipe and v2) to absolute targets.
            output = self.policy.infer(batch)
        actions = np.asarray(output["pos_action"], dtype=np.float32)
        if actions.shape != (50, 6) or not np.isfinite(actions).all():
            raise ValueError(f"invalid LingBot action chunk: {actions.shape}")
        return {
            "actions": actions,
            "timing": {"model_inference_ms": (time.perf_counter() - started) * 1000},
            "diagnostics": {},
        }

    def warmup(self):
        return {}

    def close(self):
        self.policy = None


def main(generation):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--use-compile", action="store_true")
    args = parser.parse_args()
    run_worker(
        LingBotWorkerAdapter(
            args.model_path, args.base_model_path, generation, args.use_compile
        )
    )
