"""Compare the StarVLA Provider mapping with its underlying wrapper call."""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from so101_sim_robot.providers.starvla.worker import CAMERA_ROLES, StarVLAWorkerAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--starvla-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--unnorm-key", default="new_embodiment")
    parser.add_argument("--use-bf16", action="store_true")
    args = parser.parse_args()
    starvla_root = args.starvla_root.expanduser().resolve()
    if not starvla_root.is_dir():
        raise FileNotFoundError(starvla_root)
    sys.path.insert(0, str(starvla_root))
    os.chdir(starvla_root)
    adapter = StarVLAWorkerAdapter(args.checkpoint, args.use_bf16, args.unnorm_key)
    adapter.load()
    try:
        images = {}
        for index, role in enumerate(CAMERA_ROLES):
            array = np.full((224, 224, 3), index * 40, dtype=np.uint8)
            stream = io.BytesIO()
            Image.fromarray(array).save(stream, format="PNG")
            images[role] = stream.getvalue()
        state = np.linspace(-0.2, 0.2, 6, dtype=np.float32)
        observation = {
            "images": images,
            "states": {"joint_position": state},
            "prompt": "Place the blocks into their matching boxes",
            "inference_seed": 12345,
        }
        provider_actions = np.asarray(adapter.infer("parity", observation)["actions"])
        direct = adapter.wrapper.predict_action(
            examples=[
                {
                    "image": [images[role] for role in CAMERA_ROLES],
                    "lang": observation["prompt"],
                    "state": state.reshape(1, 6),
                }
            ],
            unnorm_key=args.unnorm_key,
            inference_seed=observation["inference_seed"],
        )
        direct_actions = np.asarray(direct["actions"])[0]
        difference = float(np.max(np.abs(provider_actions - direct_actions)))
        if not np.array_equal(provider_actions, direct_actions):
            raise AssertionError(f"StarVLA Provider mapping differs; max_abs={difference}")
        print(
            f"PASS shape={provider_actions.shape} max_abs={difference:g} "
            f"checkpoint={args.checkpoint}"
        )
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
