"""Compare the OpenPI Provider mapping with a direct policy call."""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from so101_sim_robot.providers.openpi.worker import (
    CAMERA_ROLES,
    OpenPIWorkerAdapter,
    _decode_image,
    _model_observation,
    _seeded_noise,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--data-home", type=Path, required=True)
    parser.add_argument("--inference-seed", type=int, default=12345)
    args = parser.parse_args()
    openpi_root = args.openpi_root.expanduser().resolve()
    if not openpi_root.is_dir():
        raise FileNotFoundError(openpi_root)
    os.environ["OPENPI_DATA_HOME"] = str(args.data_home.expanduser().resolve())
    sys.path.insert(0, str(openpi_root / "src"))
    os.chdir(openpi_root)

    adapter = OpenPIWorkerAdapter(args.checkpoint, args.config_name)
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
            "inference_seed": args.inference_seed,
        }
        provider_actions = np.asarray(
            adapter.infer("parity", observation)["actions"],
            dtype=np.float32,
        )
        decoded = {role: _decode_image(images[role], role) for role in CAMERA_ROLES}
        noise = _seeded_noise(
            args.inference_seed,
            adapter.chunk_size,
            adapter.model_action_dim,
        )
        if adapter.policy is None:
            raise RuntimeError("OpenPI policy did not load")
        direct = adapter.policy.infer(
            _model_observation(decoded, state, observation["prompt"]),
            noise=noise,
        )
        direct_actions = np.asarray(direct["actions"], dtype=np.float32)
        difference = float(np.max(np.abs(provider_actions - direct_actions)))
        if not np.array_equal(provider_actions, direct_actions):
            raise AssertionError(f"OpenPI Provider mapping differs; max_abs={difference}")
        print(
            f"PASS shape={provider_actions.shape} max_abs={difference:g} "
            f"checkpoint={args.checkpoint}"
        )
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
