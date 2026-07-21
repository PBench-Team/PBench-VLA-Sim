"""S0/S1 smoke probe for T1 on the shared 450 mm table."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

if platform.system() == "Darwin" and os.environ.get("MUJOCO_GL") == "egl":
    del os.environ["MUJOCO_GL"]

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco
import numpy as np

from tasks.assets.desk.model import body_aabb
from tasks.common.expert_lib import REST
from tasks.desk_place_all.scene import make_env

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
CONFIGS = (
    ("large", ("cube", "cuboid", "l_block")),
    ("medium", ("cube", "cuboid", "l_block")),
    ("small", ("cube",)),
    ("small", ("cuboid",)),
    ("small", ("l_block",)),
)


def _park_robot(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for index, name in enumerate(JOINTS):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.qpos[model.jnt_qposadr[joint]] = REST[index]
        data.ctrl[actuator] = REST[index]
    mujoco.mj_forward(model, data)


def run_config(box_kind: str, shapes: tuple[str, ...]) -> dict:
    env = make_env(box_kind=box_kind, shapes=shapes)
    model, data = env.model, env.data
    _park_robot(model, data)
    initial = {
        block.name: 0.5 * sum(body_aabb(model, data, block.name)) for block in env.blocks
    }
    max_penetration = 0.0
    for _ in range(1000):
        mujoco.mj_step(model, data)
        for index in range(data.ncon):
            max_penetration = max(
                max_penetration, 0.0, -float(data.contact[index].dist)
            )
    final = {
        block.name: 0.5 * sum(body_aabb(model, data, block.name)) for block in env.blocks
    }
    images = env.render_cameras()
    result = {
        "box_kind": box_kind,
        "shapes": list(shapes),
        "model_ngeom": model.ngeom,
        "model_njnt": model.njnt,
        "model_ncam": model.ncam,
        "settle_seconds": 1.0,
        "max_contact_penetration_m": max_penetration,
        "max_block_drift_m": max(
            float(np.linalg.norm(final[name] - initial[name])) for name in initial
        ),
        "block_min_z_m": min(body_aabb(model, data, block.name)[0][2] for block in env.blocks),
        "wrist_shape": list(images["wrist_camera"].shape),
        "overhead_left_shape": list(images["overhead_left_camera"].shape),
        "overhead_right_shape": list(images["overhead_right_camera"].shape),
        "wrist_mean": float(images["wrist_camera"].mean()),
        "overhead_left_mean": float(images["overhead_left_camera"].mean()),
        "overhead_right_mean": float(images["overhead_right_camera"].mean()),
    }
    env.close()
    result["passed"] = bool(
        result["max_block_drift_m"] < 0.003
        and result["block_min_z_m"] >= -0.002
        and result["wrist_mean"] > 1.0
        and result["overhead_left_mean"] > 1.0
        and result["overhead_right_mean"] > 1.0
    )
    return result


def main() -> None:
    results = [run_config(box, shapes) for box, shapes in CONFIGS]
    print(json.dumps(results, indent=2))
    passed = all(result["passed"] for result in results)
    print("T1 S0/S1 smoke:", "PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
