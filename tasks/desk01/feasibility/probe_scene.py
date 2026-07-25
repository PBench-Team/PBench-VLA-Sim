"""S0/S1 冒烟探针：编译 scenes.json 里的每个场景，检查初态零穿模、静置无漂移、三相机成像。"""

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

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from tasks.common.placement import body_aabb  # noqa: E402
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, ROBOT_JOINT_NAMES  # noqa: E402
from tasks.desk01.scene import load_scenes, make_env  # noqa: E402

SETTLE_STEPS = 1000  # 实际静置时长 = SETTLE_STEPS * model.opt.timestep，见结果里的 settle_seconds


def _block_center(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    low, high = body_aabb(model, data, name)
    return 0.5 * (low + high)


def check_initial_pose(scene: dict) -> dict:
    """确认 reset 后的机械臂初态在关节限位内，且初始状态零穿模。"""
    env = make_env(scene)
    try:
        violations = []
        for name, value in zip(ROBOT_JOINT_NAMES, ROBOT_INITIAL_QPOS_RAD, strict=True):
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            low, high = env.model.jnt_range[joint]
            if not low <= value <= high:
                violations.append(
                    {
                        "joint": name,
                        "value": float(value),
                        "range": [float(low), float(high)],
                    }
                )
        penetrations = [
            {
                "geom1": mujoco.mj_id2name(
                    env.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)
                ),
                "geom2": mujoco.mj_id2name(
                    env.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)
                ),
                "depth_mm": -float(contact.dist) * 1000.0,
            }
            for contact in env.data.contact
            if contact.dist < 0.0
        ]
        return {
            "scene_id": scene["scene_id"],
            "joint_limit_violations": violations,
            "initial_penetrations": penetrations,
            "passed": not violations and not penetrations,
        }
    finally:
        env.close()


def run_scene(scene: dict) -> dict:
    """编译单个场景并静置，返回穿模、漂移与三相机成像指标。"""
    env = make_env(scene)
    model, data = env.model, env.data
    initial = {block.name: _block_center(model, data, block.name) for block in env.blocks}

    max_penetration = 0.0
    for _ in range(SETTLE_STEPS):
        mujoco.mj_step(model, data)
        for index in range(data.ncon):
            max_penetration = max(max_penetration, 0.0, -float(data.contact[index].dist))

    final = {block.name: _block_center(model, data, block.name) for block in env.blocks}
    images = env.render_cameras()
    result = {
        "scene_id": scene["scene_id"],
        "boxes": [box["id"] for box in scene["boxes"]],
        "blocks": [block["id"] for block in scene["blocks"]],
        "model_ngeom": model.ngeom,
        "model_njnt": model.njnt,
        "model_ncam": model.ncam,
        "settle_seconds": SETTLE_STEPS * float(model.opt.timestep),
        "max_contact_penetration_m": max_penetration,
        "max_block_drift_m": max(
            float(np.linalg.norm(final[name] - initial[name])) for name in initial
        ),
        "block_min_z_m": min(
            float(body_aabb(model, data, block.name)[0][2]) for block in env.blocks
        ),
    }
    for key, image in images.items():
        result[f"{key}_shape"] = list(image.shape)
        result[f"{key}_mean"] = float(image.mean())
    env.close()

    result["passed"] = bool(
        result["max_block_drift_m"] < 0.003
        and result["block_min_z_m"] >= -0.002
        and all(result[f"{key}_mean"] > 1.0 for key in images)
    )
    return result


def main() -> None:
    scenes = load_scenes()
    initial = [check_initial_pose(scene) for scene in scenes]
    settled = [run_scene(scene) for scene in scenes]
    print(json.dumps({"initial_state": initial, "settled": settled}, indent=2))
    passed = all(r["passed"] for r in initial) and all(r["passed"] for r in settled)
    print("desk01 S0/S1 smoke:", "PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
