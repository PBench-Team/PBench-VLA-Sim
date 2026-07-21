"""在 MuJoCo 原生 Viewer 中人工检查 desk_place_all_v2 初始化状态。"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco
import mujoco.viewer
import numpy as np

from tasks.desk_place_all_v2.scene import ARM_JOINTS, INITIAL_QPOS_RAD, make_env


def main() -> None:
    env = make_env()
    qpos = []
    for name in ARM_JOINTS:
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qpos.append(float(env.data.qpos[env.model.jnt_qposadr[joint]]))

    print("初始化关节（rad）:", np.round(qpos, 7).tolist())
    print("期望关节（rad）:", INITIAL_QPOS_RAD.tolist())
    penetrations = []
    for contact in env.data.contact:
        if contact.dist >= 0.0:
            continue
        penetrations.append(
            (
                mujoco.mj_id2name(
                    env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
                ),
                mujoco.mj_id2name(
                    env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
                ),
                round(float(contact.dist) * 1000.0, 3),
            )
        )
    print("初态穿透接触（geom1, geom2, 距离 mm）:", penetrations)
    print("关闭窗口退出；拖拽关节后不会自动回位。")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            # 每步将 ctrl 同步为当前 qpos，消除位置伺服的自动回位
            for name in ARM_JOINTS:
                joint = mujoco.mj_name2id(
                    env.model, mujoco.mjtObj.mjOBJ_JOINT, name
                )
                actuator = mujoco.mj_name2id(
                    env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
                )
                env.data.ctrl[actuator] = env.data.qpos[
                    env.model.jnt_qposadr[joint]
                ]
            mujoco.mj_step(env.model, env.data)
            viewer.sync()


if __name__ == "__main__":
    main()
