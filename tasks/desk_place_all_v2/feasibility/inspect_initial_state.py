"""
在 MuJoCo 原生 Viewer 中人工检查 desk_place_all_v2 初始化状态。
可视化运行命令：
cd /Users/pengkun/code/so101-vla-migration/so101-nexus-mujoco
uv run mjpython /Users/pengkun/code/so101-vla-migration/so101-vla-project/tasks/desk_place_all_v2/feasibility/inspect_initial_state.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from tasks.desk_place_all_v2.scene import (  # noqa: E402
    ARM_JOINTS,
    INITIAL_QPOS_RAD,
    make_env,
)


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
    print("关闭窗口退出；拖拽关节或点击 Reset 后会回到上述初态。")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        qpos_addresses = [
            env.model.jnt_qposadr[
                mujoco.mj_name2id(
                    env.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    name,
                )
            ]
            for name in ARM_JOINTS
        ]
        actuator_ids = [
            mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            for name in ARM_JOINTS
        ]
        while viewer.is_running():
            # qpos0 必须保持模型原始零位，否则 qpos-qpos0 会令初态几何等价于
            # 零位伸展。Viewer 的原生 Reset 将 time/qpos/ctrl 清零后，在下一帧
            # 显式恢复任务初态。
            if env.data.time == 0.0:
                env.data.qpos[qpos_addresses] = INITIAL_QPOS_RAD
                mujoco.mj_forward(env.model, env.data)
            env.data.ctrl[actuator_ids] = INITIAL_QPOS_RAD
            mujoco.mj_step(env.model, env.data)
            viewer.sync()


if __name__ == "__main__":
    main()
