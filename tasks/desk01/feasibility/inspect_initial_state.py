"""在 MuJoCo 原生 Viewer 中人工检查 desk01 某个场景的初始化状态。

需要原生窗口，因此必须用 ``mjpython`` 运行（macOS）：

cd /Users/pengkun/code/so101-vla-migration/so101-nexus-mujoco
uv run mjpython /Users/pengkun/code/so101-vla-migration/so101-vla-project/tasks/desk01/feasibility/inspect_initial_state.py --scene A --free
"""
from __future__ import annotations

import argparse  # noqa: E402
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from tasks.common.scene_base import (  # noqa: E402
    ROBOT_INITIAL_QPOS_RAD,
    ROBOT_JOINT_NAMES,
)
from tasks.desk01.scene import get_scene, make_env  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="A", help="scenes.json 中的场景 id")
    parser.add_argument(
        "--free",
        action="store_true",
        help="不保持初始姿态，机械臂可自由拖拽/下垂",
    )
    args = parser.parse_args()

    scene = get_scene(args.scene)
    env = make_env(scene)
    print(f"场景 {scene['scene_id']}：盒 {[b['id'] for b in scene['boxes']]}"
          f" | 块 {[b['id'] for b in scene['blocks']]}")
    qpos = []
    for name in ROBOT_JOINT_NAMES:
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qpos.append(float(env.data.qpos[env.model.jnt_qposadr[joint]]))

    print("初始化关节（rad）:", np.round(qpos, 7).tolist())
    print("期望关节（rad）:", ROBOT_INITIAL_QPOS_RAD.tolist())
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
            for name in ROBOT_JOINT_NAMES
        ]
        actuator_ids = [
            mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            for name in ROBOT_JOINT_NAMES
        ]
        while viewer.is_running():
            if not args.free:
                # qpos0 必须保持模型原始零位，否则 qpos-qpos0 会令初态几何等价于
                # 零位伸展。Viewer 的原生 Reset 将 time/qpos/ctrl 清零后，在下一帧
                # 显式恢复任务初态。
                if env.data.time == 0.0:
                    env.data.qpos[qpos_addresses] = ROBOT_INITIAL_QPOS_RAD
                    mujoco.mj_forward(env.model, env.data)
                env.data.ctrl[actuator_ids] = ROBOT_INITIAL_QPOS_RAD
            else:
                # 自由模式：ctrl 跟踪当前关节角，位置误差为零，机械臂不受力
                env.data.ctrl[actuator_ids] = env.data.qpos[qpos_addresses]
            mujoco.mj_step(env.model, env.data)
            viewer.sync()


if __name__ == "__main__":
    main()
