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


def _add_sphere(
    scene: mujoco.MjvScene,
    position: np.ndarray,
    rgba: tuple[float, float, float, float],
    radius: float,
    label: str,
) -> None:
    """Add a transient point marker to the passive Viewer scene."""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius]),
        np.asarray(position, dtype=float),
        np.eye(3).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    geom.label = label
    scene.ngeom += 1


def _point_positions(
    env,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return gripper-pad midpoint, TCP, and object body centers in world coordinates."""
    pad_positions = []
    for body_name in ("gripper", "moving_jaw_so101_v1"):
        body_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, body_name
        )
        pad_positions.extend(
            env.data.geom_xpos[geom_id]
            for geom_id in range(env.model.ngeom)
            if int(env.model.geom_bodyid[geom_id]) == body_id
            and env.model.geom_contype[geom_id] != 0
            and env.model.geom_condim[geom_id] == 6
        )
    if not pad_positions:
        raise RuntimeError("could not find gripper pad geoms")
    grasp_center = np.mean(pad_positions, axis=0).copy()
    tcp_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe"
    )
    tcp = env.data.site_xpos[tcp_id].copy()
    object_centers = {
        block.name: env.data.xpos[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, block.name)
        ].copy()
        for block in env.blocks
    }
    return grasp_center, tcp, object_centers


def _update_point_markers(viewer, env) -> None:
    """Refresh colored point markers and their coordinate readout."""
    grasp_center, tcp, object_centers = _point_positions(env)
    viewer.user_scn.ngeom = 0
    _add_sphere(
        viewer.user_scn, grasp_center, (1.0, 0.1, 0.1, 1.0), 0.008, "grasp_center"
    )
    _add_sphere(viewer.user_scn, tcp, (1.0, 0.75, 0.0, 1.0), 0.006, "TCP")
    for name, center in object_centers.items():
        _add_sphere(
            viewer.user_scn, center, (0.1, 0.35, 1.0, 1.0), 0.007, name
        )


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
    print("关闭窗口退出；拖拽关节或点击 Reset 后会回到上述初态。")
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
    grasp_center, tcp, object_centers = _point_positions(env)
    print("夹爪中心（红球）:", np.round(grasp_center, 6).tolist())
    print("TCP（黄球）:", np.round(tcp, 6).tolist())
    for name, center in object_centers.items():
        print(f"物体中心（蓝球） {name}:", np.round(center, 6).tolist())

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
                # Viewer 的原生 Reset 会把 qpos 清零；不能只依赖 time == 0 判断，
                # 因为不同 MuJoCo/Viewer 版本的 Reset 时序并不一致。
                # 直接检测关节是否离开任务初态，确保 Reset 后恢复 PARK 姿态。
                if not np.allclose(
                    env.data.qpos[qpos_addresses],
                    ROBOT_INITIAL_QPOS_RAD,
                    atol=0.02,
                ):
                    env.data.qpos[qpos_addresses] = ROBOT_INITIAL_QPOS_RAD
                    env.data.qvel[:] = 0.0
                    mujoco.mj_forward(env.model, env.data)
                env.data.ctrl[actuator_ids] = ROBOT_INITIAL_QPOS_RAD
            else:
                # 自由模式下也让 Viewer Reset 回到任务初态；Reset 后 qpos 通常
                # 被清为全零，而正常拖动不会让所有关节同时精确变成零。
                current_qpos = env.data.qpos[qpos_addresses]
                if np.linalg.norm(current_qpos) < 1e-6:
                    env.data.qpos[qpos_addresses] = ROBOT_INITIAL_QPOS_RAD
                    env.data.qvel[:] = 0.0
                    mujoco.mj_forward(env.model, env.data)
                # 之后 ctrl 跟踪当前关节角，位置误差为零，机械臂可自由拖动。
                env.data.ctrl[actuator_ids] = env.data.qpos[qpos_addresses]
            mujoco.mj_step(env.model, env.data)
            _update_point_markers(viewer, env)
            viewer.sync()


if __name__ == "__main__":
    main()
