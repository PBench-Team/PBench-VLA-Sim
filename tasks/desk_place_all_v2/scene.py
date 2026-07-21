"""desk_place_all_v2 的唯一场景源与确定性初始化状态。"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from tasks.assets.desk.model import (
    BLOCK_SPECS,
    BlockInstance,
    BoxInstance,
    box_interior,
    compile_model,
)
from tasks.common.desk_success import MIN_SOLID_XY_FRACTION, placement_metrics
from tasks.common.scene_base import TaskCameraRenderer

TASK = {
    "name": "desk_place_all_v2",
    "instruction": "Place all blocks into the box.",
    "success_criteria": {
        "all_block_centers_over_box_opening": True,
        "minimum_solid_xy_fraction": MIN_SOLID_XY_FRACTION,
        "all_blocks_supported_by_box": True,
        "no_block_contacts_table_or_robot": True,
        "all_blocks_stable": True,
    },
}

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 用户在原生 MuJoCo Viewer 中确认的收缩姿态。shoulder_lift 使用模型合法下限；
# Viewer 中输入 -1.75 rad 时实际也会限幅到该值。初始化不添加随机扰动。
INITIAL_QPOS_RAD = np.array(
    [0.0, -1.7453292519943224, 1.58, 1.05, 0.0, -0.1745]
)
ROBOT_FORWARD_OFFSET_M = 0.030
SLIDING_FRICTION = 0.6

BOX = BoxInstance("target_box", "large", (0.0, 0.34), "gray")
BLOCKS = (
    BlockInstance(
        "block_cube",
        "cube",
        (0.0, 0.215, BLOCK_SPECS["cube"]["extent_m"][2] / 2.0),
        "red",
    ),
    BlockInstance(
        "block_cuboid",
        "cuboid",
        (-0.08, 0.15, BLOCK_SPECS["cuboid"]["extent_m"][2] / 2.0),
        "yellow",
    ),
    BlockInstance(
        "block_l_block",
        "l_block",
        (0.0, 0.125, BLOCK_SPECS["l_block"]["extent_m"][2] / 2.0),
        "blue",
    ),
)


def task_info(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    box: BoxInstance,
    blocks: tuple[BlockInstance, ...],
) -> dict:
    """返回逐物体放置指标及任务成功判定。"""
    metrics = placement_metrics(model, data, (box,), blocks)
    statuses = {block.name: metrics[block.name][box.name] for block in blocks}
    correctly_placed = sum(status["in_box"] for status in statuses.values())
    return {
        "success": bool(correctly_placed == len(blocks)),
        "num_blocks": len(blocks),
        "num_correctly_placed": int(correctly_placed),
        "num_remaining": int(len(blocks) - correctly_placed),
        "box_kind": box.kind,
        "box_interior_m": box_interior(box, clearance_m=0.001),
        "blocks": statuses,
    }


@dataclass
class DeskPlaceAllV2Env:
    """固定 v2 场景，reset 后始终回到同一机械臂初始化姿态。"""

    model: mujoco.MjModel
    data: mujoco.MjData
    box: BoxInstance
    blocks: tuple[BlockInstance, ...]
    _camera_renderer: TaskCameraRenderer | None = field(
        default=None, init=False, repr=False
    )

    def get_info(self) -> dict:
        return task_info(self.model, self.data, self.box, self.blocks)

    def reset(self) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        for name, value in zip(ARM_JOINTS, INITIAL_QPOS_RAD, strict=True):
            joint = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            actuator = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
            )
            self.data.qpos[self.model.jnt_qposadr[joint]] = value
            self.data.ctrl[actuator] = value
        mujoco.mj_forward(self.model, self.data)
        return self.get_info()

    def render_cameras(self) -> dict[str, np.ndarray]:
        if self._camera_renderer is None:
            self._camera_renderer = TaskCameraRenderer(self.model)
        return self._camera_renderer.render(self.data)

    def close(self) -> None:
        if self._camera_renderer is not None:
            self._camera_renderer.close()
            self._camera_renderer = None


def make_env() -> DeskPlaceAllV2Env:
    """构建采集与 eval 后续共同使用的唯一 v2 场景。"""
    model = compile_model(TASK["name"], (BOX,), BLOCKS)
    # MuJoCo friction 的第一项是无量纲滑动摩擦；后两项是带长度单位的
    # 扭转与滚动摩擦，不能统一写成同一个数值。
    model.geom_friction[:, 0] = SLIDING_FRICTION
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    model.body_pos[base, 1] += ROBOT_FORWARD_OFFSET_M
    env = DeskPlaceAllV2Env(
        model=model,
        data=mujoco.MjData(model),
        box=BOX,
        blocks=BLOCKS,
    )
    env.reset()
    return env
