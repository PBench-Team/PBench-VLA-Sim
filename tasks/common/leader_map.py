"""物理 SO101 leader 读数到仿真弧度的映射，以及 25 Hz 采样的物理步数换算。

本模块只做单位换算和节拍换算，不认识任何任务语义，也不做成功判据或接触审计。
遥操采集台（``sim_collect_studio``）和任何其它以 leader 驱动仿真的入口共用这里。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from tasks.common.arm import Arm

# 数据集与控制环节拍。仿真三相机数据集统一 25 Hz。
DATASET_FPS = 25

# leader 读数里的电机字段顺序，与 SO101 的 6 个执行器一一对应。
LEADER_MOTOR_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def apply_wrist_roll_offset_deg(
    action: Mapping[str, float], offset_deg: float
) -> dict[str, float]:
    """Return a copy with the optional wrist-roll calibration offset applied."""
    adjusted = dict(action)
    if "wrist_roll.pos" in adjusted:
        adjusted["wrist_roll.pos"] = (
            float(adjusted["wrist_roll.pos"]) + float(offset_deg)
        )
    return adjusted


class LeaderActionMapper:
    """把 LeRobot leader 的 degree / percent 读数换算成仿真的执行器弧度目标。"""

    def __init__(self, arm: Arm, *, wrist_roll_offset_deg: float) -> None:
        self.arm = arm
        self.wrist_roll_offset_deg = float(wrist_roll_offset_deg)

    def map_unclipped(self, action: Mapping[str, float]) -> np.ndarray:
        """换算但不做限幅，用于检查 leader 姿态是否越出仿真关节范围。"""
        adjusted = apply_wrist_roll_offset_deg(
            dict(action),
            self.wrist_roll_offset_deg,
        )
        keys = tuple(f"{name}.pos" for name in LEADER_MOTOR_NAMES)
        missing = [key for key in keys if key not in adjusted]
        if missing:
            raise KeyError(f"leader action is missing motor fields: {missing}")
        target = np.empty(6, dtype=np.float64)
        target[:5] = np.radians([float(adjusted[key]) for key in keys[:5]])
        gripper_percent = float(adjusted[keys[5]])
        target[5] = self.arm.lo[5] + gripper_percent / 100.0 * (
            self.arm.hi[5] - self.arm.lo[5]
        )
        return target

    def map(self, action: Mapping[str, float]) -> np.ndarray:
        """换算并限幅到执行器 ctrlrange。限幅是物理必需，不是质量判据。"""
        return np.clip(self.map_unclipped(action), self.arm.lo, self.arm.hi)


def physics_steps_per_sample(model: Any, fps: int = DATASET_FPS) -> int:
    """一个 ``fps`` 采样对应多少个 ``mj_step``；timestep 不能整除时直接报错。"""
    raw = 1.0 / (float(model.opt.timestep) * fps)
    rounded = round(raw)
    if rounded < 1 or not np.isclose(raw, rounded, atol=1e-9):
        raise ValueError(
            f"model timestep {model.opt.timestep} cannot produce exact {fps} Hz samples"
        )
    return int(rounded)


__all__ = [
    "DATASET_FPS",
    "LEADER_MOTOR_NAMES",
    "LeaderActionMapper",
    "apply_wrist_roll_offset_deg",
    "physics_steps_per_sample",
]
