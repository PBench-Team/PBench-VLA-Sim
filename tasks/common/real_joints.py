"""真机 so101 关节值到仿真关节弧度的换算，以及真机指令在仿真里的回放约定。

前五关节先按 follower 标定的 tick 行程线性换算（``arm_joints_rad``，即
``tasks/microwave/REAL_DATA.md`` 第 2 节的导出器角度），再减去真机零点相对仿真模型零点的偏差；
夹爪 0–100 % 对应 -10°..100°，即模型夹爪 ``ctrlrange``。``real_to_sim_rad`` 是 v1 换算；
只调用 ``arm_joints_rad`` 而不减零点偏差的是 v1 之前的旧口径。

microwave_v21 与 toaster_v21 使用同一 follower 标定 ``FOLLOWER_CALIBRATION``，取自
``my_awesome_follower_arm.json``；换了标定时把新 JSON 传给 ``calibration``。

真机 ``pos_action`` 送进仿真时要晚 ``COMMAND_DELAY_TICKS`` 拍：仿真第 ``t`` 拍执行
``pos_action[t - 2]``。配合模型里的 STS3215 参数，仿真关节与真机 ``observation.pos_state``
的中位偏差约 0.3–0.9°，最佳时移为 0。
证据：``artifacts/tasks/microwave/202611031703_kinematic_v1/``、
``202611022240_zero_offset_fit/``。

模型里编码器之后的连杆柔度（so101.xml 的 ``*_flex`` 被动关节）会让旋钮姿态下垂；
``real_to_sim_rad`` 因此在 lift、elbow、wrist 上再加 ``SAG_COMMAND_SHIFT_DEG``，使旋钮姿态
保持在零偏拟合的位置。离 home 10° 内线性渐隐：停放时手臂靠在限位上，不下垂。
证据：``artifacts/tasks/toaster_v2/202611051400_series_compliance/``。
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

ARM_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
# Feetech 约定：2048 tick 是 URDF 零点，4096 tick 一圈。
TICKS_PER_REVOLUTION = 4096.0
ZERO_TICKS = 2048.0
FOLLOWER_CALIBRATION = {
    "shoulder_pan": {"range_min": 768, "range_max": 3485},
    "shoulder_lift": {"range_min": 817, "range_max": 3207},
    "elbow_flex": {"range_min": 879, "range_max": 3121},
    "wrist_flex": {"range_min": 838, "range_max": 3229},
    "wrist_roll": {"range_min": 0, "range_max": 4095},
}
# 真机零点相对仿真零点（pan、lift、elbow、wrist、roll）。pan 可被场景整体转动吸收，
# wrist_roll 与腕部相机安装角等价，两者都无法独立辨识，取 0。
ARM_ZERO_OFFSET_DEG = np.array([0.0, -1.9, 2.3, 0.0, 0.0])
# 0.85·c·τ_knob：柔度 c（6.15、5.49、16.22 °/(N·m)）乘旋钮抓取姿态的重力矩。
SAG_COMMAND_SHIFT_DEG = np.array([0.0, -2.088, -0.921, -1.770, 0.0])
SAG_SHIFT_FADE_DEG = 10.0
GRIPPER_CLOSED_RAD = -math.pi / 18.0
GRIPPER_OPEN_RAD = math.radians(100.0)
COMMAND_DELAY_TICKS = 2


def arm_joints_rad(
    normalized: np.ndarray, calibration: Mapping[str, Mapping] | None = None
) -> np.ndarray:
    """``(..., 5)`` 前五关节 [-100, 100] -> 导出器角度（弧度，未减零点偏差）。"""

    calibration = FOLLOWER_CALIBRATION if calibration is None else calibration
    low, high = np.array(
        [
            [float(calibration[name]["range_min"]), float(calibration[name]["range_max"])]
            for name in ARM_JOINT_NAMES
        ]
    ).T
    ticks = (np.asarray(normalized, dtype=float) + 100.0) / 200.0 * (high - low) + low
    return np.deg2rad((ticks - ZERO_TICKS) * 360.0 / TICKS_PER_REVOLUTION)


def gripper_rad(pct: np.ndarray) -> np.ndarray:
    """夹爪 [0, 100] % -> 仿真夹爪弧度。"""

    span = GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD
    return GRIPPER_CLOSED_RAD + np.asarray(pct, dtype=float) / 100.0 * span


def sag_shift_weight(arm_rad: np.ndarray) -> np.ndarray:
    """``(..., >=4)`` 仿真关节弧度 -> 下垂补偿权重：pan..wrist 离 home 的最大角度 / 10°，截到 [0, 1]。"""

    from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD

    away = np.abs(np.asarray(arm_rad, dtype=float)[..., :4] - ROBOT_INITIAL_QPOS_RAD[:4]).max(axis=-1)
    return np.clip(np.degrees(away) / SAG_SHIFT_FADE_DEG, 0.0, 1.0)


def real_to_sim_rad(
    normalized: np.ndarray,
    calibration: Mapping[str, Mapping] | None = None,
    *,
    sag_shift: bool = True,
) -> np.ndarray:
    """``(..., 6)`` 真机值（前五关节 [-100, 100]，夹爪 [0, 100] %）-> 仿真关节弧度。

    ``sag_shift`` 默认叠加下垂补偿，用于驱动柔性模型和与其关节比较。按真机姿态做刚性 FK 的
    几何判断（离桌高度、TCP 下的物体位置）传 ``False``：零偏是按刚性 FK 拟合的。
    """

    raw = np.asarray(normalized, dtype=float)
    if raw.ndim == 0 or raw.shape[-1] != 6:
        raise ValueError(f"真机关节值最后一维必须是 6，实际形状 {raw.shape}")
    out = np.empty(raw.shape, dtype=float)
    arm = arm_joints_rad(raw[..., :5], calibration) - np.radians(ARM_ZERO_OFFSET_DEG)
    out[..., :5] = arm
    if sag_shift:
        out[..., :5] += sag_shift_weight(arm)[..., None] * np.radians(SAG_COMMAND_SHIFT_DEG)
    out[..., 5] = gripper_rad(raw[..., 5])
    return out


def delayed_commands(command_rad: np.ndarray, delay: int = COMMAND_DELAY_TICKS) -> np.ndarray:
    """仿真逐拍目标：第 ``t`` 行是 ``command_rad[t - delay]``，开头重复第 0 行。"""

    if isinstance(delay, bool) or not isinstance(delay, int | np.integer) or delay < 0:
        raise ValueError(f"delay 必须是非负整数拍数，实际为 {delay!r}")
    command = np.asarray(command_rad, dtype=float)
    index = np.clip(np.arange(len(command)) - delay, 0, None)
    return command[index]


__all__ = [
    "ARM_JOINT_NAMES",
    "ARM_ZERO_OFFSET_DEG",
    "COMMAND_DELAY_TICKS",
    "FOLLOWER_CALIBRATION",
    "GRIPPER_CLOSED_RAD",
    "GRIPPER_OPEN_RAD",
    "SAG_COMMAND_SHIFT_DEG",
    "SAG_SHIFT_FADE_DEG",
    "TICKS_PER_REVOLUTION",
    "ZERO_TICKS",
    "arm_joints_rad",
    "delayed_commands",
    "gripper_rad",
    "real_to_sim_rad",
    "sag_shift_weight",
]
