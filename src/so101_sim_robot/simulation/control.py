"""Task-independent SO101 control and MuJoCo stepping primitives."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from so101_sim_robot.protocol.contracts import validate_actions
from so101_sim_robot.protocol.telemetry import timing_summary, utc_now

PHYSICS_STEPS_PER_ACTION = 40
# 采集端每 20 ms 换一次 ctrl，每 2 个 tick 才写一帧数据集。
PHYSICS_STEPS_PER_CONTROL_TICK = 20
INITIAL_SETTLE_PHYSICS_STEPS = 250
ACTION_INTERPOLATION_MODES = ("hold", "linear")
# 评测用哪一套机械臂动力学：资产里的，还是该任务采集时就地改过的那一套。
ARM_DYNAMICS_MODES = ("eval", "collect")


def derive_inference_seed(root_seed: int, episode_id: str, chunk_index: int) -> int:
    payload = f"{int(root_seed)}\0{episode_id}\0{int(chunk_index)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def apply_action_ema(
    action: np.ndarray,
    previous: np.ndarray,
    alpha: float,
) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64).reshape(6)
    previous = np.asarray(previous, dtype=np.float64).reshape(6)
    if not np.isfinite(action).all() or not np.isfinite(previous).all():
        raise ValueError("EMA inputs must contain only finite values")
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("action_ema_alpha must be finite and in (0, 1]")
    result = action.copy()
    result[:5] = alpha * action[:5] + (1.0 - alpha) * previous[:5]
    return result


def advance_physics(model: Any, data: Any, steps: int) -> None:
    import mujoco

    for _ in range(steps):
        mujoco.mj_step(model, data)


def command_segments(
    command: np.ndarray,
    next_command: np.ndarray | None,
    mode: str = "hold",
) -> tuple[tuple[np.ndarray, int], ...]:
    """把一个 25 Hz 动作的 40 ms 窗口拆成 ``(ctrl, 物理步数)`` 段。

    ``hold`` 是零阶保持：整窗口只发 ``command``，这是评测一直以来的语义。

    ``linear`` 按「采集端在两个采样点之间走线性斜坡」这个假设去补中间那一拍：
    前 20 ms 发 ``command``、后 20 ms 发 ``command`` 与 ``next_command`` 的中点。
    ``next_command`` 为 None 时（执行片段的最后一个动作，下一块还没推理出来）
    退回保持。

    这个假设只在斜坡段成立。段边界、夹爪跳变处不成立；desk01_v2 的专家本来就按
    40 ms 保持，中间那一拍等于 ``command`` 而不是中点，对它用 ``linear`` 只会凭空
    引入误差。所以这是个显式开关，不是默认值。
    """
    if mode not in ACTION_INTERPOLATION_MODES:
        raise ValueError(f"unknown action interpolation mode {mode!r}")
    if mode == "hold" or next_command is None:
        return ((command, PHYSICS_STEPS_PER_ACTION),)
    return (
        (command, PHYSICS_STEPS_PER_CONTROL_TICK),
        (
            0.5 * (command + next_command),
            PHYSICS_STEPS_PER_ACTION - PHYSICS_STEPS_PER_CONTROL_TICK,
        ),
    )


__all__ = [
    "ACTION_INTERPOLATION_MODES",
    "ARM_DYNAMICS_MODES",
    "INITIAL_SETTLE_PHYSICS_STEPS",
    "PHYSICS_STEPS_PER_ACTION",
    "PHYSICS_STEPS_PER_CONTROL_TICK",
    "advance_physics",
    "apply_action_ema",
    "command_segments",
    "derive_inference_seed",
    "timing_summary",
    "utc_now",
    "validate_actions",
]
