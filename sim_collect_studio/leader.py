"""leader 输入源：物理 SO101 主动臂，以及无硬件时用的 FakeLeader。

两者都满足同一个鸭子类型：``connect()`` / ``disconnect()`` / ``get_action() -> dict``，
读数单位与 LeRobot 一致（前 5 关节 degree、夹爪 0–100 百分比），由
``tasks.common.leader_map.LeaderActionMapper`` 换算成仿真弧度。
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

from tasks.common.leader_map import LEADER_MOTOR_NAMES

DEFAULT_LEADER_ID = "so101_leader"

# 默认 **0**：仿真与真机的 wrist_roll 零位和转轴是同一个，不需要任何偏置。
#
# 证据（`tests/test_sim_studio_wrist_alignment.py` 把它钉成回归测试）：
#   * MuJoCo `so101.xml` 里 body `gripper` 的 pos/quat，与真机 URDF
#     `so101_new_calib.urdf` 里 `wrist_roll` 关节的 origin xyz/rpy 完全相同
#     （姿态差 0.0003°），两边都绕该系的局部 z 轴转；
#   * 同一组弧度关节角喂给两套模型，TCP 姿态差 < 0.001°，在 wrist_roll = 0 / ±90°
#     处都成立；
#   * 真机 collect-studio 的 leader → follower 直通下发，**不加任何腕部偏置**。
#
# 旧辅助实现中的默认值是 -90，
# 其 docstring 只说"沿用之前的 convert_leader_action"，没有物理依据。沿用它会让
# 同一个 leader 姿态在仿真里比真机从动臂多转 90°，采出来的数据腕部角度系统性错位。
# 这个参数仍然可配，但那是给"leader 本身装配/标定异常"的特例用的，不是常态。
DEFAULT_WRIST_ROLL_OFFSET_DEG = 0.0


class LeaderSource(Protocol):
    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def get_action(self) -> dict[str, float]: ...


@dataclass(frozen=True)
class LeaderPortDiagnostic:
    """Structured diagnosis for a requested leader serial path."""

    kind: str
    message: str
    recovery_hint: str = ""


def _permission_recovery_hint(port: str) -> str:
    return (
        "The device exists but the current user cannot open it.\n"
        "Fix the port permissions in another terminal, then retry here:\n"
        f"  sudo chmod 666 {port}\n"
        "Run 'lerobot-find-port' if you want to confirm the current device path.\n"
        "Or add your user to the serial-access group used by your distro."
    )


def diagnose_leader_port(port: str) -> LeaderPortDiagnostic:
    """Inspect a leader serial path without importing LeRobot."""
    if not os.path.exists(port):
        return LeaderPortDiagnostic(
            kind="not_found",
            message=f"Serial device '{port}' was not found.",
            recovery_hint=(
                "Check the USB connection and run 'lerobot-find-port' to locate the arm."
            ),
        )
    if not os.access(port, os.R_OK | os.W_OK):
        return LeaderPortDiagnostic(
            kind="permission_denied",
            message=(
                f"Serial device '{port}' exists but is not readable and writable "
                "by this user."
            ),
            recovery_hint=_permission_recovery_hint(port),
        )
    return LeaderPortDiagnostic(
        kind="ok", message=f"Serial device '{port}' looks accessible."
    )


def format_leader_connection_error(port: str, error: Exception) -> str:
    """Format a connection failure with a concrete recovery hint."""
    details = str(error).strip() or type(error).__name__
    lower_details = details.lower()
    if "permission denied" in lower_details:
        diagnostic = LeaderPortDiagnostic(
            kind="permission_denied",
            message=(
                f"Serial device '{port}' rejected the connection with a permission error."
            ),
            recovery_hint=_permission_recovery_hint(port),
        )
    elif "no such file" in lower_details or "could not connect on port" in lower_details:
        diagnostic = LeaderPortDiagnostic(
            kind="not_found",
            message=f"Serial device '{port}' could not be opened.",
            recovery_hint=(
                "Check the USB connection and run 'lerobot-find-port' to locate the arm."
            ),
        )
    else:
        diagnostic = diagnose_leader_port(port)

    message = f"Failed to connect on {port}: {details}"
    if diagnostic.kind != "ok":
        message += f"\n{diagnostic.message}"
    if diagnostic.recovery_hint:
        message += f"\n{diagnostic.recovery_hint}"
    return message


def _make_so101_leader(port: str, leader_id: str) -> LeaderSource:
    """Create the physical leader with imports delayed behind the teleop extra."""
    from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
    from lerobot.teleoperators.so_leader.so_leader import SO101Leader

    return SO101Leader(
        SO101LeaderConfig(port=port, use_degrees=True, id=leader_id)
    )


class FakeLeader:
    """正弦扫掠的假 leader，用于没插硬件时跑通采集台全链路。

    幅度刻意保守，落在 SO101 各关节量程内侧，映射后不会长期贴着限位。
    """

    # (中心值, 幅度, 周期秒)，前 5 项单位 degree，夹爪单位百分比。
    _WAVES = (
        (0.0, 25.0, 8.0),
        (-70.0, 20.0, 11.0),
        (60.0, 20.0, 9.0),
        (40.0, 25.0, 7.0),
        (0.0, 30.0, 13.0),
        (50.0, 45.0, 5.0),
    )

    def __init__(self, *, period_scale: float = 1.0) -> None:
        self.period_scale = float(period_scale)
        self._t0 = time.monotonic()
        self.connected = False

    def connect(self) -> None:
        self._t0 = time.monotonic()
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def get_action(self) -> dict[str, float]:
        elapsed = time.monotonic() - self._t0
        action: dict[str, float] = {}
        for name, (center, amplitude, period) in zip(
            LEADER_MOTOR_NAMES, self._WAVES, strict=True
        ):
            phase = 2.0 * math.pi * elapsed / (period * self.period_scale)
            action[f"{name}.pos"] = center + amplitude * math.sin(phase)
        return action


def open_leader(
    *,
    fake: bool = False,
    port: str | None = None,
    leader_id: str = DEFAULT_LEADER_ID,
) -> LeaderSource:
    """连接一个 leader 输入源；失败时抛出带恢复建议的 ``RuntimeError``。"""
    if fake:
        source: Any = FakeLeader()
        source.connect()
        return source

    if not port:
        raise RuntimeError("请填写 leader 串口路径，或勾选「假 leader」")

    diagnostic = diagnose_leader_port(port)
    if diagnostic.kind != "ok":
        raise RuntimeError(
            "\n".join(
                part
                for part in (diagnostic.message, diagnostic.recovery_hint)
                if part
            )
        )

    source = _make_so101_leader(port, leader_id)
    try:
        source.connect()
    except Exception as error:  # noqa: BLE001 - 转成带恢复提示的用户可读信息
        raise RuntimeError(format_leader_connection_error(port, error)) from error
    return source


__all__ = [
    "DEFAULT_LEADER_ID",
    "DEFAULT_WRIST_ROLL_OFFSET_DEG",
    "FakeLeader",
    "LeaderPortDiagnostic",
    "LeaderSource",
    "diagnose_leader_port",
    "format_leader_connection_error",
    "open_leader",
]
