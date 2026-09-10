"""四个任务共用的控制与录制节拍。

物理步长 1 ms，``SUBSTEPS`` 个物理步为一个控制拍。专家每
``ACTION_HOLD_CONTROL_TICKS`` 个控制拍换一次 ``data.ctrl``，录制器每
``CONTROL_TICKS_PER_SAMPLE`` 个控制拍写一帧数据集，两者互相独立。
"""

from __future__ import annotations

SUBSTEPS = 20  # 0.001 * 20 = 50 Hz control
ACTION_HOLD_CONTROL_TICKS = 1  # 20 ms 下发
CONTROL_TICKS_PER_SAMPLE = 2  # 40 ms 录制
DATASET_FPS = 25

__all__ = [
    "ACTION_HOLD_CONTROL_TICKS",
    "CONTROL_TICKS_PER_SAMPLE",
    "DATASET_FPS",
    "SUBSTEPS",
]
