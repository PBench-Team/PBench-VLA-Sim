"""采集台的路径常量。

episode 库是**跨会话持久**的原始素材，不是单次迭代产物，所以不带
``YYYYMMDDHHmm_<description>`` 时间戳；它挂在 ``artifacts/tasks/<family>/teleop_studio/``
下，``<family>`` 与 ``tasks/`` 下的任务目录名一致。导出的数据集仍严格落到
``artifacts/datasets/sim/<family>/YYYYMMDDHHmm_<name>/``。
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
STATIC = PACKAGE_ROOT / "static"

# so101-vla-project/sim_collect_studio/paths.py -> 工作区根
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
ARTIFACTS = WORKSPACE_ROOT / "artifacts"


def studio_root(family: str) -> Path:
    """某个任务族的采集台数据根目录。"""
    return ARTIFACTS / "tasks" / family / "teleop_studio"


def staging_root(family: str) -> Path:
    """正在录制或异常中断后留下的暂存目录。"""
    return studio_root(family) / "staging"


def library_root(family: str) -> Path:
    """已保存的原始 episode。"""
    return studio_root(family) / "library"


def trash_root(family: str) -> Path:
    """可恢复的标废 episode。"""
    return studio_root(family) / "trash"


def dataset_root(family: str, name: str, timestamp: str) -> Path:
    """导出的 LeRobot v2.1 数据集目录。"""
    return ARTIFACTS / "datasets" / "sim" / family / f"{timestamp}_{name}"


__all__ = [
    "ARTIFACTS",
    "PACKAGE_ROOT",
    "STATIC",
    "WORKSPACE_ROOT",
    "dataset_root",
    "library_root",
    "staging_root",
    "studio_root",
    "trash_root",
]
