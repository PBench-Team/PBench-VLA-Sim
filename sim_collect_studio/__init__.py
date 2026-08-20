"""SO101 仿真遥操采集台。

浏览器里手选任务、四路视角对照、人工决定开始/结束/保存的 MuJoCo 遥操数据采集工具。
**不做任何自动判据** —— 成功与否由人判定；录制先落原始 episode 库，导出是独立的只读步骤。
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
