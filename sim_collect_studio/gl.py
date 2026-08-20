"""进程级的离屏渲染互斥锁。

采集台同时可能有三处在渲染：预览线程、保存后台的审核视频渲染、以及导出。每一处都有
自己的 ``mujoco.Renderer`` 和 GL context。实测在 macOS 上多个 GL context 同时活跃会偶发
``SIGBUS``（不是每次都复现，因此不能靠"跑过一次"来判定安全）。

用一把可重入锁把所有 ``render()`` 调用串起来，代价可以忽略（一次渲染本来就要十几毫秒），
换来的是确定性。任何新增的离屏渲染路径都必须走这把锁。
"""

from __future__ import annotations

import threading

RENDER_LOCK = threading.RLock()

__all__ = ["RENDER_LOCK"]
