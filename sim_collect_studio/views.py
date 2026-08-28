"""四路实时预览的离屏渲染。

前三路 ``wrist`` / ``left_rear`` / ``right_rear`` 就是最终落盘的数据集相机，所见即所得；
第四路 ``free`` 是可自由旋转缩放的操作辅助视角，**不进数据集**。

为什么渲染要单开一个线程：本机实测 ``mujoco.Renderer.render()`` 在 macOS 上有约 14 ms
的固定开销（``glReadPixels`` 同步），**与分辨率几乎无关**，四路一轮 50 ms 以上，直接放进
25 Hz 控制环（每拍 40 ms）必然溢出；而 40 个 ``mj_step`` 只要 0.9 ms。所以控制环只负责把
``qpos`` / ``qvel`` 快照发布到共享槽位，预览线程用**自己的** ``MjData`` 和 ``Renderer``
自由跑（约 20 Hz），两边互不阻塞。

线程约束：MuJoCo 的 GL context 与创建它的线程绑定，因此 ``Renderer`` 在预览线程内部创建
和销毁；HTTP handler 只在锁下读 :meth:`latest_jpeg` 拿最近一帧字节。
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import cv2
import mujoco
import numpy as np

from sim_collect_studio.gl import RENDER_LOCK
from tasks.common.scene_base import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    THIRD_PERSON_CAMERA_NAMES,
    WRIST_CAMERA_NAME,
    WRIST_NEAR_CLIP_M,
    set_scene_near_clip,
)


# 预览的三路固定相机 role 名沿用数据集的 role 命名（left_rear / right_rear 对齐真机）。
DATASET_ROLES = ("wrist", "left_rear", "right_rear")
FREE_ROLE = "free"
PREVIEW_ROLES = (*DATASET_ROLES, FREE_ROLE)

_FIXED_CAMERA_BY_ROLE = {
    "wrist": WRIST_CAMERA_NAME,
    "left_rear": THIRD_PERSON_CAMERA_NAMES["left"],
    "right_rear": THIRD_PERSON_CAMERA_NAMES["right"],
}

# 预览默认就用数据集分辨率 640x480 —— 界面里看到的与最终落盘的是同一张图。
#
# 提高分辨率几乎不要钱：本机实测四路一轮（渲染 + JPEG 编码）
#   320x240 q70  43.1 ms（microwave）/ 46.2 ms（toaster）
#   640x480 q92  46.1 ms（microwave）/ 48.5 ms（toaster）
# 即 4 倍像素只多花约 7%（预览从 ~22 Hz 降到 ~21 Hz），因为耗时由每次 render 的固定
# 开销（glReadPixels 同步）主导，不是光栅化。本机带宽约 3 MB/s，走 localhost 无压力。
#
# 640x480 同时是硬上限：场景 XML 里 `<global offwidth/offheight>` 就是这个尺寸，
# 再往上 mujoco.Renderer 会直接抛错。
PREVIEW_WIDTH = CAMERA_WIDTH
PREVIEW_HEIGHT = CAMERA_HEIGHT
PREVIEW_JPEG_QUALITY = 92
PREVIEW_TARGET_FPS = 20.0

# 机器弱或走局域网时可以调低，例如 SO101_STUDIO_PREVIEW_HEIGHT=360。
PREVIEW_HEIGHT = int(os.environ.get("SO101_STUDIO_PREVIEW_HEIGHT", PREVIEW_HEIGHT))
PREVIEW_WIDTH = round(PREVIEW_HEIGHT * CAMERA_WIDTH / CAMERA_HEIGHT)
PREVIEW_JPEG_QUALITY = int(
    os.environ.get("SO101_STUDIO_PREVIEW_QUALITY", PREVIEW_JPEG_QUALITY)
)

# free 视角的默认机位：从机器人正后方略微俯视整张桌面。
FREE_DEFAULT_AZIMUTH_DEG = 90.0
FREE_DEFAULT_ELEVATION_DEG = -25.0
FREE_DEFAULT_DISTANCE_M = 1.0
FREE_DEFAULT_LOOKAT_M = (0.0, 0.20, 0.05)

FREE_MIN_DISTANCE_M = 0.15
FREE_MAX_DISTANCE_M = 3.0
FREE_MIN_ELEVATION_DEG = -89.0
FREE_MAX_ELEVATION_DEG = 89.0


class PreviewService:
    """在独立线程里把四个视角渲染成 JPEG，供浏览器按单帧轮询取用。"""

    def __init__(
        self,
        model: Any,
        *,
        width: int = PREVIEW_WIDTH,
        height: int = PREVIEW_HEIGHT,
        quality: int = PREVIEW_JPEG_QUALITY,
        target_fps: float = PREVIEW_TARGET_FPS,
    ) -> None:
        self.model = model
        # 场景 XML 的 offscreen framebuffer 就是 CAMERA_WIDTH x CAMERA_HEIGHT，
        # 超了 mujoco.Renderer 会抛一段很难读的错，这里提前钳住并说清楚。
        self.width = min(int(width), int(model.vis.global_.offwidth))
        self.height = min(int(height), int(model.vis.global_.offheight))
        self.clamped = (self.width, self.height) != (int(width), int(height))
        self.quality = int(np.clip(int(quality), 1, 100))
        self.period = 1.0 / float(target_fps)

        self._lock = threading.Lock()
        self._latest: dict[str, bytes] = {}
        self._snapshot: tuple[np.ndarray, np.ndarray, float] | None = None
        self._camera = {
            "azimuth": FREE_DEFAULT_AZIMUTH_DEG,
            "elevation": FREE_DEFAULT_ELEVATION_DEG,
            "distance": FREE_DEFAULT_DISTANCE_M,
        }
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.render_hz = 0.0
        self.error: str | None = None

    # ---------- 生命周期 ----------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="studio-preview", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)
        with self._lock:
            self._latest = {}
            self._snapshot = None

    # ---------- 仿真线程侧 ----------
    def publish(self, data: Any) -> None:
        """由仿真线程调用，发布最新状态快照。只做两次数组拷贝，开销可忽略。"""
        snapshot = (data.qpos.copy(), data.qvel.copy(), float(data.time))
        with self._lock:
            self._snapshot = snapshot

    # ---------- HTTP 线程侧 ----------
    def latest_jpeg(self, role: str) -> bytes | None:
        with self._lock:
            return self._latest.get(role)

    def nudge_free_camera(
        self,
        *,
        d_azimuth: float = 0.0,
        d_elevation: float = 0.0,
        d_distance: float = 0.0,
    ) -> dict[str, float]:
        """按增量调整 free 视角，返回调整后的机位参数。"""
        with self._lock:
            camera = self._camera
            camera["azimuth"] = (camera["azimuth"] + float(d_azimuth)) % 360.0
            camera["elevation"] = float(
                np.clip(
                    camera["elevation"] + float(d_elevation),
                    FREE_MIN_ELEVATION_DEG,
                    FREE_MAX_ELEVATION_DEG,
                )
            )
            # 缩放按比例走，远近手感一致。
            camera["distance"] = float(
                np.clip(
                    camera["distance"] * (1.0 + float(d_distance)),
                    FREE_MIN_DISTANCE_M,
                    FREE_MAX_DISTANCE_M,
                )
            )
            return dict(camera)

    def reset_free_camera(self) -> dict[str, float]:
        with self._lock:
            self._camera = {
                "azimuth": FREE_DEFAULT_AZIMUTH_DEG,
                "elevation": FREE_DEFAULT_ELEVATION_DEG,
                "distance": FREE_DEFAULT_DISTANCE_M,
            }
            return dict(self._camera)

    def free_camera_state(self) -> dict[str, float]:
        with self._lock:
            return dict(self._camera)

    # ---------- 预览线程 ----------
    def _run(self) -> None:
        try:
            data = mujoco.MjData(self.model)
            with RENDER_LOCK:
                renderer = mujoco.Renderer(
                    self.model, height=self.height, width=self.width
                )
        except Exception as error:  # noqa: BLE001 - 报给前端，不让线程静默死掉
            with self._lock:
                self.error = f"预览渲染器启动失败：{error}"
            return

        option = mujoco.MjvOption()
        # 与 TaskCameraRenderer 一致：隐藏碰撞体。
        option.geomgroup[3] = 0
        free_camera = mujoco.MjvCamera()
        free_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        free_camera.lookat[:] = FREE_DEFAULT_LOOKAT_M

        rendered = 0
        last_stat = time.perf_counter()
        try:
            while not self._stop.is_set():
                started = time.perf_counter()
                with self._lock:
                    snapshot = self._snapshot
                    camera_state = dict(self._camera)
                if snapshot is None:
                    time.sleep(self.period)
                    continue

                qpos, qvel, sim_time = snapshot
                data.qpos[:] = qpos
                data.qvel[:] = qvel
                data.time = sim_time
                mujoco.mj_forward(self.model, data)

                free_camera.azimuth = camera_state["azimuth"]
                free_camera.elevation = camera_state["elevation"]
                free_camera.distance = camera_state["distance"]

                frames: dict[str, bytes] = {}
                with RENDER_LOCK:
                    for role in PREVIEW_ROLES:
                        camera: Any = (
                            free_camera
                            if role == FREE_ROLE
                            else _FIXED_CAMERA_BY_ROLE[role]
                        )
                        renderer.update_scene(
                            data, camera=camera, scene_option=option
                        )
                        if role == "wrist":
                            set_scene_near_clip(renderer.scene, WRIST_NEAR_CLIP_M)
                        frames[role] = self._encode(renderer.render())

                rendered += 1
                now = time.perf_counter()
                if now - last_stat >= 1.0:
                    self.render_hz = rendered / (now - last_stat)
                    rendered, last_stat = 0, now

                with self._lock:
                    self._latest = frames

                delay = self.period - (time.perf_counter() - started)
                if delay > 0:
                    time.sleep(delay)
        except Exception as error:  # noqa: BLE001
            with self._lock:
                self.error = f"预览渲染异常：{error}"
        finally:
            with RENDER_LOCK:
                renderer.close()

    def _encode(self, rgb: np.ndarray) -> bytes:
        ok, buffer = cv2.imencode(
            ".jpg",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), self.quality],
        )
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        return buffer.tobytes()


__all__ = [
    "DATASET_ROLES",
    "FREE_ROLE",
    "PREVIEW_ROLES",
    "PreviewService",
]
