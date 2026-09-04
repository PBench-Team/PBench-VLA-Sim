"""轨道相机录像器：把一段仿真渲染成 mp4（无 ffmpeg 时退回 gif）。

只用于探针和人工验收视频；数据集视频由 tasks/common/recorder.py 的
LeRobotV21Writer 负责，两者不要混用。
"""

from __future__ import annotations

from pathlib import Path

import imageio
import mujoco
import numpy as np

from tasks.common.scene_base import make_renderer

__all__ = ["Recorder"]


class Recorder:
    def __init__(self, model, lookat, distance, azimuth, elevation,
                 w=640, h=480, every=2):
        self.renderer = make_renderer(model, height=h, width=w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance = distance
        self.cam.azimuth = azimuth
        self.cam.elevation = elevation
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0  # hide collision geoms
        self.frames: list[np.ndarray] = []
        self.every = every
        self._i = 0

    def capture(self, data):
        if self._i % self.every == 0:
            self.renderer.update_scene(data, camera=self.cam,
                                       scene_option=self.opt)
            self.frames.append(self.renderer.render())
        self._i += 1

    def save(self, path: Path, fps: int = 25):
        path = Path(path)
        try:
            imageio.mimsave(path.with_suffix(".mp4"), self.frames, fps=fps,
                            codec="libx264", quality=7)
            out = path.with_suffix(".mp4")
        except Exception as e:  # no ffmpeg -> gif
            print("mp4 failed:", e, "-> gif")
            imageio.mimsave(path.with_suffix(".gif"), self.frames[::2],
                            duration=2 / fps)
            out = path.with_suffix(".gif")
        print(f"saved {out} ({len(self.frames)} frames)")
        return out
