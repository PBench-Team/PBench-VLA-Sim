"""DESK01 right-rear evaluation video handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

RIGHT_REAR_CAMERA = "overhead_right_cam"
VIDEO_SIZE = (640, 480)
FPS = 25


class RightRearVideoWriter:
    def __init__(self, model: Any, path: Path):
        import imageio.v2 as imageio
        import mujoco

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.frames = 0
        self._renderer = mujoco.Renderer(
            model,
            height=VIDEO_SIZE[1],
            width=VIDEO_SIZE[0],
        )
        self._option = mujoco.MjvOption()
        self._option.geomgroup[3] = 0
        try:
            self._writer = imageio.get_writer(
                path,
                fps=FPS,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
        except Exception:
            self._renderer.close()
            raise

    def capture(self, data: Any) -> None:
        self._renderer.update_scene(
            data,
            camera=RIGHT_REAR_CAMERA,
            scene_option=self._option,
        )
        self._writer.append_data(self._renderer.render().copy())
        self.frames += 1

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            self._renderer.close()


def video_destination(
    output_dir: Path,
    video_prefix: Path,
    spec: dict,
    status: str,
) -> Path:
    return output_dir / "videos" / video_prefix / status / f"{spec['episode_id']}.mp4"


__all__ = ["RightRearVideoWriter", "video_destination"]
