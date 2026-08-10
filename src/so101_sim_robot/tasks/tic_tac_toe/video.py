"""Three-camera Tic-Tac-Toe evaluation video handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

FPS = 25
VIDEO_ROLES = ("wrist", "left_rear", "right_rear")


class ThreeCameraVideoWriter:
    def __init__(self, temporary_dir: Path):
        import imageio.v2 as imageio

        temporary_dir.mkdir(parents=True, exist_ok=True)
        self.paths = {role: temporary_dir / f"{role}.mp4" for role in VIDEO_ROLES}
        self.frames = 0
        self._writers = {}
        try:
            for role, path in self.paths.items():
                self._writers[role] = imageio.get_writer(
                    path,
                    fps=FPS,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=1,
                    ffmpeg_log_level="error",
                )
        except Exception:
            self.close()
            raise

    def capture(self, env: Any) -> None:
        rendered = env.render_cameras()
        frames = {
            "wrist": rendered["wrist_camera"],
            "left_rear": rendered["overhead_left_camera"],
            "right_rear": rendered["overhead_right_camera"],
        }
        for role in VIDEO_ROLES:
            self._writers[role].append_data(frames[role])
        self.frames += 1

    def close(self) -> None:
        writers, self._writers = self._writers, {}
        first_error = None
        for writer in writers.values():
            try:
                writer.close()
            except Exception as error:  # pragma: no cover - backend-specific cleanup
                first_error = first_error or error
        if first_error is not None:
            raise first_error


def video_destination(
    output_dir: Path,
    video_prefix: Path,
    spec: dict[str, Any],
    status: str,
) -> Path:
    return output_dir / "videos" / video_prefix / status / spec["episode_id"]


__all__ = ["VIDEO_ROLES", "ThreeCameraVideoWriter", "video_destination"]
