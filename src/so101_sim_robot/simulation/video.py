"""Task-independent three-camera composite evaluation video."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from so101_sim_robot.simulation.visualization import CameraView, compose_frame

FPS = 25
TILE_WIDTH = 320
TILE_HEIGHT = 240
VIDEO_LAYOUT = "wrist_left_rear_right_rear_horizontal_v1"
VIDEO_ROLES = ("wrist", "left_rear", "right_rear")
CAMERA_KEYS = {
    "wrist": "wrist_camera",
    "left_rear": "overhead_left_camera",
    "right_rear": "overhead_right_camera",
}
VIDEO_CONTRACT = {
    "layout": VIDEO_LAYOUT,
    "roles": list(VIDEO_ROLES),
    "files_per_episode": 1,
    "container": "mp4",
    "fps": FPS,
    "tile_size": [TILE_HEIGHT, TILE_WIDTH],
}


def compose_video_frame(rendered: Mapping[str, Any]) -> np.ndarray:
    missing = [key for key in CAMERA_KEYS.values() if key not in rendered]
    if missing:
        raise ValueError(f"rendered cameras are missing: {missing}")
    return compose_frame(
        [
            CameraView(role, np.asarray(rendered[CAMERA_KEYS[role]]))
            for role in VIDEO_ROLES
        ],
        tile_w=TILE_WIDTH,
        tile_h=TILE_HEIGHT,
    )


class CompositeVideoWriter:
    def __init__(self, path: Path):
        import imageio.v2 as imageio

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.frames = 0
        self._writer = imageio.get_writer(
            path,
            fps=FPS,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="error",
        )

    def capture(self, env: Any) -> None:
        self._writer.append_data(compose_video_frame(env.render_cameras()))
        self.frames += 1

    def close(self) -> None:
        self._writer.close()


def video_destination(
    output_dir: Path,
    video_prefix: Path,
    spec: dict[str, Any],
    status: str,
) -> Path:
    return output_dir / "videos" / video_prefix / status / f"{spec['episode_id']}.mp4"


__all__ = [
    "VIDEO_CONTRACT",
    "VIDEO_LAYOUT",
    "VIDEO_ROLES",
    "CompositeVideoWriter",
    "compose_video_frame",
    "video_destination",
]
