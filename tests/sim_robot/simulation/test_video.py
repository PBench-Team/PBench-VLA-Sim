from __future__ import annotations

import numpy as np
import pytest

from so101_sim_robot.simulation.video import (
    TILE_HEIGHT,
    TILE_WIDTH,
    VIDEO_LAYOUT,
    compose_video_frame,
)
from so101_sim_robot.simulation.visualization import CameraView, compose_frame


def test_three_camera_frame_is_composed_in_role_order() -> None:
    rendered = {
        "wrist_camera": np.full((480, 640, 3), (255, 0, 0), dtype=np.uint8),
        "overhead_left_camera": np.full(
            (480, 640, 3),
            (0, 255, 0),
            dtype=np.uint8,
        ),
        "overhead_right_camera": np.full(
            (480, 640, 3),
            (0, 0, 255),
            dtype=np.uint8,
        ),
    }
    frame = compose_video_frame(rendered)
    assert frame.shape == (TILE_HEIGHT, TILE_WIDTH * 3 + 4, 3)
    assert tuple(frame[120, 160]) == (255, 0, 0)
    assert tuple(frame[120, 482]) == (0, 255, 0)
    assert tuple(frame[120, 804]) == (0, 0, 255)
    assert np.all(frame[:, TILE_WIDTH : TILE_WIDTH + 2] == 60)
    assert np.all(frame[:, TILE_WIDTH * 2 + 2 : TILE_WIDTH * 2 + 4] == 60)
    assert VIDEO_LAYOUT == "wrist_left_rear_right_rear_horizontal_v1"


def test_frame_composer_converts_float_and_appends_info_bar() -> None:
    frame = compose_frame(
        [CameraView("camera", np.full((2, 2, 3), 0.5, dtype=np.float32))],
        tile_w=100,
        tile_h=20,
        step=7,
        reward=0.25,
        success=True,
    )
    assert frame.shape == (48, 100, 3)
    assert frame.dtype == np.uint8
    assert tuple(frame[19, 99]) == (127, 127, 127)
    assert np.any(frame[20:] != 20)


def test_composite_rejects_missing_camera() -> None:
    with pytest.raises(ValueError, match="overhead_right_camera"):
        compose_video_frame(
            {
                "wrist_camera": np.zeros((10, 10, 3), dtype=np.uint8),
                "overhead_left_camera": np.zeros((10, 10, 3), dtype=np.uint8),
            }
        )
