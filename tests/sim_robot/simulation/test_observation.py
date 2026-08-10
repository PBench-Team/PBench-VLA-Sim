from __future__ import annotations

import io

import numpy as np
from PIL import Image

from so101_sim_robot.simulation.observation import encode_image


def test_all_image_geometries_are_exact() -> None:
    source = np.zeros((30, 80, 3), dtype=np.uint8)
    source[:, :, 0] = 255
    for geometry in ("resize", "center_crop_resize", "letterbox"):
        payload, shape = encode_image(
            source,
            {
                "target_size": [32, 48],
                "geometry": geometry,
                "encoding": {"format": "png"},
            },
        )
        with Image.open(io.BytesIO(payload)) as image:
            assert image.size == (48, 32)
            assert image.mode == "RGB"
        assert shape == [32, 48, 3]
