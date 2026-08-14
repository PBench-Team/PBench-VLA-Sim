from __future__ import annotations

import io

import numpy as np
from PIL import Image

from so101_sim_robot.simulation.observation import ObservationBuilder, encode_image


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


def test_observation_builder_can_emit_joint_and_eef_states() -> None:
    class Data:
        qpos = np.array([1, 2, 3, 4, 5, 0.25], dtype=np.float64)

    class Env:
        data = Data()
        model = object()

    class Arm:
        qadr = np.arange(6)

    class EefHelper:
        def pose_from_data(self, data, gripper):
            return np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, gripper])

    builder = ObservationBuilder.__new__(ObservationBuilder)
    builder.env = Env()
    builder.arm = Arm()
    builder.state_names = ("joint_position", "eef_pose")
    builder.state_name = "joint_position"
    builder._eef_helper = EefHelper()
    builder._previous_rpy = None
    states = builder._states()
    assert list(states) == ["joint_position", "eef_pose"]
    assert np.array_equal(states["joint_position"], Data.qpos.astype(np.float32))
    assert states["eef_pose"].shape == (7,)
