from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasks.assets.toaster.model import (
    BREAD_BOX_PART_LOCAL_CENTER_X_M,
    BREAD_BOX_PARTS,
    toaster_initial_bread_pose,
)
from tasks.toaster.environment import make_env
from tasks.toaster.layout import (
    LAYOUT_IDS,
    layout_id_for_scene,
    scene_for_layout,
)


# Registered against the toaster_v21 real dataset; see the note in
# tasks/toaster/layout.py and the evidence directory it points at.
EXPECTED_LAYOUT_COORDINATES = {
    0: ((0.124, 0.331), (-0.116, 0.270, 0.005)),
    1: ((0.070, 0.342), (-0.128, 0.165, 0.005)),
    2: ((0.075, 0.330), (0.166, 0.144, 0.005)),
    3: ((-0.045, 0.327), (0.140, 0.243, 0.005)),
}


def test_numbered_layouts_follow_the_reference_image_order() -> None:
    assert LAYOUT_IDS == (0, 1, 2, 3)
    for layout_id, (toaster_xy, bread_box_xyz) in EXPECTED_LAYOUT_COORDINATES.items():
        scene = scene_for_layout(layout_id)
        assert scene.toaster_center_xy_m == toaster_xy
        assert scene.bread_box_center_m == bread_box_xyz
        assert scene.toaster_yaw_rad == 0.0
        assert scene.bread_box_yaw_rad == pytest.approx(np.pi / 2.0)


def test_numbered_layout_lookup_is_bidirectional() -> None:
    assert [layout_id_for_scene(scene_for_layout(item)) for item in LAYOUT_IDS] == [
        0,
        1,
        2,
        3,
    ]


@pytest.mark.parametrize("layout_id", LAYOUT_IDS)
def test_each_layout_compiles_with_one_connected_bread_box_assembly(
    layout_id: int,
) -> None:
    scene = scene_for_layout(layout_id)
    env = make_env(scene=scene)
    try:
        assembly = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster_bread_box_assembly"
        )
        assert assembly >= 0
        assert np.allclose(env.data.xpos[assembly], scene.bread_box_center_m)

        for side in ("left", "right"):
            bread = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_BODY, f"toaster_bread_{side}"
            )
            expected_position, expected_quaternion = toaster_initial_bread_pose(
                scene, side
            )
            assert np.allclose(env.data.xpos[bread], expected_position)
            joint = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_JOINT, f"toaster_bread_{side}_free"
            )
            address = int(env.model.jnt_qposadr[joint])
            assert np.allclose(
                env.data.qpos[address + 3 : address + 7], expected_quaternion
            )
            top_axis = env.data.xmat[bread].reshape(3, 3)[:, 2]
            assert top_axis[1] < 0.0
            assert top_axis[2] > 0.0

        for side, expected_center in (
            ("left", scene.bread_box_left_center_m),
            ("right", scene.bread_box_right_center_m),
        ):
            body = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"toaster_bread_box_{side}",
            )
            assert int(env.model.body_parentid[body]) == assembly
            assert np.allclose(env.data.xpos[body], expected_center)
    finally:
        env.close()


def test_bread_box_halves_keep_the_cad_interlock_overlap() -> None:
    center_distance = (
        BREAD_BOX_PART_LOCAL_CENTER_X_M["right"]
        - BREAD_BOX_PART_LOCAL_CENTER_X_M["left"]
    )
    half_width_sum = BREAD_BOX_PARTS["left"][2] + BREAD_BOX_PARTS["right"][2]
    assert center_distance == pytest.approx(0.0485395)
    assert half_width_sum - center_distance == pytest.approx(0.002921)


@pytest.mark.parametrize("layout_id", [-1, 4, True, "0", None])
def test_unknown_layout_ids_are_rejected(layout_id: object) -> None:
    with pytest.raises(KeyError, match="unknown toaster layout"):
        scene_for_layout(layout_id)  # type: ignore[arg-type]
