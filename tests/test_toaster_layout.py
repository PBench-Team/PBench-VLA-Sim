from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasks.assets.toaster.model import (
    BREAD_BOX_PART_LOCAL_CENTER_X_M,
    BREAD_BOX_PARTS,
    ToasterScene,
    toaster_initial_bread_pose,
)
from tasks.toaster.environment import make_env
from tasks.toaster.layout import (
    LAYOUT_IDS,
    LAYOUT_MATCH_TOLERANCE_M,
    MAX_OBJECT_SHIFT_M,
    layout_id_for_scene,
    sample_scene,
    scene_for_layout,
    shifted_scene,
)


# Registered against the toaster_v21 real dataset; see the note in
# tasks/toaster/layout.py and the evidence directory it points at.
EXPECTED_LAYOUT_COORDINATES = {
    0: ((0.124, 0.331), (-0.116, 0.270, 0.005)),
    1: ((0.070, 0.342), (-0.128, 0.165, 0.005)),
    2: ((0.075, 0.330), (0.166, 0.144, 0.005)),
    3: ((-0.045, 0.327), (0.140, 0.243, 0.005)),
    4: ((0.028, 0.330), (0.166, 0.144, 0.005)),
}


def test_numbered_layouts_follow_the_reference_image_order() -> None:
    assert LAYOUT_IDS == (0, 1, 2, 3, 4)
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
        4,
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


@pytest.mark.parametrize("layout_id", [-1, 5, True, "0", None])
def test_unknown_layout_ids_are_rejected(layout_id: object) -> None:
    with pytest.raises(KeyError, match="unknown toaster layout"):
        scene_for_layout(layout_id)  # type: ignore[arg-type]


def test_a_shifted_scene_moves_only_what_it_was_asked_to():
    base = scene_for_layout(1)
    scene = shifted_scene(
        1, toaster_shift_m=(0.010, -0.004), container_shift_m=(-0.016, 0.016)
    )
    assert scene.toaster_center_xy_m == pytest.approx(
        (base.toaster_center_xy_m[0] + 0.010, base.toaster_center_xy_m[1] - 0.004)
    )
    assert scene.bread_box_center_m == pytest.approx(
        (
            base.bread_box_center_m[0] - 0.016,
            base.bread_box_center_m[1] + 0.016,
            base.bread_box_center_m[2],
        )
    )
    # translation only: the warp carries no object rotation, and the table
    # height is not a perturbation axis
    assert scene.toaster_yaw_rad == base.toaster_yaw_rad
    assert scene.bread_box_yaw_rad == base.bread_box_yaw_rad


@pytest.mark.parametrize("layout_id", LAYOUT_IDS)
def test_a_sampled_scene_stays_inside_its_window_and_keeps_its_layout(layout_id):
    rng = np.random.default_rng(20260828)
    base = scene_for_layout(layout_id)
    for _ in range(64):
        scene, shifts = sample_scene(layout_id, rng)
        for axis in (0, 1):
            assert abs(shifts["toaster"][axis]) <= MAX_OBJECT_SHIFT_M
            assert abs(shifts["container"][axis]) <= MAX_OBJECT_SHIFT_M
            assert scene.toaster_center_xy_m[axis] == pytest.approx(
                base.toaster_center_xy_m[axis] + shifts["toaster"][axis]
            )
            assert scene.bread_box_center_m[axis] == pytest.approx(
                base.bread_box_center_m[axis] + shifts["container"][axis]
            )
        assert layout_id_for_scene(scene) == layout_id


def test_the_closest_pair_of_layouts_survives_the_worst_legal_shift():
    """layout2 and layout4 are 47 mm apart - the sampler must not cross over.

    They are the same scene with the toaster moved, so the container and the
    toaster's y are identical and only the toaster's x separates them.  A draw
    at the window's edge, aimed straight at the neighbour, is the worst case.
    """

    gap = (
        scene_for_layout(2).toaster_center_xy_m[0]
        - scene_for_layout(4).toaster_center_xy_m[0]
    )
    assert gap > 2.0 * MAX_OBJECT_SHIFT_M
    for layout_id, toward in ((2, -1.0), (4, 1.0)):
        worst = shifted_scene(
            layout_id,
            toaster_shift_m=(toward * MAX_OBJECT_SHIFT_M, MAX_OBJECT_SHIFT_M),
            container_shift_m=(MAX_OBJECT_SHIFT_M, MAX_OBJECT_SHIFT_M),
        )
        assert layout_id_for_scene(worst) == layout_id


def test_sampling_can_hold_one_object_still():
    rng = np.random.default_rng(7)
    scene, shifts = sample_scene(2, rng, objects=("container",))
    assert shifts["toaster"] == (0.0, 0.0)
    assert scene.toaster_center_xy_m == scene_for_layout(2).toaster_center_xy_m
    assert shifts["container"] != (0.0, 0.0)
    with pytest.raises(ValueError, match="unknown toaster scene objects"):
        sample_scene(2, rng, objects=("bread",))


def test_a_scene_too_far_from_every_anchor_is_still_rejected():
    far = shifted_scene(0, toaster_shift_m=(0.0, LAYOUT_MATCH_TOLERANCE_M + 0.001))
    with pytest.raises(KeyError, match="over the"):
        layout_id_for_scene(far)
    turned = ToasterScene(
        toaster_center_xy_m=scene_for_layout(0).toaster_center_xy_m,
        toaster_yaw_rad=0.05,
        bread_box_center_m=scene_for_layout(0).bread_box_center_m,
    )
    with pytest.raises(KeyError):
        layout_id_for_scene(turned)
