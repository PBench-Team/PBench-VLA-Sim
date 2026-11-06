from __future__ import annotations

import pytest

from tasks.toaster_v2.layout import (
    LAYOUT_IDS,
    TOASTER_LAYOUTS,
    layout_id_for_scene,
    scene_for_layout,
    shifted_scene,
)

EXPECTED_LAYOUT_COORDINATES = {
    0: ((0.129, 0.341), (-0.116, 0.280, 0.005)),
    1: ((0.085, 0.347), (-0.148, 0.185, 0.005)),
    2: ((0.085, 0.350), (0.166, 0.164, 0.005)),
    3: ((-0.055, 0.337), (0.150, 0.263, 0.005)),
    4: ((0.028, 0.350), (0.166, 0.144, 0.005)),
}


def test_five_layouts_are_frozen_at_the_registered_poses() -> None:
    assert LAYOUT_IDS == (0, 1, 2, 3, 4)
    for layout_id, (toaster_xy, bread_box_xyz) in EXPECTED_LAYOUT_COORDINATES.items():
        scene = scene_for_layout(layout_id)
        assert scene.toaster_center_xy_m == pytest.approx(toaster_xy)
        assert scene.bread_box_center_m == pytest.approx(bread_box_xyz)
        assert layout_id_for_scene(scene) == layout_id


def test_shifted_scene_is_still_the_same_layout() -> None:
    scene = shifted_scene(4, toaster_shift_m=(0.008, -0.004))
    assert layout_id_for_scene(scene) == 4
    assert scene.toaster_center_xy_m != TOASTER_LAYOUTS[4].toaster_center_xy_m
    assert scene.bread_box_center_m == TOASTER_LAYOUTS[4].bread_box_center_m


def test_unknown_layout_is_rejected() -> None:
    with pytest.raises(KeyError):
        scene_for_layout(5)
