from __future__ import annotations

import numpy as np
import pytest

import tasks.toaster_v2.replay.retarget as retarget
from tasks.toaster_v2.layout import LAYOUT_RESIDUAL_M, layout_id_for_scene, scene_for_layout
from tasks.toaster_v3.layout import LAYOUT_SHIFTS, layout_shift, scene_for_layout as v3_scene
from tasks.toaster_v3.layout import scene_for_pose
from tasks.toaster_v3.probe import pose_for_policy
from tasks.toaster_v3.pose import (
    MAX_TABLE_LOWER_M,
    MAX_TABLE_RAISE_M,
    MAX_TABLE_Z_M,
    MAX_XY_SHIFT_M,
    PoseShift,
    TABLE_Z_CANDIDATES_M,
    shift_from_fit,
    shift_from_residual,
)
from tasks.toaster_v3.residual import without_tool_residual, zero_residual


def test_residual_seed_bakes_xy_and_mean_z() -> None:
    residual = LAYOUT_RESIDUAL_M[4]
    pose = shift_from_residual(4)
    assert pose.toaster_xy_m == (round(residual["toaster"][0], 4), round(residual["toaster"][1], 4))
    assert pose.container_xy_m == (
        round(residual["container"][0], 4),
        round(residual["container"][1], 4),
    )
    expected_z = 0.5 * (residual["toaster"][2] + residual["container"][2])
    assert pose.table_z_m == round(expected_z, 4)
    assert abs(pose.table_z_m) <= MAX_TABLE_Z_M
    assert max(abs(v) for v in pose.toaster_xy_m) <= MAX_XY_SHIFT_M


def test_fit_seed_stays_inside_limits() -> None:
    pose = shift_from_fit(1)
    assert max(abs(v) for v in pose.toaster_xy_m + pose.container_xy_m) <= MAX_XY_SHIFT_M
    assert abs(pose.table_z_m) <= MAX_TABLE_Z_M


def test_round_trip_dict_and_axis_shift() -> None:
    pose = PoseShift(toaster_xy_m=(0.0045, -0.002), table_z_m=-0.003)
    clone = PoseShift.from_dict(pose.to_dict())
    assert clone == pose.rounded()
    lifted = pose.shifted("table_z", 0.008)
    assert lifted.table_z_m == 0.0
    clamped = PoseShift(toaster_xy_m=(0.050, 0.0), table_z_m=0.040).clamped()
    assert clamped.toaster_xy_m[0] == MAX_XY_SHIFT_M
    assert clamped.table_z_m == MAX_TABLE_RAISE_M
    dropped = PoseShift(table_z_m=-0.040).clamped()
    assert dropped.table_z_m == -MAX_TABLE_LOWER_M


def test_five_layouts_share_one_frozen_pose_each() -> None:
    assert tuple(LAYOUT_SHIFTS) == (0, 1, 2, 3, 4)
    assert LAYOUT_SHIFTS[0].toaster_xy_m == (-0.009, 0.006)
    assert LAYOUT_SHIFTS[0].table_z_m == pytest.approx(0.0)
    assert LAYOUT_SHIFTS[1].toaster_xy_m == (-0.003, 0.001)
    assert LAYOUT_SHIFTS[1].container_xy_m == (0.0, 0.0)
    assert LAYOUT_SHIFTS[2].toaster_xy_m == (0.0, 0.0)
    assert LAYOUT_SHIFTS[2].container_xy_m == (0.0, 0.0)
    assert LAYOUT_SHIFTS[3].toaster_xy_m == (0.002, -0.001)
    assert LAYOUT_SHIFTS[3].container_xy_m == (-0.008, -0.005)
    assert LAYOUT_SHIFTS[4].toaster_xy_m == (-0.011, 0.0)
    assert LAYOUT_SHIFTS[4].container_xy_m == (0.003, 0.003)
    for pose in LAYOUT_SHIFTS.values():
        assert pose.table_z_m == pytest.approx(0.0)
        assert pose.table_z_m <= MAX_TABLE_RAISE_M
    for layout_id, pose in LAYOUT_SHIFTS.items():
        assert pose_for_policy(layout_id, "frozen") == pose
        assert layout_shift(layout_id) == pose
        scene = v3_scene(layout_id)
        assert layout_id_for_scene(scene) == layout_id
        registered = scene_for_layout(layout_id)
        assert scene.toaster_center_xy_m[0] == pytest.approx(
            registered.toaster_center_xy_m[0] + pose.toaster_xy_m[0]
        )


def test_scene_for_pose_stays_the_same_numbered_layout() -> None:
    pose = shift_from_residual(4)
    scene = scene_for_pose(4, pose)
    assert layout_id_for_scene(scene) == 4
    assert scene.toaster_center_xy_m != scene_for_layout(4).toaster_center_xy_m
    assert scene_for_pose(2).toaster_center_xy_m == scene_for_layout(2).toaster_center_xy_m


def test_with_table_z_keeps_xy() -> None:
    pose = PoseShift(toaster_xy_m=(0.004, 0.0), container_xy_m=(0.0, 0.008))
    lowered = pose.with_table_z(-0.008)
    assert lowered.toaster_xy_m == pose.toaster_xy_m
    assert lowered.container_xy_m == pose.container_xy_m
    assert lowered.table_z_m == pytest.approx(-0.008)
    raised = pose.with_table_z(0.008)
    assert raised.table_z_m == pytest.approx(0.0)


def test_table_cannot_raise_only_lower() -> None:
    assert MAX_TABLE_RAISE_M == 0.0
    assert MAX_TABLE_Z_M == MAX_TABLE_LOWER_M == 0.020
    assert MAX_XY_SHIFT_M == 0.040
    assert TABLE_Z_CANDIDATES_M[0] == 0.0
    assert TABLE_Z_CANDIDATES_M[1] == -0.001
    assert TABLE_Z_CANDIDATES_M[-1] == -0.020
    assert 0.0 in TABLE_Z_CANDIDATES_M
    assert -0.008 in TABLE_Z_CANDIDATES_M
    assert 0.008 not in TABLE_Z_CANDIDATES_M
    assert all(value <= 0.0 for value in TABLE_Z_CANDIDATES_M)
    assert PoseShift(table_z_m=0.008).clamped().table_z_m == 0.0
    assert PoseShift().shifted("table_z", 0.004).table_z_m == 0.0


def test_slice_offset_patch_does_not_follow_or_stick() -> None:
    import tasks.toaster_v2.replay.runner as runner
    import tasks.toaster_v2.replay.retarget as retarget

    original_runner = runner.grasp_slice_offsets
    original_retarget = retarget.grasp_slice_offsets
    with without_tool_residual():
        assert runner.grasp_slice_offsets(None, None, None, None) == {}
        assert retarget.grasp_slice_offsets(None, None, None, None) == {}
        assert np.allclose(retarget.object_residual_m(0)["toaster"], 0.0)
    assert runner.grasp_slice_offsets is original_runner
    assert retarget.grasp_slice_offsets is original_retarget


def test_zero_residual_patch_does_not_stick() -> None:
    before = retarget.object_residual_m(0)
    assert float(np.linalg.norm(before["toaster"])) > 0.0
    with without_tool_residual():
        patched = retarget.object_residual_m(0)
        assert np.allclose(patched["toaster"], 0.0)
        assert np.allclose(patched["container"], 0.0)
        assert np.allclose(zero_residual(3)["toaster"], 0.0)
    after = retarget.object_residual_m(0)
    assert np.allclose(after["toaster"], before["toaster"])
    assert np.allclose(after["container"], before["container"])
