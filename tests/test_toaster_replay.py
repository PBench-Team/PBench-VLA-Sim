"""Contract tests for the real-clip replay expert."""

from __future__ import annotations

import numpy as np
import pytest

from tasks.assets.toaster.model import ToasterScene
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.toaster.catalog import (
    DERIVED_LAYOUTS,
    REAL_DATASET_LAYOUTS,
    TASKS,
    covered_cases,
    get_task,
    layouts_for_task,
)
from tasks.toaster.environment import make_env
from tasks.toaster.instance import instance_for_task
from tasks.toaster.layout import LAYOUT_IDS, scene_for_layout
from tasks.toaster.replay.clips import (
    CLIP_DIR,
    VARIANT_DIR,
    Anchor,
    RealClip,
    available_clips,
    clip_for,
    clip_variants,
)
from tasks.toaster.replay.retarget import (
    CONTROL_HZ,
    anchor_schedule,
    grasp_slice_offsets,
    ToolRetargeter,
    object_centers_m,
    resample,
    retarget_clip,
    warp_schedule,
)
from tasks.toaster.replay.runner import build_targets

TASK_IDS = tuple(task.task_id for task in TASKS)
COVERED = covered_cases()


def _clip(anchors, frames: int = 120) -> RealClip:
    joints = np.zeros((frames, 6))
    joints[:, 1] = -1.0
    joints[:, 2] = 1.0
    return RealClip(
        episode=0,
        layout=0,
        task="task0",
        fps=30,
        anchors=tuple(anchors),
        joints_rad=joints,
        bias_m={"toaster": np.zeros(3), "container": np.zeros(3)},
    )


def test_exactly_the_covered_cases_have_a_reference_clip():
    assert set(available_clips()) == {(layout, task) for task, layout in COVERED}


def test_variants_do_not_disturb_the_one_reference_clip_per_cell():
    """The pool lives in a subdirectory precisely so this glob stays exact."""

    assert VARIANT_DIR.parent == CLIP_DIR
    assert set(available_clips()) == {(layout, task) for task, layout in COVERED}


@pytest.mark.parametrize(("task_id", "layout_id"), COVERED)
def test_every_variant_belongs_to_the_cell_its_name_claims(task_id, layout_id):
    for clip in clip_variants(layout_id, task_id):
        assert clip.layout == layout_id
        assert clip.task == task_id
        assert clip.frame_count > 0


@pytest.mark.parametrize(("task_id", "layout_id"), COVERED)
def test_a_variant_is_a_different_episode_from_the_reference(task_id, layout_id):
    """A pool that repeated the reference clip would add no diversity at all."""

    episodes = [clip.episode for clip in clip_variants(layout_id, task_id)]
    assert len(episodes) == len(set(episodes))
    assert clip_for(layout_id, task_id).episode not in episodes


def test_a_cell_with_no_variants_is_allowed_and_returns_empty():
    assert clip_variants(0, "task7") == ()


def test_uncovered_cases_are_not_implemented():
    uncovered = [
        (layout_id, task_id)
        for layout_id in LAYOUT_IDS
        for task_id in TASK_IDS
        if layout_id not in layouts_for_task(task_id)
    ]
    assert len(uncovered) == 8
    for layout_id, task_id in uncovered:
        with pytest.raises(KeyError):
            clip_for(layout_id, task_id)


def test_derived_cells_are_a_prefix_of_this_layouts_own_episode():
    """A derived cell borrows across tasks, never across layouts."""

    assert DERIVED_LAYOUTS == {"task8": (0, 2)}
    for task_id, layout_ids in DERIVED_LAYOUTS.items():
        for layout_id in layout_ids:
            assert layout_id not in REAL_DATASET_LAYOUTS[task_id]
            clip = clip_for(layout_id, task_id)
            source = clip_for(layout_id, clip.derived_from.task)
            assert clip.derived_from.task in TASK_IDS
            assert layout_id in REAL_DATASET_LAYOUTS[clip.derived_from.task]
            assert clip.episode == source.episode
            assert clip.layout == layout_id
            # the prefix is the source's own frames and anchors, cut short
            assert clip.frame_count == clip.derived_from.cut_frame + 1
            assert clip.frame_count < source.frame_count
            np.testing.assert_allclose(
                clip.joints_rad, source.joints_rad[: clip.frame_count]
            )
            steps = len(get_task(task_id).steps)
            assert clip.derived_from.steps == steps
            assert len(clip.anchors) == 2 * steps
            assert clip.anchors == source.anchors[: len(clip.anchors)]
            assert clip.anchors[-1].frame < clip.frame_count


@pytest.mark.parametrize(("task_id", "layout_id"), COVERED)
def test_reference_clips_describe_a_real_episode(layout_id: int, task_id: str):
    clip = clip_for(layout_id, task_id)
    assert clip.layout == layout_id
    assert clip.task == task_id
    assert clip.fps == 30
    assert clip.frame_count > 30
    assert clip.joints_rad.shape[1] == 6
    assert clip.anchors
    for anchor in clip.anchors:
        assert 0 <= anchor.frame < clip.frame_count
        assert anchor.owner in ("toaster", "container")


def test_warp_is_zero_at_both_ends_and_flat_across_an_anchor():
    scene = scene_for_layout(0)
    centers = object_centers_m(scene)
    anchor = Anchor(frame=60, owner="toaster", object_xy_m=(0.0, 0.0), kind="grasp")
    warp = warp_schedule(_clip([anchor]), scene)

    assert warp.shape == (120, 3)
    assert np.allclose(warp[0], 0.0)
    assert np.allclose(warp[-1], 0.0)
    assert np.allclose(warp[anchor.frame, :2], centers["toaster"][:2])
    plateau = warp[anchor.frame - 20 : anchor.frame + 10]
    assert np.allclose(plateau, warp[anchor.frame], atol=1e-9)


def test_the_bias_offsets_only_its_own_object():
    scene = scene_for_layout(0)
    centers = object_centers_m(scene)
    clip = _clip(
        [Anchor(frame=60, owner="container", object_xy_m=(0.0, 0.0), kind="grasp")]
    )
    biased = RealClip(
        episode=clip.episode,
        layout=clip.layout,
        task=clip.task,
        fps=clip.fps,
        anchors=clip.anchors,
        joints_rad=clip.joints_rad,
        bias_m={
            "toaster": np.array([0.0, 0.0, 0.05]),
            "container": np.array([0.0, -0.004, 0.0]),
        },
    )
    warp = warp_schedule(biased, scene)[60]
    assert warp == pytest.approx(centers["container"] + np.array([0.0, -0.004, 0.0]))


def test_object_centers_follow_the_scene():
    scene = ToasterScene(
        toaster_center_xy_m=(0.11, 0.33), bread_box_center_m=(-0.12, 0.27, 0.005)
    )
    centers = object_centers_m(scene)
    assert centers["toaster"][:2] == pytest.approx((0.11, 0.33))
    assert centers["container"][:2] == pytest.approx((-0.12, 0.27))


def test_zero_warp_returns_the_reference_pose():
    scene = scene_for_layout(0)
    env = make_env(scene, instance=instance_for_task("task0", scene=scene))
    try:
        solver = ToolRetargeter(env.model, env.data)
        reference = np.array([0.2, -0.9, 1.0, 0.7, 0.1, 0.4])
        solved, position_error, wrist_error = solver.solve(reference, np.zeros(3))
        assert solved == pytest.approx(reference, abs=1e-9)
        assert position_error < 1e-9
        assert wrist_error < 1e-9
    finally:
        env.close()


def test_a_horizontal_shift_moves_the_tool_by_that_shift():
    scene = scene_for_layout(0)
    env = make_env(scene, instance=instance_for_task("task0", scene=scene))
    try:
        solver = ToolRetargeter(env.model, env.data)
        reference = np.array([0.2, -0.9, 1.0, 0.7, 0.1, 0.4])
        before = solver.tool_pose(reference)[0].copy()
        shift = np.array([0.02, -0.015, 0.01])
        solved, position_error, wrist_error = solver.solve(reference, shift)
        after = solver.tool_pose(solved)[0]
        # The azimuth pre-rotation makes the warped pose reachable to first
        # order; a 30 mm shift leaves well under a millimetre and a degree.
        assert position_error < 1e-3
        assert wrist_error < 0.03
        assert after == pytest.approx(before + shift, abs=1e-3)
        assert solved[5] == pytest.approx(reference[5])
    finally:
        env.close()


def test_the_shift_keeps_the_wrist_pointing_the_same_way_about_the_base():
    scene = scene_for_layout(0)
    env = make_env(scene, instance=instance_for_task("task1", scene=scene))
    try:
        solver = ToolRetargeter(env.model, env.data)
        reference = np.array([0.2, -0.9, 1.0, 0.7, 0.1, 0.4])
        before_point, before_rotation, _ = solver.tool_pose(reference)
        solved, _, wrist_error = solver.solve(reference, np.array([0.03, 0.0, 0.0]))
        after_point, after_rotation, _ = solver.tool_pose(solved)
        turn = np.arctan2(
            after_point[1] - solver.base_xy[1], after_point[0] - solver.base_xy[0]
        ) - np.arctan2(
            before_point[1] - solver.base_xy[1], before_point[0] - solver.base_xy[0]
        )
        cos, sin = np.cos(turn), np.sin(turn)
        expected = (
            np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
            @ before_rotation
        )
        assert wrist_error < 0.03
        assert np.max(np.abs(after_rotation - expected)) < 0.03
    finally:
        env.close()


def test_targets_start_and_end_at_the_home_pose():
    scene = scene_for_layout(0)
    env = make_env(scene, instance=instance_for_task("task2", scene=scene))
    try:
        targets, diagnostics, lead = build_targets(clip_for(0, "task2"), env)
        assert lead > 0
        assert targets[0] == pytest.approx(ROBOT_INITIAL_QPOS_RAD, abs=0.02)
        assert targets[-1] == pytest.approx(ROBOT_INITIAL_QPOS_RAD, abs=0.02)
        assert np.max(np.abs(np.diff(targets, axis=0))) <= 0.05
        assert diagnostics["worst_position_error_mm"] < 5.0
    finally:
        env.close()


def _mean_jerk(traj: np.ndarray) -> float:
    """Mean per-frame second difference over the arm joints."""

    return float(np.linalg.norm(np.diff(traj[:, :5], n=2, axis=0), axis=1).mean())


@pytest.mark.parametrize("layout_id,task_id", [(0, "task1"), (2, "task5")])
def test_the_retarget_adds_no_tremor_the_real_arm_did_not_have(layout_id, task_id):
    scene = scene_for_layout(layout_id)
    env = make_env(scene, instance=instance_for_task(task_id, scene=scene))
    try:
        clip = clip_for(layout_id, task_id)
        limits = ToolRetargeter(env.model, env.data).limits
        reference = resample(
            np.clip(clip.joints_rad, limits[:, 0], limits[:, 1]),
            clip.fps,
            CONTROL_HZ,
        )
        targets, _ = retarget_clip(clip, scene, env.model, env.data)

        # Solving each frame from its own reference pose lands neighbouring
        # frames on different branches; that measured 3.4x here and 3.9x on
        # layout2 task5.  Seeding from the previous frame holds one branch.
        assert _mean_jerk(targets) < 1.15 * _mean_jerk(reference)
    finally:
        env.close()


@pytest.mark.parametrize(("task_id", "layout_id"), COVERED)
def test_a_slice_on_its_seat_leaves_the_warp_exactly_as_it_was(task_id, layout_id):
    """The calibrated thirty must not move; jitter is a strict generalisation."""

    from tasks.toaster.instance import instance_for_task

    scene = scene_for_layout(layout_id)
    spec = get_task(task_id)
    clip = clip_for(layout_id, task_id)
    instance = instance_for_task(spec, scene=scene)
    assert grasp_slice_offsets(clip, spec, scene, instance) == {}
    plain = anchor_schedule(clip, scene)
    with_offsets = anchor_schedule(clip, scene, {})
    assert np.array_equal(plain, with_offsets)


def test_a_nudged_slice_moves_its_grasp_and_leaves_its_placement_alone():
    from tasks.toaster.instance import instance_for_task

    scene = scene_for_layout(0)
    spec = get_task("task0")
    clip = clip_for(0, "task0")
    from tasks.toaster.instance import seated_bread_pose

    jitter = {"left": (0.006, -0.002)}
    instance = instance_for_task(spec, scene=scene, slice_jitter=jitter)
    offsets = grasp_slice_offsets(clip, spec, scene, instance)

    # task0 is front box -> left slot, then rear box -> right slot; anchors run
    # grasp, release, grasp, release, so the left slice owns anchor 0 only
    assert set(offsets) == {0}
    expected = np.asarray(instance.bread_poses["left"].position_m) - np.asarray(
        seated_bread_pose(scene, "front_container").position_m
    )
    np.testing.assert_allclose(offsets[0], expected, atol=1e-12)
    assert np.linalg.norm(expected) == pytest.approx(np.hypot(0.006, 0.002), abs=1e-9)

    plain = anchor_schedule(clip, scene)
    moved = anchor_schedule(clip, scene, offsets)
    grasp, release = clip.anchors[0].frame, clip.anchors[1].frame
    np.testing.assert_allclose(moved[grasp] - plain[grasp], expected, atol=1e-9)
    np.testing.assert_allclose(moved[release], plain[release], atol=1e-9)
    # and the ends still return to the operator's own rest posture
    np.testing.assert_allclose(moved[0], plain[0], atol=1e-9)
    np.testing.assert_allclose(moved[-1], plain[-1], atol=1e-9)


def test_offsets_need_an_instance_to_read():
    scene = scene_for_layout(0)
    assert (
        grasp_slice_offsets(clip_for(0, "task0"), get_task("task0"), scene, None) == {}
    )
