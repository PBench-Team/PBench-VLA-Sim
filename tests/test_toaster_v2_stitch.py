from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.toaster_v2.alignment.inventory import SegmentIndex, annotate_segment
from tasks.toaster_v2.alignment.stitch import (
    iter_promotion_plans,
    iter_same_task_plans,
    iter_stitch_plans,
)
from tasks.toaster_v2.catalog import get_task
from tasks.toaster_v2.replay.clips import Anchor, RealClip
from tasks.toaster_v2.replay.compose import (
    BRIDGE_HOME,
    BRIDGE_LINKED_DIRECT,
    RETREAT_FRAMES,
    joint_ramp,
    retreat_last_frame,
    stitch_clip,
    stitch_episode,
)
from tasks.toaster_v2.replay.segments import PLATEAU_LEAD_FRAMES, segments_from_clip


def _clip(
    episode: int,
    layout: int,
    task: str,
    anchors: tuple[Anchor, ...],
    frames: int,
    *,
    grip: float = 0.0,
    joint0: float = 0.0,
) -> RealClip:
    joints = np.zeros((frames, 6), dtype=float)
    joints[:, 0] = joint0 + np.linspace(0.0, 0.5, frames)
    joints[:, 5] = 0.40
    return RealClip(
        episode=episode,
        layout=layout,
        task=task,
        fps=30,
        anchors=anchors,
        joints_rad=joints,
        bias_m={},
        grip_bias_rad=grip,
    )


def _dual(episode: int, *, grip: float = 0.0, joint0: float = 0.0) -> RealClip:
    return _clip(
        episode,
        1,
        "task3",
        (
            Anchor(80, "container", (-0.10, 0.27), "grasp"),
            Anchor(200, "toaster", (0.10, 0.33), "release"),
            Anchor(260, "container", (-0.12, 0.16), "grasp"),
            Anchor(400, "toaster", (0.12, 0.33), "release"),
        ),
        421,
        grip=grip,
        joint0=joint0,
    )


def _clean_dual(episode: int) -> tuple:
    spec = get_task("task3")
    clip = _dual(episode)
    return tuple(
        annotate_segment(
            segment,
            spec.steps[segment.step_index],
            step_success=True,
            diagnostics={},
            fps=30.0,
        )
        for segment in segments_from_clip(clip, spec)
    )


def test_joint_ramp_reaches_the_end_and_skips_the_start() -> None:
    start = np.zeros(6)
    end = np.array([0.10, 0.0, 0.0, 0.0, 0.0, 0.0])
    ramp = joint_ramp(start, end)
    assert ramp.shape[0] == 5
    assert np.allclose(ramp[-1], end)
    assert not np.allclose(ramp[0], start)


def test_stitch_copies_contact_joints_and_bakes_grip() -> None:
    spec = get_task("task3")
    first = _dual(10, grip=0.06, joint0=0.0)
    second = _dual(20, grip=0.00, joint0=1.0)
    segs = (
        segments_from_clip(first, spec)[0],
        segments_from_clip(second, spec)[1],
    )
    stitched = stitch_clip(segs, (first, second), task_id="task3")
    assert stitched.episode == stitch_episode(segs)
    assert stitched.episode >= 1_000_000
    assert stitched.task == "task3"
    assert stitched.grip_bias_rad == 0.0
    until = retreat_last_frame(first, segs[0])
    copied = first.joints_rad[segs[0].first_frame : until + 1]
    assert until == segs[0].last_frame + RETREAT_FRAMES
    assert np.allclose(stitched.joints_rad[: len(copied), 0], copied[:, 0])
    assert np.allclose(stitched.joints_rad[: len(copied), 5], copied[:, 5] - 0.06)
    assert [anchor.kind for anchor in stitched.anchors] == [
        "grasp",
        "release",
        "grasp",
        "release",
    ]
    assert stitched.anchors[0].frame == segs[0].grasp_frame - segs[0].first_frame
    assert stitched.anchors[0].object_xy_m == first.anchors[0].object_xy_m
    second_grasp = [a for a in stitched.anchors if a.kind == "grasp"][1]
    assert second_grasp.object_xy_m == second.anchors[2].object_xy_m
    assert stitched.anchors[1].frame == segs[0].last_frame - segs[0].first_frame
    assert stitched.anchors[1].frame < len(copied) - 1
    assert stitched.anchors[-1].frame < stitched.frame_count - 1


def test_home_bridge_returns_to_the_episode_start_pose_between_segments() -> None:
    spec = get_task("task3")
    first = _dual(10, joint0=0.0)
    second = _dual(20, joint0=1.0)
    segments = (
        segments_from_clip(first, spec)[0],
        segments_from_clip(second, spec)[1],
    )
    direct = stitch_clip(segments, (first, second), task_id="task3")
    home = stitch_clip(
        segments, (first, second), task_id="task3", bridge=BRIDGE_HOME
    )

    assert home.frame_count > direct.frame_count
    assert home.episode != direct.episode
    assert np.any(np.all(np.isclose(home.joints_rad, ROBOT_INITIAL_QPOS_RAD), axis=1))
    assert all(source.kind in ("grasp", "release") for source in home.anchors)


def test_linked_bridge_preserves_consecutive_steps_from_one_mother() -> None:
    spec = get_task("task3")
    clip = _dual(10, grip=0.06)
    segments = segments_from_clip(clip, spec)
    linked = stitch_clip(
        segments,
        (clip, clip),
        task_id="task3",
        bridge=BRIDGE_LINKED_DIRECT,
    )

    first = segments[0].first_frame
    last = retreat_last_frame(clip, segments[-1])
    expected = clip.joints_rad[first : last + 1].copy()
    expected[:, 5] -= clip.grip_bias_rad
    assert np.allclose(linked.joints_rad, expected)
    assert [anchor.frame for anchor in linked.anchors] == [
        anchor.frame - first for anchor in clip.anchors
    ]


def test_same_task_plans_include_dirty_but_successful_segments() -> None:
    spec = get_task("task3")
    clean = _clean_dual(10)
    dirty_clip = _dual(20)
    dirty = tuple(
        annotate_segment(
            segment,
            spec.steps[segment.step_index],
            step_success=True,
            diagnostics={
                "arm_collision": {
                    "camera_box2->toaster": {
                        "peak_n": 40.0,
                        "frame": 150,
                        "frames": 8,
                    }
                }
            }
            if segment.step_index == 0
            else {},
            fps=30.0,
        )
        for segment in segments_from_clip(dirty_clip, spec)
    )
    assert dirty[0].usable
    assert not dirty[0].clean
    plans = iter_same_task_plans(SegmentIndex((*clean, *dirty)), layout_ids=(1,))
    pairs = [tuple(segment.episode for segment in plan.segments) for plan in plans]
    assert (10, 20) in pairs
    assert (20, 10) in pairs


def test_linked_only_keeps_a_consecutive_subtrajectory() -> None:
    spec = get_task("task6")
    segments = []
    for episode in (10, 20):
        clip = _clip(
            episode,
            1,
            "task6",
            (
                Anchor(350, "toaster", (0.07, 0.34), "grasp"),
                Anchor(450, "container", (-0.12, 0.16), "release"),
            ),
            471,
        )
        segments.extend(
            annotate_segment(
                segment,
                spec.steps[segment.step_index],
                step_success=True,
                diagnostics={},
                fps=30.0,
            )
            for segment in segments_from_clip(clip, spec)
        )
    index = SegmentIndex(segments)

    plans = iter_stitch_plans(
        index,
        task_ids=("task6",),
        layout_ids=(1,),
        same_task=True,
        linked_only=True,
        bridge=BRIDGE_LINKED_DIRECT,
    )

    assert plans
    assert all(
        any(
            left.episode == right.episode
            and right.step_index == left.step_index + 1
            for left, right in zip(plan.segments, plan.segments[1:])
        )
        for plan in plans
    )


def test_same_task_plans_skip_identity_and_foreign_tasks() -> None:
    spec9 = get_task("task9")
    segs = [*_clean_dual(10), *_clean_dual(20)]
    foreign = annotate_segment(
        segments_from_clip(
            _clip(
                3,
                1,
                "task9",
                (
                    Anchor(80, "container", (-0.1, 0.27), "grasp"),
                    Anchor(200, "toaster", (0.1, 0.33), "release"),
                ),
                201,
            ),
            spec9,
        )[0],
        spec9.steps[0],
        step_success=True,
        diagnostics={},
        fps=30.0,
    )
    plans = iter_same_task_plans(SegmentIndex((*segs, foreign)), layout_ids=(1,))
    pairs = [
        tuple(segment.episode for segment in plan.segments) for plan in plans
    ]
    assert plans
    assert all(plan.task_id == "task3" for plan in plans)
    assert (10, 10) not in pairs
    assert (20, 20) not in pairs
    assert (10, 20) in pairs
    assert (20, 10) in pairs
    assert all(3 not in pair for pair in pairs)


def test_per_cell_caps_stitched_jobs(tmp_path: Path) -> None:
    index = SegmentIndex((*_clean_dual(10), *_clean_dual(20), *_clean_dual(30)))
    plans = iter_same_task_plans(index, layout_ids=(1,), per_cell=2)
    assert len(plans) == 2
    dumped = tmp_path / "segments.jsonl"
    dumped.write_text(
        "".join(json.dumps(segment.to_dict()) + "\n" for segment in index.all()),
        encoding="utf-8",
    )
    from tasks.toaster_v2 import cli

    cli.main(
        [
            "stitch",
            "--segments",
            str(dumped),
            "--layout",
            "1",
            "--task",
            "task3",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["phase"] == "segment_stitch"
    assert summary["dry_run"] is True
    assert summary["planned"] == 6
    assert summary["source"] == "stitched"


def test_retreat_stops_before_the_next_approach() -> None:
    spec = get_task("task3")
    close = _clip(
        40,
        1,
        "task3",
        (
            Anchor(80, "container", (-0.10, 0.27), "grasp"),
            Anchor(200, "toaster", (0.10, 0.33), "release"),
            Anchor(230, "container", (-0.12, 0.16), "grasp"),
            Anchor(400, "toaster", (0.12, 0.33), "release"),
        ),
        401,
    )
    first = segments_from_clip(close, spec)[0]
    assert first.last_frame == 200
    assert retreat_last_frame(close, first) == 230 - PLATEAU_LEAD_FRAMES - 1


def test_stitched_clip_holds_warp_from_the_first_contact_frame() -> None:
    from tasks.toaster_v2.layout import scene_for_layout
    from tasks.toaster_v2.replay.retarget import anchor_schedule

    spec = get_task("task3")
    first = _dual(10)
    second = _dual(20, joint0=1.0)
    segs = (
        segments_from_clip(first, spec)[0],
        segments_from_clip(second, spec)[1],
    )
    stitched = stitch_clip(segs, (first, second), task_id="task3")
    schedule = anchor_schedule(stitched, scene_for_layout(1))
    grasp = stitched.anchors[0].frame
    release = stitched.anchors[-1].frame
    assert grasp == PLATEAU_LEAD_FRAMES
    assert not np.allclose(schedule[0], 0.0)
    np.testing.assert_allclose(schedule[0], schedule[grasp], atol=1e-12)
    np.testing.assert_allclose(schedule[-1], schedule[release], atol=1e-12)
    assert not np.allclose(schedule[-1], 0.0)


def test_retreat_is_skipped_when_the_next_approach_already_overlaps() -> None:
    spec = get_task("task3")
    overlap = _clip(
        41,
        1,
        "task3",
        (
            Anchor(80, "container", (-0.10, 0.27), "grasp"),
            Anchor(200, "toaster", (0.10, 0.33), "release"),
            Anchor(220, "container", (-0.12, 0.16), "grasp"),
            Anchor(400, "toaster", (0.12, 0.33), "release"),
        ),
        401,
    )
    first = segments_from_clip(overlap, spec)[0]
    assert retreat_last_frame(overlap, first) == first.last_frame


def test_cross_task_plans_borrow_task9_into_task3() -> None:
    spec9 = get_task("task9")
    foreign = annotate_segment(
        segments_from_clip(
            _clip(
                3,
                1,
                "task9",
                (
                    Anchor(80, "container", (-0.1, 0.27), "grasp"),
                    Anchor(200, "toaster", (0.1, 0.33), "release"),
                ),
                201,
            ),
            spec9,
        )[0],
        spec9.steps[0],
        step_success=True,
        diagnostics={},
        fps=30.0,
    )
    index = SegmentIndex((*_clean_dual(10), foreign))
    plans = iter_stitch_plans(index, layout_ids=(1,), task_ids=("task3",), per_cell=20)
    pairs = [tuple(segment.episode for segment in plan.segments) for plan in plans]
    assert (3, 10) in pairs
    assert any(
        plan.segments[0].source_task == "task9" for plan in plans
    )


def test_promotion_uses_a_foreign_one_step_segment() -> None:
    spec9 = get_task("task9")
    spec3 = get_task("task3")
    first = annotate_segment(
        segments_from_clip(_dual(10), spec3)[0],
        spec3.steps[0],
        step_success=True,
        diagnostics={},
        fps=30.0,
    )
    own = annotate_segment(
        segments_from_clip(
            _clip(
                9,
                1,
                "task9",
                (
                    Anchor(80, "container", (-0.1, 0.27), "grasp"),
                    Anchor(200, "toaster", (0.1, 0.33), "release"),
                ),
                201,
            ),
            spec9,
        )[0],
        spec9.steps[0],
        step_success=True,
        diagnostics={},
        fps=30.0,
    )
    plans = iter_promotion_plans(
        SegmentIndex((first, own)), layout_ids=(1,), task_ids=("task9",)
    )
    assert len(plans) == 1
    assert plans[0].task_id == "task9"
    assert plans[0].segments[0].source_task == "task3"
    assert plans[0].segments[0].episode == 10


def test_three_step_stitch_copies_mechanism_windows() -> None:
    spec = get_task("task5")
    bread = _clip(
        10,
        0,
        "task5",
        (
            Anchor(80, "container", (-0.10, 0.27), "grasp"),
            Anchor(200, "toaster", (0.12, 0.33), "release"),
        ),
        400,
        joint0=0.0,
    )
    other = _clip(
        20,
        0,
        "task5",
        (
            Anchor(80, "container", (-0.10, 0.27), "grasp"),
            Anchor(200, "toaster", (0.12, 0.33), "release"),
        ),
        400,
        joint0=1.0,
    )
    segs = (
        segments_from_clip(bread, spec)[0],
        segments_from_clip(other, spec)[1],
        segments_from_clip(bread, spec)[2],
    )
    stitched = stitch_clip(segs, (bread, other, bread), task_id="task5")
    assert stitched.episode >= 3_000_000
    assert stitched.task == "task5"
    assert stitched.frame_count > segs[0].last_frame - segs[0].first_frame
    kinds = [anchor.kind for anchor in stitched.anchors]
    assert kinds.count("grasp") == 1
    assert kinds.count("release") == 1


def test_one_segment_stitch_is_the_contact_window() -> None:
    spec = get_task("task9")
    clip = _clip(
        3,
        1,
        "task9",
        (
            Anchor(80, "container", (-0.1, 0.27), "grasp"),
            Anchor(200, "toaster", (0.1, 0.33), "release"),
        ),
        201,
    )
    segment = segments_from_clip(clip, spec)[0]
    stitched = stitch_clip((segment,), (clip,), task_id="task9")
    copied = clip.joints_rad[segment.first_frame : retreat_last_frame(clip, segment) + 1]
    assert stitched.frame_count == len(copied)
    assert [anchor.kind for anchor in stitched.anchors] == ["grasp", "release"]
