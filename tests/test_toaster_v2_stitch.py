from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tasks.toaster_v2.alignment.inventory import SegmentIndex, annotate_segment
from tasks.toaster_v2.alignment.stitch import iter_same_task_plans
from tasks.toaster_v2.catalog import get_task
from tasks.toaster_v2.replay.clips import Anchor, RealClip
from tasks.toaster_v2.replay.compose import joint_ramp, stitch_clip, stitch_episode
from tasks.toaster_v2.replay.segments import segments_from_clip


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
        401,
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
    contact = first.joints_rad[segs[0].first_frame : segs[0].last_frame + 1]
    assert np.allclose(stitched.joints_rad[: len(contact), 0], contact[:, 0])
    assert np.allclose(stitched.joints_rad[: len(contact), 5], contact[:, 5] - 0.06)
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
    assert stitched.anchors[-1].frame == stitched.frame_count - 1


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
    assert summary["phase"] == "same_task_stitch"
    assert summary["dry_run"] is True
    assert summary["planned"] == 6
    assert summary["source"] == "stitched"
