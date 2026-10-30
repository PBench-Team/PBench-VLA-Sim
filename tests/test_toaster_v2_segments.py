from __future__ import annotations

import numpy as np

from tasks.toaster_v2.alignment.inventory import (
    SegmentIndex,
    annotate_segment,
    inventory_report,
)
from tasks.toaster_v2.catalog import get_task, initial_profile_for
from tasks.toaster_v2.replay.clips import Anchor, RealClip
from tasks.toaster_v2.replay.segments import (
    CONTROL_HZ,
    PLATEAU_LEAD_FRAMES,
    apply_step,
    control_frame_to_clip,
    initial_world,
    primitive_key,
    segments_from_clip,
    step_spans,
    walk_spec,
)


def test_task5_world_walk_tracks_seats_and_slider() -> None:
    spec = get_task("task5")
    world = initial_world(initial_profile_for(0, "task5"))
    assert world.left == "front_container"
    assert world.right == "toaster_left_slot"
    assert world.switch == "white_pressed"
    assert world.slider == "up"
    world = apply_step(world, spec.steps[0])
    assert world.left == "toaster_right_slot"
    world = apply_step(world, spec.steps[1])
    assert world.slider == "down"
    assert world.switch == "white_pressed"
    world = apply_step(world, spec.steps[2])
    assert world.switch == "black_pressed"
    assert world.left == "toaster_right_slot"
    assert world.right == "toaster_left_slot"


def test_task9_and_task3_share_the_first_pick_precondition() -> None:
    task9 = walk_spec(get_task("task9"), 1)
    task3 = walk_spec(get_task("task3"), 1)
    assert task9[0][2] == task3[0][2]
    assert primitive_key(task9[0][1]) == primitive_key(task3[0][1])


def test_isolated_black_press_does_not_match_task5_third_step() -> None:
    task1 = walk_spec(get_task("task1"), 1)
    task5 = walk_spec(get_task("task5"), 1)
    assert primitive_key(task1[0][1]) == primitive_key(task5[2][1])
    assert task1[0][2] != task5[2][2]


def _clip(episode: int, layout: int, task: str, anchors: tuple[Anchor, ...], frames: int) -> RealClip:
    return RealClip(
        episode=episode,
        layout=layout,
        task=task,
        fps=30,
        anchors=anchors,
        joints_rad=np.zeros((frames, 6)),
        bias_m={},
    )


def test_dual_transfer_second_span_starts_after_the_first_release() -> None:
    grasp0, release0, grasp1, release1 = 80, 200, 260, 400
    clip = _clip(
        1,
        1,
        "task3",
        (
            Anchor(grasp0, "container", (-0.1, 0.27), "grasp"),
            Anchor(release0, "toaster", (0.1, 0.33), "release"),
            Anchor(grasp1, "container", (-0.12, 0.16), "grasp"),
            Anchor(release1, "toaster", (0.12, 0.33), "release"),
        ),
        release1 + 1,
    )
    segs = segments_from_clip(clip, get_task("task3"))
    assert len(segs) == 2
    assert segs[0].grasp_frame == grasp0
    assert segs[0].last_frame == release0
    assert segs[0].first_frame == grasp0 - PLATEAU_LEAD_FRAMES
    assert segs[1].first_frame == grasp1 - PLATEAU_LEAD_FRAMES
    assert segs[1].first_frame > segs[0].last_frame
    assert segs[0].primitive.endswith("front_container->toaster_left_slot")
    assert segs[1].primitive.endswith("rear_container->toaster_right_slot")


def test_task5_splits_consecutive_mechanism_windows() -> None:
    grasp, release, frames = 80, 200, 400
    clip = _clip(
        5,
        0,
        "task5",
        (
            Anchor(grasp, "container", (-0.1, 0.27), "grasp"),
            Anchor(release, "toaster", (0.12, 0.33), "release"),
        ),
        frames,
    )
    segs = segments_from_clip(clip, get_task("task5"))
    assert len(segs) == 3
    assert segs[0].last_frame == release
    assert segs[1].first_frame == release + 1
    assert segs[1].last_frame < segs[2].first_frame or segs[1].last_frame + 1 == segs[2].first_frame
    assert segs[1].last_frame < segs[2].last_frame
    assert segs[2].last_frame == frames - 1
    assert segs[1].primitive == "slider:down"
    assert segs[2].primitive == "press:black"
    spans = step_spans(clip, get_task("task5"))
    assert spans[1][1] < spans[2][0] or spans[1][1] + 1 == spans[2][0]


def test_task6_splits_leading_mechanism_windows_before_the_pick() -> None:
    grasp, release, frames = 80, 200, 220
    clip = _clip(
        6,
        0,
        "task6",
        (
            Anchor(grasp, "toaster", (0.07, 0.33), "grasp"),
            Anchor(release, "container", (-0.12, 0.16), "release"),
        ),
        frames,
    )
    segs = segments_from_clip(clip, get_task("task6"))
    assert len(segs) == 3
    assert segs[0].primitive == "press:white"
    assert segs[1].primitive == "slider:up"
    assert segs[2].grasp_frame == grasp
    assert segs[0].last_frame < segs[1].first_frame or segs[0].last_frame + 1 == segs[1].first_frame
    assert segs[1].last_frame <= segs[2].first_frame


def test_a_second_step_arm_hit_does_not_reject_the_first_segment() -> None:
    spec = get_task("task3")
    grasp0, release0, grasp1, release1 = 80, 200, 260, 400
    clip = _clip(
        309,
        1,
        "task3",
        (
            Anchor(grasp0, "container", (-0.1, 0.27), "grasp"),
            Anchor(release0, "toaster", (0.1, 0.33), "release"),
            Anchor(grasp1, "container", (-0.12, 0.16), "grasp"),
            Anchor(release1, "toaster", (0.12, 0.33), "release"),
        ),
        release1 + 1,
    )
    segs = segments_from_clip(clip, spec)
    hit_clip_frame = (segs[1].first_frame + segs[1].last_frame) // 2
    control_frame = int(round(hit_clip_frame * CONTROL_HZ / 30.0))
    assert segs[1].first_frame <= control_frame_to_clip(control_frame, fps=30) <= segs[1].last_frame
    diagnostics = {
        "arm_collision": {
            "camera_box2->toaster": {"peak_n": 40.0, "frame": control_frame, "frames": 8}
        },
        "seat_impact": {},
        "grasp_disturbance": {},
        "bystander_contact": {},
        "carry_drop": {},
        "mechanism_drive": {},
    }
    annotated = [
        annotate_segment(
            segment,
            spec.steps[segment.step_index],
            step_success=True,
            diagnostics=diagnostics,
            fps=30.0,
        )
        for segment in segs
    ]
    index = SegmentIndex(annotated)
    first = primitive_key(spec.steps[0])
    second = primitive_key(spec.steps[1])
    assert len(index.find(1, first, annotated[0].pre, clean=True)) == 1
    assert index.find(1, second, annotated[1].pre, clean=True) == ()
    assert len(index.find(1, second, annotated[1].pre)) == 1
    assert annotated[1].usable
    assert not annotated[1].clean
    assert "arm_collision" in annotated[1].reasons


def test_a_later_step_is_unusable_if_the_prefix_failed() -> None:
    spec = get_task("task3")
    clip = _clip(
        1,
        1,
        "task3",
        (
            Anchor(80, "container", (-0.1, 0.27), "grasp"),
            Anchor(200, "toaster", (0.1, 0.33), "release"),
            Anchor(260, "container", (-0.12, 0.16), "grasp"),
            Anchor(400, "toaster", (0.12, 0.33), "release"),
        ),
        401,
    )
    second = segments_from_clip(clip, spec)[1]
    annotated = annotate_segment(
        second,
        spec.steps[1],
        step_success=True,
        diagnostics={},
        fps=30.0,
        prefix_ok=False,
    )
    assert "prefix_failed" in annotated.reasons
    assert not annotated.usable
    assert not annotated.clean


def test_compose_preview_counts_task9_into_task3_and_zeros_task6_without_bread() -> None:
    spec3 = get_task("task3")
    spec9 = get_task("task9")
    spec6 = get_task("task6")
    pre3 = walk_spec(spec3, 1)[0][2]
    segs = []
    for episode in (1, 2, 3, 4):
        segs.append(
            annotate_segment(
                segments_from_clip(
                    _clip(
                        episode,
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
        )
    dual = segments_from_clip(
        _clip(
            10,
            1,
            "task3",
            (
                Anchor(80, "container", (-0.1, 0.27), "grasp"),
                Anchor(200, "toaster", (0.1, 0.33), "release"),
                Anchor(260, "container", (-0.12, 0.16), "grasp"),
                Anchor(400, "toaster", (0.12, 0.33), "release"),
            ),
            401,
        ),
        spec3,
    )
    for segment in dual:
        segs.append(
            annotate_segment(
                segment,
                spec3.steps[segment.step_index],
                step_success=True,
                diagnostics={},
                fps=30.0,
            )
        )
    index = SegmentIndex(segs)
    preview3 = index.compose_preview(1, "task3")
    assert preview3["steps"][0]["count"] == 5  # 4 task9 + 1 task3
    assert preview3["steps"][1]["count"] == 1
    assert preview3["product"] == 5
    assert walk_spec(spec9, 1)[0][2] == pre3
    preview6 = index.compose_preview(1, "task6")
    assert preview6["product"] == 0
    assert any(step["primitive"].startswith("bread:") and step["count"] == 0 for step in preview6["steps"])
    same = index.compose_preview(1, "task3", same_task=True)
    assert same["same_task"] is True
    assert same["steps"][0]["count"] == 1
    assert same["product"] == 1


def test_segment_roundtrip_keeps_precondition_and_reasons() -> None:
    spec = get_task("task3")
    clip = _clip(
        12,
        1,
        "task3",
        (
            Anchor(80, "container", (-0.1, 0.27), "grasp"),
            Anchor(200, "toaster", (0.1, 0.33), "release"),
            Anchor(260, "container", (-0.12, 0.16), "grasp"),
            Anchor(400, "toaster", (0.12, 0.33), "release"),
        ),
        401,
    )
    segment = annotate_segment(
        segments_from_clip(clip, spec)[1],
        spec.steps[1],
        step_success=True,
        diagnostics={},
        fps=30.0,
        prefix_ok=False,
    )
    restored = type(segment).from_dict(segment.to_dict())
    assert restored.pre == segment.pre
    assert restored.post == segment.post
    assert restored.reasons == segment.reasons
    assert restored.usable is False
    assert restored.clean is False


def test_inventory_report_skips_cells_the_real_dataset_never_recorded() -> None:
    # layout2 only ever ran task5 and task6, so the other cells have no
    # placement to walk and must not be previewed.
    report = inventory_report(SegmentIndex(()))
    assert report["compose_preview"] == []
