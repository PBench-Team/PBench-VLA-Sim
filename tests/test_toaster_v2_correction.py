from __future__ import annotations

import numpy as np
import pytest

from tasks.toaster_v2.catalog import BreadTransfer, get_task
from tasks.toaster_v2.instance import seated_bread_pose
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v2.replay.clips import Anchor, RealClip
from tasks.toaster_v2.replay.correction import (
    HELD_SLICE_RADIUS_M,
    MAX_LOCAL_SHIFT_M,
    MAX_SLOT_AXIS_M,
    PINCHED_SLICE_RADIUS_M,
    SLOT_LATE_Z_MIN_M,
    SOURCE_LEAVE_XY_M,
    StepCorrection,
    StepPhase,
    _bread_left_source,
    _limit_transfer_shift,
    _placement_shift,
    _release_shift,
    lock_mechanism_frames,
    slot_empty_grasp_windows,
    slot_late_z_corrections,
)
from tasks.toaster_v2.replay.retarget import (
    CORRECTION_PLATEAU_FRAMES,
    CORRECTION_RAMP_FRAMES,
    SLOT_APPROACH_OPEN_FADE_FRAMES,
    SLOT_APPROACH_OPEN_LEAD_FRAMES,
    SLOT_APPROACH_OPEN_RAD,
    approach_open_schedule,
    correction_schedule,
    tight_correction_schedule,
)
from tasks.toaster_v2.replay.runner import _bucket_corrections, _wide_correction


class _Trace:
    def __init__(
        self,
        bread_by_frame: dict[int, np.ndarray],
        tool_by_frame: dict[int, np.ndarray],
    ) -> None:
        self._bread = bread_by_frame
        self._tool = tool_by_frame

    def bread_center_at(self, _bread: str, frame: int) -> np.ndarray:
        return np.asarray(self._bread[frame], dtype=float)

    def tool_at(self, frame: int) -> np.ndarray:
        return np.asarray(self._tool[frame], dtype=float)


def _phase(grasp: int, release: int) -> StepPhase:
    return StepPhase(
        step_index=1,
        key_frame=release,
        first_frame=max(grasp - 25, 0),
        last_frame=release,
        grasp_frame=grasp,
    )


def test_a_slice_not_in_the_jaws_at_release_follows_the_live_grasp() -> None:
    scene = scene_for_layout(0)
    step = BreadTransfer("right", "rear_container", "toaster_right_slot")
    grasp, release = 80, 400
    bread_at_grasp = np.array([-0.118, 0.301, 0.040])
    tool_at_grasp = bread_at_grasp + np.array([0.018, -0.012, 0.025])
    tool_at_release = np.array([0.090, 0.330, 0.120])
    trace = _Trace(
        {grasp: bread_at_grasp, release: bread_at_grasp},
        {grasp: tool_at_grasp, release: tool_at_release},
    )
    shift, reason, miss, frame = _placement_shift(
        scene, step, _phase(grasp, release), trace
    )
    assert frame == grasp
    assert "from the jaws at release" in reason
    assert "grasp followed it" in reason
    assert shift == pytest.approx(bread_at_grasp - tool_at_grasp)
    assert miss == pytest.approx(float(np.linalg.norm(bread_at_grasp - tool_at_grasp)))


def test_a_wide_and_high_slot_miss_is_clipped_per_axis() -> None:
    shift = np.array([0.005, 0.041, -0.035])
    limited = _limit_transfer_shift(shift, "toaster_left_slot")
    assert limited == pytest.approx(shift)
    scaled = shift * (MAX_LOCAL_SHIFT_M / float(np.linalg.norm(shift)))
    assert abs(limited[2]) > abs(scaled[2])
    container = _limit_transfer_shift(shift, "front_container")
    assert abs(container[2]) == pytest.approx(abs(scaled[2]))
    tall = np.array([0.0, 0.060, -0.055])
    clipped = _limit_transfer_shift(tall, "toaster_right_slot")
    assert clipped[1] == pytest.approx(MAX_SLOT_AXIS_M)
    assert clipped[2] == pytest.approx(-MAX_SLOT_AXIS_M)


def test_a_missed_slot_pick_closes_the_height_gap() -> None:
    scene = scene_for_layout(0)
    step = BreadTransfer("left", "toaster_left_slot", "rear_container")
    grasp, release = 80, 400
    bread_at_grasp = np.array([0.090, 0.330, 0.130])
    tool_at_grasp = bread_at_grasp + np.array([0.005, -0.020, 0.035])
    tool_at_release = np.array([-0.12, 0.27, 0.12])
    trace = _Trace(
        {grasp: bread_at_grasp, release: bread_at_grasp},
        {grasp: tool_at_grasp, release: tool_at_release},
    )
    shift, reason, miss, frame = _placement_shift(
        scene, step, _phase(grasp, release), trace
    )
    assert frame == grasp
    assert "grasp followed it" in reason
    assert shift == pytest.approx(bread_at_grasp - tool_at_grasp)
    assert shift[2] == pytest.approx(-0.035)
    assert miss == pytest.approx(float(np.linalg.norm(bread_at_grasp - tool_at_grasp)))
    assert miss > PINCHED_SLICE_RADIUS_M


def test_xy_close_but_high_is_not_a_finished_pinch() -> None:
    scene = scene_for_layout(0)
    step = BreadTransfer("right", "toaster_right_slot", "front_container")
    grasp, release = 80, 400
    bread_at_grasp = np.array([0.166, 0.321, 0.131])
    tool_at_grasp = bread_at_grasp + np.array([0.004, -0.008, 0.036])
    assert float(np.linalg.norm((bread_at_grasp - tool_at_grasp)[:2])) <= 0.010
    assert float(np.linalg.norm(bread_at_grasp - tool_at_grasp)) > PINCHED_SLICE_RADIUS_M
    trace = _Trace(
        {grasp: bread_at_grasp, release: bread_at_grasp},
        {grasp: tool_at_grasp, release: np.array([-0.12, 0.27, 0.12])},
    )
    shift, reason, miss, frame = _placement_shift(
        scene, step, _phase(grasp, release), trace
    )
    assert frame == grasp
    assert shift[2] == pytest.approx(-0.036)
    assert "pinch" not in reason


def test_bread_still_in_the_slot_has_not_left_the_source() -> None:
    scene = scene_for_layout(0)
    step = BreadTransfer("left", "toaster_left_slot", "rear_container")
    source = np.asarray(seated_bread_pose(scene, step.source).position_m)

    class _Centers:
        bread_center_m = {
            "left": [source, source + np.array([0.002, -0.004, 0.0])]
        }

    assert not _bread_left_source(scene, step, _Centers(), 1)
    moved = source + np.array([0.040, 0.010, 0.0])
    _Centers.bread_center_m = {"left": [source, moved]}
    assert float(np.linalg.norm((moved - source)[:2])) >= SOURCE_LEAVE_XY_M
    assert _bread_left_source(scene, step, _Centers(), 1)


def test_a_held_slice_inserts_down_into_the_seat() -> None:
    scene = scene_for_layout(0)
    step = BreadTransfer("right", "rear_container", "toaster_right_slot")
    seated = np.asarray(seated_bread_pose(scene, step.target).position_m)
    grasp, release = 80, 400
    actual = seated + np.array([0.012, -0.008, 0.030])
    tool = actual + np.array([0.001, 0.0, 0.002])
    assert float(np.linalg.norm(actual - tool)) < HELD_SLICE_RADIUS_M
    trace = _Trace({grasp: actual, release: actual}, {grasp: tool, release: tool})
    shift, reason, miss, frame = _placement_shift(
        scene, step, _phase(grasp, release), trace
    )
    assert frame == release
    assert "over the seat" in reason
    assert "inserted 30.0 mm" in reason
    assert shift == pytest.approx(
        _release_shift(seated, actual, target=step.target)
    )
    assert shift[2] == pytest.approx(-0.030)
    assert miss == pytest.approx(float(np.linalg.norm(shift)))


def test_release_shift_does_not_lift_a_slice_off_the_table() -> None:
    seated = np.array([0.09, 0.33, 0.10])
    fallen = seated + np.array([0.04, -0.02, -0.08])
    shift = _release_shift(seated, fallen, target="toaster_left_slot")
    assert shift[:2] == pytest.approx([seated[0] - fallen[0], seated[1] - fallen[1]])
    assert shift[2] == 0.0


def test_release_into_a_container_stays_planar() -> None:
    seated = np.array([-0.12, 0.27, 0.04])
    hovering = seated + np.array([0.006, -0.004, 0.035])
    shift = _release_shift(seated, hovering, target="rear_container")
    assert shift[2] == 0.0
    assert shift[:2] == pytest.approx(
        [seated[0] - hovering[0], seated[1] - hovering[1]]
    )


def test_a_pinched_slice_that_later_drops_does_not_move_the_grasp() -> None:
    scene = scene_for_layout(0)
    step = BreadTransfer("right", "rear_container", "toaster_right_slot")
    grasp, release = 80, 400
    bread_at_grasp = np.array([-0.118, 0.301, 0.040])
    tool_at_grasp = bread_at_grasp + np.array([0.001, -0.001, 0.002])
    assert float(np.linalg.norm(bread_at_grasp - tool_at_grasp)) < PINCHED_SLICE_RADIUS_M
    tool_at_release = np.array([0.090, 0.330, 0.120])
    trace = _Trace(
        {grasp: bread_at_grasp, release: bread_at_grasp},
        {grasp: tool_at_grasp, release: tool_at_release},
    )
    shift, reason, miss, frame = _placement_shift(
        scene, step, _phase(grasp, release), trace
    )
    assert frame == grasp
    assert "dropped after a" in reason
    assert shift == pytest.approx(np.zeros(3))
    assert miss == pytest.approx(float(np.linalg.norm(bread_at_grasp - tool_at_grasp)))


def test_approach_open_is_full_before_the_grasp_and_zero_at_it() -> None:
    frames, grasp = 200, 80
    extra = SLOT_APPROACH_OPEN_RAD
    schedule = approach_open_schedule(
        frames, [(grasp - SLOT_APPROACH_OPEN_LEAD_FRAMES, grasp, extra)]
    )
    assert schedule[grasp] == pytest.approx(0.0)
    assert schedule[grasp + 1] == pytest.approx(0.0)
    held = grasp - SLOT_APPROACH_OPEN_FADE_FRAMES - 1
    assert schedule[held] == pytest.approx(extra)
    assert schedule[grasp - SLOT_APPROACH_OPEN_LEAD_FRAMES] == pytest.approx(extra)
    assert schedule[grasp - SLOT_APPROACH_OPEN_LEAD_FRAMES - 1] == pytest.approx(0.0)


def test_a_second_slot_pick_does_not_open_during_the_first_carry() -> None:
    spec = type("S", (), {})()
    spec.steps = (
        BreadTransfer("left", "toaster_left_slot", "rear_container"),
        BreadTransfer("right", "toaster_right_slot", "front_container"),
    )
    grasp0, release0, grasp1, release1 = 80, 200, 220, 400
    clip = RealClip(
        episode=65,
        layout=0,
        task="task4",
        fps=30,
        anchors=(
            Anchor(grasp0, "toaster", (0.1, 0.3), "grasp"),
            Anchor(release0, "container", (-0.1, 0.27), "release"),
            Anchor(grasp1, "toaster", (0.12, 0.33), "grasp"),
            Anchor(release1, "container", (-0.09, 0.27), "release"),
        ),
        joints_rad=np.zeros((release1 + 1, 6)),
        bias_m={},
    )
    high = np.array([0.09, 0.33, 0.17])
    bread = np.array([0.09, 0.33, 0.13])
    trace = _Trace(
        {
            grasp0: bread,
            release0: bread,
            grasp1: bread,
            release1: bread,
        },
        {
            grasp0: high,
            release0: high,
            grasp1: high,
            release1: high,
        },
    )
    failed = [{"success": True}, {"success": False}]
    windows = slot_empty_grasp_windows(spec, clip, trace, failed)
    assert windows == (
        (max(grasp1 - SLOT_APPROACH_OPEN_LEAD_FRAMES, release0 + 1), grasp1, SLOT_APPROACH_OPEN_RAD),
    )
    assert windows[0][0] == release0 + 1
    schedule = approach_open_schedule(clip.frame_count, windows)
    assert schedule[release0] == pytest.approx(0.0)
    assert schedule[(release0 + grasp1) // 2] == pytest.approx(SLOT_APPROACH_OPEN_RAD)


def test_a_pinched_slot_pick_does_not_get_approach_open() -> None:
    spec = type("S", (), {})()
    spec.steps = (BreadTransfer("left", "toaster_left_slot", "rear_container"),)
    grasp, release = 80, 200
    clip = RealClip(
        episode=1,
        layout=0,
        task="task4",
        fps=30,
        anchors=(
            Anchor(grasp, "toaster", (0.1, 0.3), "grasp"),
            Anchor(release, "container", (-0.1, 0.27), "release"),
        ),
        joints_rad=np.zeros((release + 1, 6)),
        bias_m={},
    )
    bread = np.array([0.09, 0.33, 0.13])
    tool = bread + np.array([0.001, 0.0, 0.002])
    trace = _Trace({grasp: bread, release: bread}, {grasp: tool, release: tool})
    windows = slot_empty_grasp_windows(spec, clip, trace, [{"success": False}])
    assert windows == ()


def test_a_container_miss_does_not_get_approach_open() -> None:
    spec = type("S", (), {})()
    spec.steps = (BreadTransfer("left", "front_container", "toaster_left_slot"),)
    grasp, release = 80, 200
    clip = RealClip(
        episode=1,
        layout=0,
        task="task3",
        fps=30,
        anchors=(
            Anchor(grasp, "container", (-0.1, 0.27), "grasp"),
            Anchor(release, "toaster", (0.1, 0.3), "release"),
        ),
        joints_rad=np.zeros((release + 1, 6)),
        bias_m={},
    )
    bread = np.array([-0.12, 0.27, 0.04])
    tool = bread + np.array([0.01, -0.01, 0.04])
    trace = _Trace({grasp: bread, release: bread}, {grasp: tool, release: tool})
    windows = slot_empty_grasp_windows(spec, clip, trace, [{"success": False}])
    assert windows == ()


def test_mechanism_knots_stay_tight_until_a_wide_retry() -> None:
    assert not _wide_correction("press_switch")
    assert not _wide_correction("move_slider")
    assert _wide_correction("press_switch", widen_mechanisms=True)
    assert _wide_correction("move_slider", widen_mechanisms=True)
    assert _wide_correction("bread_transfer")
    assert _wide_correction("bread_transfer", widen_mechanisms=True)


def test_a_press_next_to_a_slider_is_not_an_isolated_mechanism() -> None:
    from tasks.toaster_v2.replay.runner import _isolated_mechanism

    assert _isolated_mechanism(get_task("task0"))
    assert _isolated_mechanism(get_task("task7"))
    assert not _isolated_mechanism(get_task("task6"))
    assert not _isolated_mechanism(get_task("task5"))
    assert not _isolated_mechanism(get_task("task4"))


def test_slot_late_z_marks_only_slot_source_height_closes() -> None:
    slot = get_task("task8")
    grasp = StepCorrection(
        0,
        "bread_transfer",
        80,
        np.array([0.005, 0.020, -0.040]),
        "grasp followed it 45 mm",
    )
    marked = slot_late_z_corrections(slot, {0: grasp})
    assert marked is not None
    assert marked[0].late_z
    assert marked[0].shift_m == pytest.approx(grasp.shift_m)

    planar = StepCorrection(
        0,
        "bread_transfer",
        80,
        np.array([0.010, 0.010, 0.0]),
        "grasp followed it 14 mm",
    )
    assert slot_late_z_corrections(slot, {0: planar}) is None
    assert abs(float(planar.shift_m[2])) < SLOT_LATE_Z_MIN_M

    box = get_task("task9")
    from_box = StepCorrection(
        0,
        "bread_transfer",
        80,
        np.array([0.005, 0.020, -0.040]),
        "grasp followed it 45 mm",
    )
    assert slot_late_z_corrections(box, {0: from_box}) is None


def test_late_z_puts_height_on_the_tight_bump() -> None:
    frame = 80
    entry = StepCorrection(
        0,
        "bread_transfer",
        frame,
        np.array([0.010, 0.020, -0.040]),
        "grasp followed it 45 mm",
        late_z=True,
    )
    wide, tight = _bucket_corrections({0: entry})
    assert wide[frame] == pytest.approx([0.010, 0.020, 0.0])
    assert tight[frame] == pytest.approx([0.0, 0.0, -0.040])


def test_late_z_keeps_a_release_knot_on_the_wide_plateau() -> None:
    grasp, release = 80, 400
    entry = StepCorrection(
        0,
        "bread_transfer",
        grasp,
        np.array([0.010, 0.020, -0.040]),
        "slice dropped mid-carry",
        secondary_frame=release,
        secondary_shift_m=np.array([0.005, -0.004, -0.018]),
        late_z=True,
    )
    wide, tight = _bucket_corrections({0: entry})
    assert wide[grasp] == pytest.approx([0.010, 0.020, 0.0])
    assert tight[grasp] == pytest.approx([0.0, 0.0, -0.040])
    assert wide[release] == pytest.approx([0.005, -0.004, -0.018])
    assert release not in tight


def test_an_unmarked_slot_knot_stays_all_wide() -> None:
    frame = 80
    entry = StepCorrection(
        0,
        "bread_transfer",
        frame,
        np.array([0.010, 0.020, -0.040]),
        "grasp followed it 45 mm",
    )
    wide, tight = _bucket_corrections({0: entry})
    assert wide[frame] == pytest.approx([0.010, 0.020, -0.040])
    assert not tight


def test_an_isolated_correction_keeps_the_full_plateau() -> None:
    frames, frame = 600, 300
    shift = np.array([0.01, -0.02, 0.003])
    schedule = correction_schedule(frames, {frame: shift})
    assert schedule[frame] == pytest.approx(shift)
    assert schedule[frame - CORRECTION_PLATEAU_FRAMES] == pytest.approx(shift)
    assert schedule[frame + CORRECTION_PLATEAU_FRAMES] == pytest.approx(shift)
    outside = CORRECTION_PLATEAU_FRAMES + CORRECTION_RAMP_FRAMES
    assert schedule[frame - outside] == pytest.approx(np.zeros(3))
    assert schedule[frame + outside] == pytest.approx(np.zeros(3))


def test_mechanism_key_frames_stay_on_the_clip_calibration() -> None:
    locked = (
        StepPhase(step_index=0, key_frame=131, first_frame=0, last_frame=458),
        StepPhase(step_index=1, key_frame=259, first_frame=0, last_frame=458),
        StepPhase(
            step_index=2,
            key_frame=587,
            first_frame=458,
            last_frame=587,
            grasp_frame=483,
        ),
    )
    moved = (
        StepPhase(step_index=0, key_frame=93, first_frame=0, last_frame=458),
        StepPhase(step_index=1, key_frame=259, first_frame=0, last_frame=458),
        StepPhase(
            step_index=2,
            key_frame=587,
            first_frame=458,
            last_frame=587,
            grasp_frame=483,
        ),
    )
    out = lock_mechanism_frames(moved, locked)
    assert out[0].key_frame == 131
    assert out[1].key_frame == 259
    assert out[2].key_frame == 587
    assert out[2].grasp_frame == 483


def test_a_tight_press_bump_dies_before_a_nearby_slider_knot() -> None:
    frames = 400
    press, slider = 154, 200
    schedule = tight_correction_schedule(
        frames,
        {
            press: np.array([0.0, 0.014, 0.0]),
            slider: np.array([0.0, 0.0, 0.004]),
        },
    )
    assert schedule[press] == pytest.approx([0.0, 0.014, 0.0])
    assert schedule[slider] == pytest.approx([0.0, 0.0, 0.004])
    assert schedule[press + 8 + 12][1] == pytest.approx(0.0, abs=1e-9)
    assert schedule[slider - 8 - 12][2] == pytest.approx(0.0, abs=1e-9)


