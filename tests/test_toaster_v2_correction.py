from __future__ import annotations

import numpy as np
import pytest

from tasks.toaster_v2.catalog import BreadTransfer
from tasks.toaster_v2.instance import seated_bread_pose
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v2.replay.correction import (
    HELD_SLICE_RADIUS_M,
    MAX_LOCAL_SHIFT_M,
    MAX_SLOT_AXIS_M,
    PINCHED_SLICE_RADIUS_M,
    SOURCE_LEAVE_XY_M,
    StepPhase,
    _bread_left_source,
    _limit_transfer_shift,
    _placement_shift,
    lock_mechanism_frames,
)
from tasks.toaster_v2.replay.retarget import (
    CORRECTION_PLATEAU_FRAMES,
    CORRECTION_RAMP_FRAMES,
    correction_schedule,
    tight_correction_schedule,
)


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


def test_a_held_slice_still_moves_only_horizontally_over_the_seat() -> None:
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
    assert shift == pytest.approx([seated[0] - actual[0], seated[1] - actual[1], 0.0])
    assert shift[2] == 0.0
    assert miss == pytest.approx(float(np.linalg.norm(shift)))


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


