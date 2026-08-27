"""Contract tests for the simulator-measured local corrections."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tasks.assets.toaster.model import BREAD_BOX_FLOOR_TOP_LOCAL_Z_M
from tasks.toaster.catalog import get_task
from tasks.toaster.environment import make_env
from tasks.toaster.instance import (
    ROCKER_JOINT_NAME,
    SLIDER_JOINT_NAME,
    SWITCH_BODY_BY_COLOR,
    SWITCH_GEOM_BY_COLOR,
    instance_for_task,
    seated_bread_pose,
)
from tasks.toaster.layout import scene_for_layout
from tasks.toaster.replay.clips import clip_for
from tasks.toaster.replay.correction import (
    MAX_LOCAL_SHIFT_M,
    ReplayTrace,
    StepCorrection,
    StepPhase,
    correction_knots,
    grasp_disturbances,
    local_corrections,
    mechanism_bias_knots,
    mechanism_label,
    mechanism_push_axis,
    resolve_phases,
    seat_floor_heights,
    seat_impacts,
)
from tasks.toaster.replay.retarget import (
    CORRECTION_PLATEAU_FRAMES,
    CORRECTION_RAMP_FRAMES,
    anchor_schedule,
    correction_schedule,
    warp_schedule,
)


@pytest.fixture(scope="module")
def env():
    scene = scene_for_layout(0)
    environment = make_env(scene, instance=instance_for_task("task7", scene=scene))
    yield environment
    environment.close()


def _trace(env, clip, frames: int) -> ReplayTrace:
    """A trace of ``frames`` control steps with everything sitting still."""

    trace = ReplayTrace(env.model, clip, offset=0)
    for _ in range(frames):
        trace.bread_center_m["left"].append(np.zeros(3))
        trace.bread_center_m["right"].append(np.zeros(3))
        trace.mechanism_qpos[ROCKER_JOINT_NAME].append(0.0)
        trace.mechanism_qpos[SLIDER_JOINT_NAME].append(0.0)
        trace.tool_m.append(np.zeros(3))
        for name in trace.mechanism_bodies:
            trace.hand_force_n[name].append(np.zeros(3))
        for name in trace.bread_bodies:
            trace.seat_hit[name].append((0.0, "", 0.0))
            trace.hand_hit[name].append(0.0)
        for name in trace.controls:
            trace.control_gap_m[name].append(1.0)
            trace.control_touched[name].append(False)
    return trace


def test_no_correction_reproduces_the_open_loop_schedule():
    scene = scene_for_layout(0)
    clip = clip_for(0, "task0")
    assert warp_schedule(clip, scene) == pytest.approx(anchor_schedule(clip, scene))
    assert warp_schedule(clip, scene, {}) == pytest.approx(anchor_schedule(clip, scene))


def test_a_correction_is_a_local_bump_that_returns_to_zero():
    frames, frame = 600, 300
    shift = np.array([0.01, -0.02, 0.003])
    schedule = correction_schedule(frames, {frame: shift})

    assert schedule[frame] == pytest.approx(shift)
    assert schedule[frame - CORRECTION_PLATEAU_FRAMES] == pytest.approx(shift)
    assert schedule[frame + CORRECTION_PLATEAU_FRAMES] == pytest.approx(shift)
    outside = CORRECTION_PLATEAU_FRAMES + CORRECTION_RAMP_FRAMES
    assert schedule[frame - outside] == pytest.approx(np.zeros(3))
    assert schedule[frame + outside] == pytest.approx(np.zeros(3))
    assert schedule[0] == pytest.approx(np.zeros(3))
    assert schedule[-1] == pytest.approx(np.zeros(3))


def test_two_corrections_do_not_reach_into_each_others_plateau():
    """One step's correction has nothing to say about the step after it."""

    frames = 900
    first, second = 200, 700
    schedule = correction_schedule(
        frames, {first: np.array([0.0, 0.02, 0.0]), second: np.array([0.0, 0.0, 0.015])}
    )
    assert schedule[first] == pytest.approx([0.0, 0.02, 0.0])
    assert schedule[second] == pytest.approx([0.0, 0.0, 0.015])
    middle = (first + second) // 2
    assert schedule[middle] == pytest.approx(np.zeros(3))


def test_a_clip_without_a_mechanism_calibration_adds_no_knot(env):
    """The field is optional, and absent it changes nothing at all."""

    clip = replace(clip_for(0, "task7"), mechanism_bias_m={})
    spec = get_task("task7")
    phases = resolve_phases(clip, spec, _trace(env, clip, 1400))
    assert mechanism_bias_knots(spec, clip, phases) == {}


def test_a_mechanism_calibration_lands_on_its_own_step_only(env):
    """A press and a slider stroke in one clip want different offsets."""

    base = clip_for(0, "task7")
    spec = get_task("task7")
    clip = replace(
        base,
        mechanism_bias_m={"press_switch:white": np.array([-0.008, 0.006, -0.030])},
    )
    # Each step is located by the frame its own joint moved fastest, so the two
    # have to actually move for the phases to separate.
    trace = _trace(env, clip, 1400)
    for index in range(trace.control_index(120), 1400):
        trace.mechanism_qpos[ROCKER_JOINT_NAME][index] = 0.16
    for index in range(trace.control_index(300), 1400):
        trace.mechanism_qpos[SLIDER_JOINT_NAME][index] = 0.0139

    phases = resolve_phases(clip, spec, trace)
    press = next(p for p in phases if p.step_index == 0)
    slider = next(p for p in phases if p.step_index == 1)
    knots = mechanism_bias_knots(spec, clip, phases)

    assert press.key_frame != slider.key_frame
    assert set(knots) == {press.key_frame}
    assert knots[press.key_frame] == pytest.approx([-0.008, 0.006, -0.030])


def test_mechanism_steps_are_named_the_same_way_everywhere():
    steps = get_task("task7").steps
    assert mechanism_label(steps[0]) == "press_switch:white"
    assert mechanism_label(steps[1]) == "move_slider:up"
    assert mechanism_label(get_task("task2").steps[0]) == "press_switch:black"
    assert mechanism_label(get_task("task4").steps[0]) == "move_slider:down"


def test_correction_knots_merge_by_frame():
    entries = {
        0: StepCorrection(0, "press_switch", 100, np.array([0.0, 0.01, 0.0]), "a"),
        1: StepCorrection(1, "move_slider", 100, np.array([0.0, 0.0, 0.02]), "b"),
        2: StepCorrection(2, "bread_transfer", 400, np.array([0.005, 0.0, 0.0]), "c"),
    }
    knots = correction_knots(entries)
    assert set(knots) == {100, 400}
    assert knots[100] == pytest.approx([0.0, 0.01, 0.02])


def test_phases_cover_every_step_in_order(env):
    clip = clip_for(0, "task7")
    spec = get_task("task7")
    phases = resolve_phases(clip, spec, _trace(env, clip, 1400))

    assert [phase.step_index for phase in phases] == [0, 1, 2]
    # The two mechanism steps share the run-up to the grasp and stay ahead of it.
    grasp = next(a for a in clip.anchors if a.kind == "grasp")
    release = next(a for a in clip.anchors if a.kind == "release")
    assert phases[0].last_frame <= grasp.frame
    assert phases[1].last_frame <= grasp.frame
    assert phases[2].key_frame == release.frame
    for phase in phases:
        assert 0 <= phase.first_frame < phase.last_frame <= clip.frame_count
        assert phase.first_frame <= phase.key_frame <= phase.last_frame


def test_a_slice_the_jaws_closed_on_where_it_lay_reports_no_disturbance(env):
    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    assert grasp_disturbances(spec, clip, trace) == {
        "left@toaster_left_slot": {"moved_mm": 0.0, "hand_n": 0.0}
    }


def test_a_slice_shoved_before_the_grasp_reports_how_far_and_how_hard(env):
    """Bumping a slice, waiting for it to settle, then taking it is not a pick."""

    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    grasp = next(a for a in clip.anchors if a.kind == "grasp").frame
    index = trace.control_index(grasp)
    trace.bread_center_m["left"][index] = np.array([0.012, -0.009, 0.0])
    trace.hand_hit["left"][index - 30] = 14.0
    # What the hand does once it has the slice is not a disturbance.
    trace.hand_hit["left"][index + 30] = 99.0

    disturbance = grasp_disturbances(spec, clip, trace)["left@toaster_left_slot"]
    assert disturbance["moved_mm"] == pytest.approx(15.0, abs=0.1)
    assert disturbance["hand_n"] == pytest.approx(14.0)


def test_a_placement_that_touched_nothing_on_the_way_in_reports_no_impact(env):
    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    impacts = seat_impacts(env.model, env.data, spec, clip, trace)
    assert impacts == {"left->rear_container": {"peak_n": 0.0, "height_mm": 0.0}}


def test_a_placement_that_caught_the_rim_reports_how_hard_and_how_high(env):
    """A rim strike and a slice arriving on the floor are both contacts."""

    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    grasp = next(a for a in clip.anchors if a.kind == "grasp").frame
    release = next(a for a in clip.anchors if a.kind == "release").frame
    floor = seat_floor_heights(env.model, env.data)["rear_container"]
    trace.seat_hit["left"][trace.control_index(grasp) + 5] = (
        4.0, "rear_container", floor + 0.045
    )
    trace.seat_hit["left"][trace.control_index(release)] = (
        21.0, "rear_container", floor + 0.001
    )
    # A contact on another seat on the way past is not this placement's.
    trace.seat_hit["left"][trace.control_index(grasp) + 6] = (
        99.0, "front_container", floor + 0.045
    )
    impacts = seat_impacts(env.model, env.data, spec, clip, trace)
    assert impacts["left->rear_container"]["peak_n"] == pytest.approx(21.0)
    assert impacts["left->rear_container"]["height_mm"] == pytest.approx(1.0, abs=0.1)


def test_every_seat_reports_its_own_floor(env):
    floors = seat_floor_heights(env.model, env.data)
    assert set(floors) == {
        "toaster_left_slot", "toaster_right_slot", "front_container", "rear_container"
    }
    box_floor = env.scene.bread_box_center_m[2] + BREAD_BOX_FLOOR_TOP_LOCAL_Z_M
    assert floors["front_container"] == pytest.approx(box_floor)
    assert floors["rear_container"] == pytest.approx(box_floor)
    assert floors["toaster_left_slot"] > floors["front_container"]


def test_a_placement_is_corrected_over_the_seat_and_never_downward(env):
    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    phase = StepPhase(step_index=2, key_frame=587, first_frame=500, last_frame=708)
    seat = np.asarray(seated_bread_pose(env.scene, "rear_container").position_m)
    index = trace.control_index(phase.key_frame)
    # The slice is held 20 mm short of the seat and 40 mm above it.
    trace.bread_center_m["left"][index] = seat + np.array([0.02, 0.0, 0.04])
    trace.tool_m[index] = seat + np.array([0.02, 0.0, 0.04])

    updated, applied, residuals = local_corrections(
        spec,
        env.scene,
        env.model,
        env.data,
        phases=[phase],
        trace=trace,
        step_results=[{"success": True}, {"success": True}, {"success": False}],
        corrections={},
    )
    shift = updated[2].shift_m
    assert shift[:2] == pytest.approx([-0.02, 0.0])
    # The drop is gravity's job; driving it down jams the slice into the seat.
    assert shift[2] == 0.0
    assert residuals[2] == pytest.approx(0.02)
    assert applied[0]["step_index"] == 2


def test_a_slice_out_of_the_jaws_is_not_a_local_miss(env):
    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    phase = StepPhase(step_index=2, key_frame=587, first_frame=500, last_frame=708)
    seat = np.asarray(seated_bread_pose(env.scene, "rear_container").position_m)
    index = trace.control_index(phase.key_frame)
    trace.bread_center_m["left"][index] = seat + np.array([0.02, 0.0, 0.0])
    trace.tool_m[index] = seat + np.array([0.4, 0.0, 0.3])

    updated, _, residuals = local_corrections(
        spec,
        env.scene,
        env.model,
        env.data,
        phases=[phase],
        trace=trace,
        step_results=[{"success": True}, {"success": True}, {"success": False}],
        corrections={},
    )
    assert updated == {}
    assert residuals[2] == pytest.approx(0.02)


def test_a_press_that_never_touched_the_button_is_not_pushed_harder(env):
    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    phase = StepPhase(step_index=0, key_frame=96, first_frame=0, last_frame=458)

    updated, applied, residuals = local_corrections(
        spec,
        env.scene,
        env.model,
        env.data,
        phases=[phase],
        trace=trace,
        step_results=[{"success": False}, {"success": True}, {"success": True}],
        corrections={},
    )
    assert updated == {}
    assert applied == []
    assert residuals[0] > 0.0


def test_a_press_that_stalled_on_the_button_is_pushed_the_rest_of_the_way(env):
    clip = clip_for(0, "task7")
    spec = get_task("task7")
    trace = _trace(env, clip, 1400)
    phase = StepPhase(step_index=0, key_frame=96, first_frame=0, last_frame=458)
    for index in range(trace.control_index(50), trace.control_index(150)):
        trace.control_touched[SWITCH_GEOM_BY_COLOR["white"]][index] = True
        trace.mechanism_qpos[ROCKER_JOINT_NAME][index] = 0.10

    updated, _, _ = local_corrections(
        spec,
        env.scene,
        env.model,
        env.data,
        phases=[phase],
        trace=trace,
        step_results=[{"success": False}, {"success": True}, {"success": True}],
        corrections={},
    )
    axis = mechanism_push_axis(env.model, env.data, spec.steps[0])
    shift = updated[0].shift_m
    assert float(np.linalg.norm(shift)) < MAX_LOCAL_SHIFT_M
    assert shift / np.linalg.norm(shift) == pytest.approx(axis, abs=1e-9)
    # 0.05 rad of rocker left, at 50 mm of button travel per radian, plus 2 mm.
    assert float(np.linalg.norm(shift)) == pytest.approx(0.0045, abs=1e-4)


def test_a_push_along_the_travel_scores_one_and_a_sideways_lean_scores_zero(env):
    """Reaching the endpoint is the terminal state; this is how it got there."""

    clip = clip_for(0, "task7")
    trace = _trace(env, clip, 1400)
    phase = StepPhase(step_index=0, key_frame=96, first_frame=0, last_frame=458)
    axis = np.array([0.0, 1.0, 0.0])
    body = SWITCH_BODY_BY_COLOR["white"]
    window = range(trace.control_index(0), trace.control_index(458) + 1)

    for index in window:
        trace.hand_force_n[body][index] = axis * 3.0
    assert trace.mechanism_drive(body, axis, phase) == pytest.approx(1.0)

    for index in window:
        trace.hand_force_n[body][index] = np.array([0.0, 0.0, -9.0])
    assert trace.mechanism_drive(body, axis, phase) == pytest.approx(0.0)

    # Half the push carries the control, half only leans on it.
    for index in window:
        trace.hand_force_n[body][index] = np.array([0.0, 4.0, -3.0])
    assert trace.mechanism_drive(body, axis, phase) == pytest.approx(0.8)


def test_a_mechanism_nobody_touched_has_no_drive_to_report(env):
    clip = clip_for(0, "task7")
    trace = _trace(env, clip, 1400)
    phase = StepPhase(step_index=0, key_frame=96, first_frame=0, last_frame=458)
    assert trace.mechanism_drive(
        SWITCH_BODY_BY_COLOR["white"], np.array([0.0, 1.0, 0.0]), phase
    ) == 0.0


def test_the_white_button_is_pushed_away_from_the_robot(env):
    axis = mechanism_push_axis(env.model, env.data, get_task("task3").steps[0])
    assert axis == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)


def test_the_black_button_is_pushed_away_from_the_robot_as_well(env):
    axis = mechanism_push_axis(env.model, env.data, get_task("task2").steps[0])
    assert axis == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)


def test_the_slider_is_driven_along_its_own_rail(env):
    down = mechanism_push_axis(env.model, env.data, get_task("task4").steps[0])
    up = mechanism_push_axis(env.model, env.data, get_task("task5").steps[0])
    assert down == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    assert up == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)


@pytest.mark.parametrize(
    "location", ("toaster_left_slot", "toaster_right_slot", "front_container",
                 "rear_container")
)
def test_a_seat_pose_is_where_the_layout_lays_a_slice_out(location):
    scene = scene_for_layout(2)
    pose = seated_bread_pose(scene, location)
    profile = "toaster_tilted_white_up" if location.startswith("toaster") else (
        "containers_tilted_white_up"
    )
    from tasks.toaster.instance import instance_from_profile

    instance = instance_from_profile(profile, scene=scene)
    side = "left" if location in ("toaster_left_slot", "front_container") else "right"
    assert pose.position_m == pytest.approx(instance.bread_poses[side].position_m)
