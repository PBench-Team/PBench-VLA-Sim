from __future__ import annotations

import itertools

from tasks.common.arm import Arm


def test_action_boundary_alignment_waits_on_current_target() -> None:
    arm = Arm.__new__(Arm)
    arm.action_hold_frames = 2
    arm.control_tick_index = 3
    waits = []

    def step_frames(frames: int) -> None:
        waits.append(frames)
        arm.control_tick_index += frames

    arm.step_frames = step_frames  # type: ignore[method-assign]

    assert arm.align_action_boundary() == 1
    assert arm.control_tick_index == 4
    assert waits == [1]
    assert arm.align_action_boundary() == 0
    assert waits == [1]


def test_step_frames_track_30_hz_wall_time() -> None:
    import mujoco

    arm = Arm.__new__(Arm)
    arm.m = mujoco.MjModel.from_xml_string(
        "<mujoco><option timestep='0.001'/><worldbody/></mujoco>"
    )
    arm.d = mujoco.MjData(arm.m)
    arm.rec = None
    arm.control_tick_index = 0

    for tick in range(1, 61):
        arm.step_frames(1)
        assert abs(arm.d.time - tick / 30) <= 0.00067
    assert arm.control_tick_index == 60
    assert round(arm.d.time * 1000) == 2000


def test_gravity_feedforward_holds_links_on_target() -> None:
    import mujoco
    import numpy as np

    from tasks.common.robot_asset import SO101_MODEL_XML

    model = mujoco.MjModel.from_xml_path(str(SO101_MODEL_XML))
    reach = np.array([0.0, 0.9, -0.8, 1.2, 0.0, 0.2])
    rigid = mujoco.MjData(model)
    rigid.qpos[Arm(model, rigid).qadr] = reach
    mujoco.mj_kinematics(model, rigid)
    errors, tcp_errors, encoder_offsets = {}, {}, {}
    for feedforward in (False, True):
        data = mujoco.MjData(model)
        arm = Arm(model, data, gravity_feedforward=feedforward)
        arm.init_rest(settle=30, pose=reach)
        errors[feedforward] = np.abs(arm.pose_qpos()[:5] - reach[:5]).max()
        tcp_errors[feedforward] = np.linalg.norm(
            arm.tcp_pos() - rigid.site_xpos[arm.tcp]
        )
        encoder_offsets[feedforward] = arm.qpos() - arm.pose_qpos()
        np.testing.assert_allclose(arm.target, reach)
    assert errors[False] > np.radians(1.0)
    assert tcp_errors[False] > 0.010
    assert errors[True] < np.radians(0.5)
    assert tcp_errors[True] < 0.002
    # The encoders read above the sagging links, like the real follower.
    assert len(Arm(model, mujoco.MjData(model)).flex_index) == 3
    assert np.abs(encoder_offsets[True][1:4]).max() > np.radians(1.0)


def test_feedforward_tracks_moving_target_and_drops_velocity_preload() -> None:
    import mujoco
    import numpy as np

    from tasks.common.robot_asset import SO101_MODEL_XML

    model = mujoco.MjModel.from_xml_path(str(SO101_MODEL_XML))
    model.opt.timestep = 0.001  # task scenes; the cadence assumes 1 ms physics steps
    start = np.array([0.0, 0.9, -0.8, 1.2, 0.0, 0.2])
    goal = np.array([0.3, 0.5, -0.3, 1.0, 0.2, 0.2])
    data = mujoco.MjData(model)
    arm = Arm(model, data, gravity_feedforward=True)
    arm.init_rest(settle=30, pose=start)
    lag = []
    original_step = arm.step_frames

    def step_and_measure(frames: int) -> None:
        original_step(frames)
        lag.append(np.abs(arm.pose_qpos()[:5] - arm.target[:5]).max())

    arm.step_frames = step_and_measure  # type: ignore[method-assign]
    arm.move_ctrl(goal, 30)
    # Damping and friction preload: the soft elbow would otherwise trail by about 2 degrees.
    assert max(lag[5:]) < np.radians(0.8)
    expected = goal.copy()
    expected[:5] += arm.gravity_offset(goal)
    np.testing.assert_allclose(data.ctrl[arm.aids], expected)


def test_payload_feedforward_fades_out_without_a_step() -> None:
    import mujoco
    import numpy as np

    from tasks.common.robot_asset import SO101_MODEL_XML

    model = mujoco.MjModel.from_xml_path(str(SO101_MODEL_XML))
    q = np.array([0.0, 0.9, -0.8, 1.2, 0.0, 0.2])
    arm = Arm(model, mujoco.MjData(model), gravity_feedforward=True)
    bare = arm.gravity_offset(q)
    arm.hold_payload("moving_jaw_so101_v1")
    loaded = arm.gravity_offset(q)
    assert np.abs(loaded - bare).max() > np.radians(0.2)
    arm.hold_payload(None, fade_frames=4)
    arm.hold_payload(None, fade_frames=40)  # a fade under way keeps running
    controls = []
    for _ in range(4):
        arm.command(q)
        controls.append(arm.d.ctrl[arm.aids][:5] - q[:5])
    for tick, control in enumerate(controls):
        np.testing.assert_allclose(control, bare + (1 - tick / 4) * (loaded - bare))
    np.testing.assert_allclose(arm.gravity_offset(q), bare)
    arm.hold_payload("moving_jaw_so101_v1")
    arm.hold_payload(None)
    np.testing.assert_allclose(arm.gravity_offset(q), bare)


def test_move_chain_comes_to_rest_at_a_turn_back_and_keeps_the_path() -> None:
    import numpy as np

    arm = Arm.__new__(Arm)
    arm.action_hold_frames = 1
    arm.control_tick_index = 0
    arm.gravity_feedforward = True
    arm.lo, arm.hi = np.full(6, -3.0), np.full(6, 3.0)
    arm._target = np.zeros(6)
    commands = []

    def command(q, velocity=None) -> None:
        arm._target = np.asarray(q, float).copy()
        if velocity is not None:
            commands.append((arm._target.copy(), np.asarray(velocity)))

    arm.command = command  # type: ignore[method-assign]
    arm.step_frames = lambda frames: None  # type: ignore[method-assign]
    # Lift, a carry that turns partly back, then a lower that turns back again,
    # chained with overlap (turn cosines -0.32 at both waypoints).
    up = np.array([0.0, -0.4, 0.0, 0.0, 0.0, 0.0])
    carry = np.array([0.3, -0.3, 0.0, 0.0, 0.0, 0.0])
    lower = np.array([0.3, -0.6, 0.0, 0.0, 0.0, 0.0])
    entered = []
    arm.move_chain(
        [([up, carry], 30, "early_peak"), ([lower], 20, "min_jerk")],
        0.3,
        entered.append,
    )

    speeds = [np.linalg.norm(v[:5]) for _, v in commands]
    for corner in (up, carry):
        hits = [
            i for i, (q, _) in enumerate(commands) if np.allclose(q, corner, atol=1e-9)
        ]
        assert hits, "the reference passes exactly through every sharp waypoint"
        assert speeds[hits[0]] < 0.1 and speeds[hits[0] + 1] < 0.6
    assert max(np.abs(np.diff([v[1] for _, v in commands]))) < 0.8
    assert entered == [0, 1]
    np.testing.assert_allclose(commands[-1][0], lower)


def test_despike_joint_path_removes_single_ik_branch_jump() -> None:
    import numpy as np

    from tasks.common.arm import despike_joint_path

    straight = [np.array([0.0, 0.1 * k, -0.1 * k, 0.0, 0.0, 0.3]) for k in range(5)]
    spiked = [q.copy() for q in straight]
    spiked[2][1] += 0.4  # one node on another IK branch: the path turns back twice
    smoothed = despike_joint_path(spiked)

    np.testing.assert_allclose(smoothed[0], spiked[0])
    np.testing.assert_allclose(smoothed[-1], spiked[-1])
    steps = np.diff(np.array(smoothed)[:, :5], axis=0)
    cosines = [
        float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        for a, b in itertools.pairwise(steps)
    ]
    assert min(cosines) > -0.15
    # A path without turn-backs is returned unchanged.
    for kept, original in zip(despike_joint_path(straight), straight, strict=True):
        np.testing.assert_allclose(kept, original)


def test_move_chain_blends_ordinary_corners_into_a_smooth_velocity() -> None:
    import numpy as np

    from tasks.common.arm import PATH_BLEND_RAD

    arm = Arm.__new__(Arm)
    arm.action_hold_frames = 1
    arm.control_tick_index = 0
    arm.gravity_feedforward = True
    arm.lo, arm.hi = np.full(6, -3.0), np.full(6, 3.0)
    arm._target = np.zeros(6)
    commands = []

    def command(q, velocity=None) -> None:
        arm._target = np.asarray(q, float).copy()
        if velocity is not None:
            commands.append((arm._target.copy(), np.asarray(velocity)))

    arm.command = command  # type: ignore[method-assign]
    arm.step_frames = lambda frames: None  # type: ignore[method-assign]
    # A 90 degree corner (cos 0, not a turn-back) inside one fast move.
    corner = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([0.6, 0.6, 0.0, 0.0, 0.0, 0.0])
    checked = []

    def blend_is_clear(moves, curve) -> bool:
        checked.append((moves, curve))
        return True

    arm.move_chain([([corner, goal], 30, "cruise")], blend_is_clear=blend_is_clear)
    assert [moves for moves, _ in checked] == [(0,)]

    velocities = [v[:5] for _, v in commands if np.linalg.norm(v[:5]) > 1e-6]
    turns = [
        np.degrees(
            np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
        )
        for a, b in itertools.pairwise(velocities)
    ]
    assert max(turns) < 60.0  # spread over several frames, not one 90 degree step
    # The blend stays within the reach of the corner and ends on the goal.
    closest = min(np.linalg.norm(q[:5] - corner[:5]) for q, _ in commands)
    assert closest < PATH_BLEND_RAD
    np.testing.assert_allclose(commands[-1][0], goal)


def _recording_arm():
    import numpy as np

    arm = Arm.__new__(Arm)
    arm.action_hold_frames = 1
    arm.control_tick_index = 0
    arm.gravity_feedforward = True
    arm.lo, arm.hi = np.full(6, -3.0), np.full(6, 3.0)
    arm._target = np.zeros(6)
    commands = []

    def command(q, velocity=None) -> None:
        arm._target = np.asarray(q, float).copy()
        commands.append(arm._target.copy())

    arm.command = command  # type: ignore[method-assign]
    arm.step_frames = lambda frames: None  # type: ignore[method-assign]
    return arm, commands


def test_move_chain_keeps_unchecked_or_rejected_corners_on_the_polyline() -> None:
    # The blend leaves the checked polyline: without a check, or where it fails, the
    # reference turns at the corner itself and never leaves the two legs.
    import numpy as np

    corner = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([0.6, 0.6, 0.0, 0.0, 0.0, 0.0])
    for check in (None, lambda moves, curve: False):
        arm, commands = _recording_arm()
        arm.move_chain([([corner, goal], 30, "cruise")], blend_is_clear=check)
        for q in commands:
            on_first = abs(q[1]) < 1e-12 and -1e-12 <= q[0] <= 0.6 + 1e-12
            on_second = abs(q[0] - 0.6) < 1e-12
            assert on_first or on_second


def test_move_chain_checks_a_junction_blend_under_both_moves() -> None:
    import numpy as np

    corner = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([0.6, 0.6, 0.0, 0.0, 0.0, 0.0])
    # A node inserted on a segment (collinear) is blended without a check.
    middle = np.array([0.6, 0.3, 0.0, 0.0, 0.0, 0.2])
    arm, _ = _recording_arm()
    seen = []
    arm.move_chain(
        [([corner], 30, "cruise"), ([middle, goal], 30, "cruise")],
        0.3,
        blend_is_clear=lambda moves, curve: seen.append(moves) or True,
    )
    assert seen == [(0, 1)]


def test_gripper_closes_quickly_midway_home() -> None:
    import numpy as np

    from tasks.common.motion_style import HOME_CLOSE_PROGRESS, gripper_closing_path

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.6])
    home = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    path = gripper_closing_path(start, [home])

    # The arm path is unchanged: every node lies on the straight joint segment.
    for q in path:
        np.testing.assert_allclose(q[1:5], 0.0)
    progress = [float(q[0]) for q in path]
    grip = [float(q[5]) for q in path]
    assert progress == sorted(progress)
    assert np.isclose(progress[0], HOME_CLOSE_PROGRESS[0]) and np.isclose(grip[0], 0.6)
    assert np.isclose(progress[1], HOME_CLOSE_PROGRESS[1]) and np.isclose(grip[1], 0.0)
    np.testing.assert_allclose(path[-1], home)


class _HeightArm:
    """Stand-in for ``Arm.rigid_tcp``: the TCP height is the first joint."""

    def rigid_tcp(self, q_arm):
        import numpy as np

        return np.array([0.0, 0.0, float(q_arm[0])])


def test_descend_splits_at_the_human_transit_boundary() -> None:
    import numpy as np

    from tasks.common.motion_style import STYLE_SPLIT_RISE_M, split_at_rise

    def q(z, grip=0.5):
        return np.array([z, 0.0, 0.0, 0.0, 0.0, grip])

    head, tail = split_at_rise(_HeightArm(), [q(0.10), q(0.06), q(0.02), q(0.0)])
    assert np.isclose(head[-1][0], STYLE_SPLIT_RISE_M)
    assert [float(p[0]) for p in head[:-1]] == [0.06]
    assert [float(p[0]) for p in tail] == [0.02, 0.0]
    # A move that starts below the split height is all slow descend.
    head, tail = split_at_rise(_HeightArm(), [q(0.03), q(0.01), q(0.0)])
    assert head == [] and len(tail) == 2


def test_regroup_joins_the_fast_part_of_the_descent_to_the_approach() -> None:
    import numpy as np

    from tasks.common.motion_style import regroup_near_target

    def q(z):
        return np.array([z, 0.0, 0.0, 0.0, 0.0, 0.5])

    moves = regroup_near_target(
        _HeightArm(),
        q(0.20),
        [
            ("approach", [q(0.09)], "approach"),
            ("descend", [q(0.06), q(0.0)], "descend"),
        ],
        {"transit": 0.2},
    )
    assert [(family, pause) for family, _, _, pause in moves] == [
        ("approach", 0.0),
        ("descend", 0.2),
    ]
    approach, descend = moves[0][1], moves[1][1]
    assert [round(float(p[0]), 3) for p in approach] == [0.09, 0.06, 0.035]
    assert [float(p[0]) for p in descend] == [0.0]
    # A long vertical lower into a box (box-transport fallback) stays one slow move;
    # the sampled hover then precedes all of it.
    moves = regroup_near_target(
        _HeightArm(),
        q(0.0),
        [("lift", [q(0.13)], "lift"), ("lower", [q(0.0)], "lower")],
        {"descend_place": 0.2},
    )
    assert [(family, len(path), pause) for family, path, _, pause in moves] == [
        ("lift", 1, 0.0),
        ("lower", 1, 0.2),
    ]


def test_gripper_tail_ramp_keeps_the_arm_path() -> None:
    import numpy as np

    from tasks.common.motion_style import STYLE_GRIPPER_TAIL_PROGRESS, gripper_ramp_path

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.6])
    path = gripper_ramp_path(
        start,
        [np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.6])],
        STYLE_GRIPPER_TAIL_PROGRESS,
        0.4,
    )
    for q in path:
        np.testing.assert_allclose(q[1:5], 0.0)
    assert np.isclose(path[0][0], STYLE_GRIPPER_TAIL_PROGRESS[0])
    assert np.isclose(path[0][5], 0.6)
    assert np.isclose(path[-1][0], 1.0) and np.isclose(path[-1][5], 0.4)


def test_settled_gripper_ramp_still_moves_when_the_arm_stops() -> None:
    # Under the min_jerk tail of the arm the settle ramp keeps the gripper moving at
    # the last frames instead of stopping together with the arm.
    import numpy as np

    from tasks.common.motion_style import (
        STYLE_GRIPPER_TAIL_PROGRESS,
        gripper_ramp_path,
        profile_position,
    )

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.6])
    goal = [np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.6])]

    def gripper_at(path, t):
        arm = profile_position("min_jerk", t)
        xs = [0.0, *(float(q[0]) for q in path)]
        gs = [0.6, *(float(q[5]) for q in path)]
        return np.interp(arm, xs, gs)

    linear = gripper_ramp_path(start, goal, STYLE_GRIPPER_TAIL_PROGRESS, 0.4)
    settled = gripper_ramp_path(
        start, goal, STYLE_GRIPPER_TAIL_PROGRESS, 0.4, settle=True
    )
    for path in (linear, settled):
        np.testing.assert_allclose([q[1:5] for q in path], 0.0)
        assert np.isclose(path[-1][5], 0.4)
    tail = 1.0 - 1.0 / 30.0
    linear_speed = gripper_at(linear, tail) - 0.4
    settled_speed = gripper_at(settled, tail) - 0.4
    assert settled_speed > 4.0 * linear_speed


def test_object_pauses_are_reproducible_and_differ_between_objects() -> None:
    import numpy as np

    from tasks.common.motion_style import object_pauses, sample_motion_style
    from tasks.desk01_v2.expert.style import DESK_MOTION_STYLE_SPEC as spec

    styles = [
        sample_motion_style(np.random.default_rng(seed), spec) for seed in range(20)
    ]
    for style in styles:
        assert object_pauses(spec, style, 1) == object_pauses(spec, style, 1)
    assert any(object_pauses(spec, s, 0) != object_pauses(spec, s, 1) for s in styles)
    assert set(object_pauses(spec, styles[0], 0)) == {
        "transit",
        "descend",
        "lift",
        "descend_place",
        "retreat",
    }


def test_arc_leaves_along_the_lift_tilt_and_arrives_straight_down() -> None:
    import math

    from tasks.common.motion_style import arc_ease, arc_launch

    tilt, z0, control_z, horizontal = math.radians(25.0), 0.03, 0.25, 0.25
    launch = arc_launch(tilt, z0, control_z, horizontal)
    step = 1e-5
    # Start tangent: horizontal / vertical rate equals tan(tilt).
    dxy = horizontal * arc_ease(step, launch) / step
    dz = 2.0 * (control_z - z0)
    assert math.isclose(math.atan2(dxy, dz), tilt, rel_tol=1e-3)
    # Arrival is vertical and the progress is monotonic.
    assert (1.0 - arc_ease(1.0 - step, launch)) / step < 1e-3
    values = [arc_ease(i / 100, launch) for i in range(101)]
    assert values == sorted(values) and math.isclose(values[-1], 1.0)


def test_round_corner_checks_the_join_to_a_point_off_the_after_leg() -> None:
    # The corner is rounded toward ``after``; the stretch from the curve end on to
    # ``after`` is not a checked edge of the caller and must be checked too.
    import numpy as np

    from tasks.common.arm import round_corner

    before = np.zeros(6)
    corner = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    after = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    edges = []
    curve = round_corner(
        before, corner, after, lambda a, b: edges.append((a, b)) or True
    )
    assert curve is not None
    assert any(np.allclose(b, after) and not np.allclose(a, after) for a, b in edges)
    # A blocked join rejects every reach.
    blocked = round_corner(
        before, corner, after, lambda a, b: not np.allclose(b, after)
    )
    assert blocked is None


def test_transport_arc_targets_end_on_the_lower_start() -> None:
    import math

    import numpy as np

    from tasks.common.motion_style import transport_arc_targets

    start = np.array([0.0, 0.2, 0.03])
    end = np.array([0.15, 0.25, 0.08])
    nodes = transport_arc_targets(
        start,
        end,
        0.13,
        tilt_rad=math.radians(20.0),
        step_m=0.035,
        yaw_start=0.1,
        yaw_delta=1.2,
        yaw_step_rad=math.radians(30.0),
    )
    assert len(nodes) >= 4
    np.testing.assert_allclose(nodes[-1][0], end)
    assert math.isclose(nodes[-1][1], 1.3)
    heights = [target[2] for target, _ in nodes]
    assert max(heights) == max(heights[1:-1]) and max(heights) <= 0.13 + 1e-9


def test_release_command_crosses_the_squeeze_gap_first() -> None:
    # The held command sits below the squeezed jaw; the release path reaches the
    # measured opening within its first STYLE_RELEASE_GAP_SHARE, then opens on.
    import numpy as np

    from tasks.common.motion_style import (
        STYLE_RELEASE_GAP_SHARE,
        STYLE_RELEASE_RISE_M,
        release_rise_path,
    )

    drop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.05])
    above = np.array([0.10, 0.0, 0.0, 0.0, 0.0, -0.05])
    gap, target = release_rise_path(_HeightArm(), drop, above, 0.5, -0.05, 0.2)
    assert np.isclose(target[0], STYLE_RELEASE_RISE_M) and target[5] == 0.5
    assert np.isclose(gap[0], STYLE_RELEASE_GAP_SHARE * STYLE_RELEASE_RISE_M)
    assert gap[5] == 0.2
    # Without a gap (measured opening not above the command) it is one move.
    assert len(release_rise_path(_HeightArm(), drop, above, 0.5, -0.05, -0.06)) == 1


def test_sag_shift_weight_fades_near_home() -> None:
    import numpy as np

    from tasks.common.arm import sag_shift_weight
    from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD

    home = ROBOT_INITIAL_QPOS_RAD.copy()
    half = home.copy()
    half[1] += np.radians(5.0)
    far = home.copy()
    far[1] += np.radians(15.0)
    np.testing.assert_allclose(sag_shift_weight(home), 0.0, atol=1e-12)
    np.testing.assert_allclose(sag_shift_weight(half), 0.5, atol=1e-6)
    np.testing.assert_allclose(sag_shift_weight(far), 1.0, atol=1e-12)
