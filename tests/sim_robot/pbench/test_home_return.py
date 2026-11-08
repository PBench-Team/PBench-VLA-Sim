"""Runner auto-home (open, retreat, planned transit, hold) on recorded PBench stalls."""

import json
from pathlib import Path

import mujoco
import numpy as np

from so101_sim_robot.pbench.home_return import (
    AUTO_HOME_STRATEGY,
    PLAN_CLEARANCE_M,
    PLAN_MARGIN_M,
    _Executor,
    _open,
    _plan,
    _Planner,
    _retreat_directions,
    auto_home,
)
from so101_sim_robot.pbench.scenes import _set_free_body_pose, make_scene
from so101_sim_robot.pbench.scoring import HomeTracker
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/pbench"
TOLERANCES = np.full(6, 0.04)


def _microwave_stall(case_id: str):
    """Current geometry, positions from the 30k-run terminal state, gripper against the open door."""
    fixture = json.loads((FIXTURES / "microwave_contact_release.json").read_text())
    case = next(row for row in fixture["terminal_cases"] if row["id"] == case_id)
    scene = make_scene(case["task_id"], case["initial_layout"])
    state = case["terminal_state"]
    scene.data.qpos[scene.arm.qadr] = state["robot_qpos_rad"]
    _set_free_body_pose(scene.env, "tiramisu", state["tiramisu"])
    for key, name in {
        "door_angle_rad": "microwave_right_door_joint",
        "drawer_extension_m": "microwave_drawer_joint",
        "knob_angle_rad": "microwave_lever_joint",
    }.items():
        scene.data.qpos[scene.model.joint(name).qposadr[0]] = state["mechanisms"][key]
    scene.data.qvel[:] = 0.0
    scene.data.ctrl[scene.arm.aids] = scene.arm.qpos()
    mujoco.mj_forward(scene.model, scene.data)
    return scene


def test_open_door_stall_returns_home_without_dragging_the_door():
    # A straight joint interpolation to this home re-hooks the jaws on the door's top edge.
    scene = _microwave_stall("3-3_round3")
    try:
        door = scene.model.joint("microwave_right_door_joint").qposadr[0]
        door_before = float(scene.data.qpos[door])
        result = auto_home(scene, ROBOT_INITIAL_QPOS_RAD, TOLERANCES, control_hz=30)
        assert result["success"] is True
        assert result["strategy"] == AUTO_HOME_STRATEGY
        assert [p["phase"] for p in result["phases"][:3]] == ["open", "retreat", "transit"]
        assert result["phases"][1]["success"] is True
        assert result["phases"][2]["path"] in {"direct", "lift_first", "wrist_last", "rrt_connect"}
        assert np.max(np.abs(scene.arm.qpos() - ROBOT_INITIAL_QPOS_RAD)) < 0.04
        assert abs(float(scene.data.qpos[door]) - door_before) < 0.15
        limit = max(result["rate_limit_rad"], result["grip_rate_limit_rad"])
        assert result["max_command_delta_rad"] <= limit + 1e-9
    finally:
        scene.close()


def test_auto_home_is_deterministic():
    commands = []
    for _ in range(2):
        scene = _microwave_stall("3-2_round2")
        try:
            sent = []
            auto_home(
                scene, ROBOT_INITIAL_QPOS_RAD, TOLERANCES, control_hz=30, on_command=sent.append
            )
            commands.append(np.array(sent))
        finally:
            scene.close()
    assert commands[0].shape == commands[1].shape
    assert np.array_equal(commands[0], commands[1])


def test_free_pose_plans_direct_route_and_closes_first():
    scene = _microwave_stall("3-2_round2")
    try:
        start = np.r_[np.radians([20.0, -40.0, 60.0, 40.0, 0.0]), np.radians(35.0)]
        scene.data.qpos[scene.arm.qadr] = start
        mujoco.mj_forward(scene.model, scene.data)
        path, info = _plan(scene, start, np.asarray(ROBOT_INITIAL_QPOS_RAD), seed=0)
        assert info["path"] == "direct"
        assert info["close_first"] is True
        assert np.array_equal(path[0], start)
        assert np.array_equal(path[-1], ROBOT_INITIAL_QPOS_RAD)
    finally:
        scene.close()


def test_planner_sees_explicit_pair_near_misses():
    # Jaw-door contacts are explicit <pair>s, which ignore geom margins.  Closing the jaw here passes
    # 2 mm from the open door; with only the robot geom margins inflated this read as 8 mm.
    scene = _microwave_stall("3-2_round2")
    try:
        start = np.r_[np.radians([0.0, -40.0, 60.0, 40.0, 0.0]), np.radians(35.0)]
        scene.data.qpos[scene.arm.qadr] = start
        mujoco.mj_forward(scene.model, scene.data)
        planner = _Planner(scene)
        # Where along the closing it passes depends on the static link sag of this pose.
        env = min(planner.clearance(np.r_[start[:5], np.radians(g)])[0] for g in (30.0, 25.0, 20.0))
        assert env < PLAN_CLEARANCE_M
        _, info = _plan(scene, start, np.asarray(ROBOT_INITIAL_QPOS_RAD), seed=0)
        assert info["close_first"] is False
    finally:
        scene.close()


def test_planner_checks_self_collision_inside_joint_range():
    # Home wrist is 70 deg because the wrist/gripper boxes reach the shoulder from about 72 deg.
    scene = _microwave_stall("3-2_round2")
    try:
        planner = _Planner(scene)
        home = np.asarray(ROBOT_INITIAL_QPOS_RAD)
        assert planner.clearance(home)[1] == PLAN_MARGIN_M
        bent = home.copy()
        bent[3] = np.radians(80.0)
        assert bent[3] < scene.arm.hi[3]
        assert planner.clearance(bent)[1] < 0.0
        assert not planner.edge_valid(home, bent)
    finally:
        scene.close()


def test_open_holds_the_arm_against_gravity():
    # Commanding the measured pose without feed-forward lets the soft servos sag another ~1 deg.
    scene = _microwave_stall("3-2_round2")
    try:
        home = np.asarray(ROBOT_INITIAL_QPOS_RAD)
        tracker = HomeTracker(TOLERANCES, hold_frames=25)
        ex = _Executor(scene, home, tracker, 30, 0, None, None, None)
        # The restored state has the passive *_flex joints at 0; hold 0.5 s so the links settle first.
        held = scene.arm.qpos()
        for _ in range(15):
            ex.command(held)
        before = scene.arm.qpos()[:5].copy()
        _open(ex, np.radians(35.0), 0.02 * 25 / 30)
        assert np.max(np.abs(scene.arm.qpos()[:5] - before)) < np.radians(0.3)
    finally:
        scene.close()


def test_retreat_directions_skip_degenerate_vectors():
    scene = _microwave_stall("3-2_round2")
    try:
        # TCP straight above the base: the toward-base direction vanishes.
        scene.data.qpos[scene.arm.qadr] = np.radians([0.0, 0.0, -90.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(scene.model, scene.data)
        base = scene.data.xpos[scene.model.body("base").id]
        tcp = scene.data.site_xpos[scene.arm.tcp]
        scene.data.site_xpos[scene.arm.tcp] = [base[0], base[1], tcp[2]]
        directions = _retreat_directions(scene)
        assert directions and all(np.all(np.isfinite(v)) for v in directions)
    finally:
        scene.close()


def test_planner_uses_quasi_static_flex_not_the_live_flex():
    # The links sag on the passive *_flex joints; a checked pose gets its own static sag, so the live
    # flex of the state the copy was taken from must not change any clearance.
    scene = _microwave_stall("3-2_round2")
    try:
        flex = np.array([scene.model.joint(f"{n}_flex").qposadr[0]
                         for n in ("shoulder_lift", "elbow_flex", "wrist_flex")])
        reach = np.r_[np.radians([0.0, -20.0, 30.0, 40.0, 0.0]), np.radians(20.0)]
        home = np.asarray(ROBOT_INITIAL_QPOS_RAD)
        rigid = _Planner(scene)
        scene.data.qpos[flex] = np.radians([3.0, -2.0, 4.0])
        live = _Planner(scene)
        for q in (reach, home):
            assert live.clearance(q) == rigid.clearance(q)
        live.clearance(reach)
        assert np.max(np.abs(live.data.qpos[flex])) > np.radians(0.5)
        live.clearance(home)
        assert np.all(live.data.qpos[flex] == 0.0)
    finally:
        scene.close()
