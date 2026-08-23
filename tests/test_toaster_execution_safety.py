from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.assets.toaster.model import (
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.toaster.catalog import BreadTransfer, PressSwitch, get_task
from tasks.toaster.expert import execution, planning, primitives, quality
from tasks.toaster.expert.models import JointWaypoint, PlanningError, PrimitivePlan
from tasks.toaster.instance import instance_for_task
from tasks.toaster.layout import scene_for_layout


class _FakeArm:
    def __init__(self, model, data, recorder, *, action_hold_frames):
        self.m = model
        self.d = data
        self.recorder = recorder
        self.action_hold_frames = action_hold_frames
        self.aids = np.arange(6)
        self.qadr = np.arange(6)
        self._qpos = np.asarray(data.qpos[:6], dtype=float).copy()
        self.move_calls: list[np.ndarray] = []
        self.events: list[str] = []

    def init_rest(self, *, settle, pose):
        self.events.append("init_rest")
        self._qpos = np.asarray(pose, dtype=float) + 0.001
        self.d.qpos[:6] = self._qpos
        self.d.ctrl[:6] = self._qpos

    def qpos(self):
        return self._qpos.copy()

    def grip_rad(self, pct):
        return float(pct) / 100.0

    def move_ctrl(self, target, *, frames):
        self.events.append("move_ctrl")
        self.move_calls.append(np.asarray(target, dtype=float).copy())
        self._qpos = np.asarray(target, dtype=float).copy()
        self.d.qpos[:6] = self._qpos
        self.d.ctrl[:6] = self._qpos

    def step_frames(self, _frames):
        return


class _FakeMonitor:
    def __init__(self, env, recorder=None):
        self.env = env
        self.recorder = recorder
        self.unexpected_contacts = []
        self.pre_release_loss = False
        self.pre_release_loss_stage = None
        self.stages: list[str] = []

    def set_stage(self, stage, **_metadata):
        self.stages.append(stage)


def _fake_env(qpos: np.ndarray | None = None):
    home = np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
    initial = home if qpos is None else np.asarray(qpos, dtype=float)
    data = SimpleNamespace(
        qpos=initial.copy(),
        ctrl=initial.copy(),
        joint=lambda _name: SimpleNamespace(qpos=np.array([0.0])),
    )
    scene = scene_for_layout(0)
    return SimpleNamespace(
        model=object(),
        data=data,
        scene=scene,
        instance=instance_for_task("task2", scene=scene),
        reset_generation=1,
        initial_qpos=lambda: home.copy(),
    )


def _single_step_plan(spec, *, step=None):
    planned_step = spec.steps[0] if step is None else step
    primitive = SimpleNamespace(step=planned_step)
    return SimpleNamespace(
        task_id=spec.task_id,
        instruction=spec.instruction,
        initial_profile=spec.initial_profile,
        start_qpos_rad=tuple(float(value) for value in ROBOT_INITIAL_QPOS_RAD),
        primitive_plans=(primitive,),
    )


def test_execute_plan_replans_step_zero_after_initial_settle(monkeypatch):
    spec = get_task("task2")
    env = _fake_env()
    events: list[tuple[str, object]] = []
    runtime_primitive = SimpleNamespace(step=spec.steps[0])

    monkeypatch.setattr(execution, "Arm", _FakeArm)
    monkeypatch.setattr(execution, "ExecutionMonitor", _FakeMonitor)
    monkeypatch.setattr(execution, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        execution,
        "preservation_metrics",
        lambda *_args, **_kwargs: {"success": True},
    )

    def fake_plan_primitive(_env, step, step_index, start_q):
        events.append(("plan_primitive", np.asarray(start_q, dtype=float).copy()))
        assert step is spec.steps[0]
        assert step_index == 0
        return runtime_primitive

    monkeypatch.setattr(execution, "plan_primitive", fake_plan_primitive)
    monkeypatch.setattr(
        execution,
        "execute_primitive",
        lambda _env, _arm, primitive, _monitor: SimpleNamespace(
            success=True,
            failure_reason=None,
            step=primitive.step,
        ),
    )
    monkeypatch.setattr(execution, "plan_return_home", lambda _env, _qpos: ())
    monkeypatch.setattr(execution, "_move_home_suffix", lambda *_args: 1)
    monkeypatch.setattr(
        execution,
        "evaluate_task",
        lambda *_args, **_kwargs: {"success": True, "failure_reason": None},
    )

    result = execution.execute_plan(env, _single_step_plan(spec), spec=spec)

    assert result.success is True
    assert len(events) == 1
    assert events[0][0] == "plan_primitive"
    assert events[0][1] == pytest.approx(ROBOT_INITIAL_QPOS_RAD + 0.001)


def test_two_bread_steps_replan_from_each_measured_terminal_state(monkeypatch):
    spec = get_task("task1")
    env = _fake_env()
    env.instance = instance_for_task(spec)
    planned_starts: list[np.ndarray] = []
    terminal_states = (
        np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
        + np.array([0.10, 0.02, -0.03, 0.01, 0.04, 0.05]),
        np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
        + np.array([-0.04, 0.03, 0.02, -0.01, 0.02, 0.01]),
    )
    placeholders = tuple(SimpleNamespace(step=step) for step in spec.steps)
    plan = SimpleNamespace(
        task_id=spec.task_id,
        instruction=spec.instruction,
        initial_profile=spec.initial_profile,
        start_qpos_rad=tuple(float(value) for value in ROBOT_INITIAL_QPOS_RAD),
        primitive_plans=placeholders,
    )

    monkeypatch.setattr(execution, "Arm", _FakeArm)
    monkeypatch.setattr(execution, "ExecutionMonitor", _FakeMonitor)
    monkeypatch.setattr(execution, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        execution,
        "preservation_metrics",
        lambda *_args, **_kwargs: {"success": True},
    )

    def fake_plan_primitive(_env, step, step_index, start_q):
        planned_starts.append(np.asarray(start_q, dtype=float).copy())
        return SimpleNamespace(step=step, step_index=step_index)

    def fake_execute_primitive(_env, arm, primitive, _monitor):
        terminal = terminal_states[primitive.step_index]
        arm._qpos = terminal.copy()
        arm.d.qpos[:6] = terminal
        arm.d.ctrl[:6] = terminal
        return SimpleNamespace(
            success=True,
            failure_reason=None,
            step=primitive.step,
        )

    monkeypatch.setattr(execution, "plan_primitive", fake_plan_primitive)
    monkeypatch.setattr(execution, "execute_primitive", fake_execute_primitive)
    monkeypatch.setattr(execution, "plan_return_home", lambda _env, _qpos: ())
    monkeypatch.setattr(execution, "_move_home_suffix", lambda *_args: 1)
    monkeypatch.setattr(
        execution,
        "evaluate_task",
        lambda *_args, **_kwargs: {"success": True, "failure_reason": None},
    )

    result = execution.execute_plan(env, plan, spec=spec)

    assert result.success is True
    assert len(planned_starts) == 2
    np.testing.assert_allclose(
        planned_starts[0],
        ROBOT_INITIAL_QPOS_RAD + 0.001,
    )
    np.testing.assert_allclose(planned_starts[1], terminal_states[0])


def test_execute_plan_rejects_plan_sequence_before_initializing(monkeypatch):
    spec = get_task("task2")
    malformed = _single_step_plan(spec, step=PressSwitch("white"))
    monkeypatch.setattr(
        execution,
        "capture_task_state",
        lambda _env: pytest.fail("initial state captured before sequence validation"),
    )

    with pytest.raises(ValueError, match="primitive sequence"):
        execution.execute_plan(_fake_env(), malformed, spec=spec)


@pytest.mark.parametrize(
    ("start", "answers", "direct_reason"),
    [
        (
            np.asarray(ROBOT_INITIAL_QPOS_RAD) + np.array([0, 0, 0, 0, 0, 0.1]),
            [False, False],
            "post_task_close_edge_collision",
        ),
        (
            np.asarray(ROBOT_INITIAL_QPOS_RAD).copy(),
            [False, False],
            "return_home_edge_collision",
        ),
    ],
)
def test_plan_return_home_rejects_blocked_clearance_fallback(
    monkeypatch, start, answers, direct_reason
):
    checker = SimpleNamespace(edge_is_free=lambda *_args, **_kwargs: answers.pop(0))
    monkeypatch.setattr(
        planning,
        "_return_home_clearance_template",
        lambda *_args, **_kwargs: (
            JointWaypoint("post_task_clearance", tuple(float(x) for x in start)),
        ),
    )

    with pytest.raises(PlanningError) as captured:
        planning._plan_return_home(checker, object(), start, object())

    assert captured.value.reason == "post_task_clearance_edge_collision"
    assert captured.value.details["direct_path_failure"] == direct_reason
    assert answers == []


def test_move_home_suffix_checks_live_edge_before_command(monkeypatch):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    monitor = _FakeMonitor(env)
    waypoint = JointWaypoint(
        "return_home",
        tuple(float(value) for value in ROBOT_INITIAL_QPOS_RAD),
    )
    monkeypatch.setattr(
        execution,
        "unexpected_robot_contacts_along_edge",
        lambda *_args, **_kwargs: ({"robot_geom": "gripper"},),
    )

    with pytest.raises(RuntimeError, match="live_return_home_edge_collision"):
        execution._move_home_suffix(arm, (waypoint,), monitor)

    assert arm.move_calls == []


def test_execute_plan_reports_zero_home_count_when_live_home_edge_is_blocked(
    monkeypatch,
):
    spec = get_task("task2")
    env = _fake_env()
    runtime_primitive = SimpleNamespace(step=spec.steps[0])

    monkeypatch.setattr(execution, "Arm", _FakeArm)
    monkeypatch.setattr(execution, "ExecutionMonitor", _FakeMonitor)
    monkeypatch.setattr(execution, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        execution,
        "preservation_metrics",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        execution,
        "plan_primitive",
        lambda *_args, **_kwargs: runtime_primitive,
    )
    monkeypatch.setattr(
        execution,
        "execute_primitive",
        lambda *_args, **_kwargs: SimpleNamespace(
            success=True,
            failure_reason=None,
            step=spec.steps[0],
        ),
    )
    monkeypatch.setattr(
        execution,
        "plan_return_home",
        lambda *_args: (
            JointWaypoint(
                "return_home",
                tuple(float(value) for value in ROBOT_INITIAL_QPOS_RAD),
            ),
        ),
    )
    monkeypatch.setattr(
        execution,
        "unexpected_robot_contacts_along_edge",
        lambda *_args, **_kwargs: ({"robot_geom": "gripper"},),
    )
    monkeypatch.setattr(
        execution,
        "evaluate_task",
        lambda *_args, **_kwargs: {
            "success": False,
            "failure_reason": "robot_not_home",
        },
    )

    result = execution.execute_plan(env, _single_step_plan(spec), spec=spec)

    assert result.success is False
    assert result.home_count == 0
    assert result.failure_reason == "return_home_execution_failed:RuntimeError"
    assert result.initialized_count == 1


def test_execute_plan_reports_task_reset_during_primitive(monkeypatch):
    spec = get_task("task2")
    env = _fake_env()
    runtime_primitive = SimpleNamespace(step=spec.steps[0])

    monkeypatch.setattr(execution, "Arm", _FakeArm)
    monkeypatch.setattr(execution, "ExecutionMonitor", _FakeMonitor)
    monkeypatch.setattr(execution, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        execution,
        "plan_primitive",
        lambda *_args, **_kwargs: runtime_primitive,
    )

    def execute_and_reset(*_args, **_kwargs):
        env.reset_generation += 1
        return SimpleNamespace(
            success=True,
            failure_reason=None,
            step=spec.steps[0],
        )

    monkeypatch.setattr(execution, "execute_primitive", execute_and_reset)
    monkeypatch.setattr(
        execution,
        "plan_return_home",
        lambda *_args: pytest.fail("reset task must not plan return home"),
    )
    monkeypatch.setattr(
        execution,
        "_move_home_suffix",
        lambda *_args: pytest.fail("reset task must not execute return home"),
    )
    monkeypatch.setattr(
        execution,
        "evaluate_task",
        lambda *_args, **kwargs: {
            "success": kwargs["object_reset_count"] == 0,
            "failure_reason": "task_objects_reset",
        },
    )

    result = execution.execute_plan(env, _single_step_plan(spec), spec=spec)

    assert result.success is False
    assert result.object_reset_count == 1
    assert result.home_count == 0
    assert result.failure_reason == "object_reset_during_episode"


def test_execute_plan_does_not_return_home_after_primitive_failure(monkeypatch):
    spec = get_task("task2")
    env = _fake_env()
    runtime_primitive = SimpleNamespace(step=spec.steps[0])

    monkeypatch.setattr(execution, "Arm", _FakeArm)
    monkeypatch.setattr(execution, "ExecutionMonitor", _FakeMonitor)
    monkeypatch.setattr(execution, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        execution,
        "plan_primitive",
        lambda *_args, **_kwargs: runtime_primitive,
    )
    monkeypatch.setattr(
        execution,
        "execute_primitive",
        lambda *_args, **_kwargs: SimpleNamespace(
            success=False,
            failure_reason="mechanism_transition_failed",
            step=spec.steps[0],
        ),
    )
    monkeypatch.setattr(
        execution,
        "plan_return_home",
        lambda *_args: pytest.fail("failed primitive must not plan return home"),
    )
    monkeypatch.setattr(
        execution,
        "_move_home_suffix",
        lambda *_args: pytest.fail("failed primitive must not execute return home"),
    )
    monkeypatch.setattr(
        execution,
        "evaluate_task",
        lambda *_args, **_kwargs: {
            "success": False,
            "failure_reason": "step_success_false",
        },
    )

    result = execution.execute_plan(env, _single_step_plan(spec), spec=spec)

    assert result.success is False
    assert result.home_count == 0
    assert result.failure_reason == "mechanism_transition_failed"


def test_execute_plan_does_not_return_home_after_unexpected_contact(monkeypatch):
    spec = get_task("task2")
    env = _fake_env()
    runtime_primitive = SimpleNamespace(step=spec.steps[0])

    monkeypatch.setattr(execution, "Arm", _FakeArm)
    monkeypatch.setattr(execution, "ExecutionMonitor", _FakeMonitor)
    monkeypatch.setattr(execution, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        execution,
        "plan_primitive",
        lambda *_args, **_kwargs: runtime_primitive,
    )

    def execute_with_contact(_env, _arm, primitive, monitor):
        monitor.unexpected_contacts.append({"other_geom": "table"})
        return SimpleNamespace(
            success=True,
            failure_reason=None,
            step=primitive.step,
        )

    monkeypatch.setattr(execution, "execute_primitive", execute_with_contact)
    monkeypatch.setattr(
        execution,
        "plan_return_home",
        lambda *_args: pytest.fail("contact failure must not plan return home"),
    )
    monkeypatch.setattr(
        execution,
        "_move_home_suffix",
        lambda *_args: pytest.fail("contact failure must not execute return home"),
    )
    monkeypatch.setattr(
        execution,
        "evaluate_task",
        lambda *_args, **_kwargs: {
            "success": False,
            "failure_reason": "unexpected_robot_contact",
        },
    )

    result = execution.execute_plan(env, _single_step_plan(spec), spec=spec)

    assert result.success is False
    assert result.home_count == 0
    assert result.failure_reason == "unexpected_robot_contact"


def test_mechanism_waypoint_calls_live_edge_gate_before_move(monkeypatch):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    monitor = _FakeMonitor(env)
    step = PressSwitch("black")
    start = JointWaypoint("primitive_start", tuple(arm.qpos()))
    contact = JointWaypoint(
        "mechanism_contact",
        tuple(arm.qpos() + 0.01),
        reference_target_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 1.0, 0.0),
    )
    plan = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(start, contact),
        target_body="toaster_right_button",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 1.0, 0.0),
    )
    events: list[tuple[str, object]] = []

    def fake_edge_gate(
        _model,
        _data,
        _qadr,
        start_q,
        goal_q,
        *,
        stage,
        target,
        attached_body_name,
        attached_allowed_environment_geom_names,
        ignore_initial_active_bread_contact_when_opening,
    ):
        events.append(("edge_gate", (stage, target)))
        assert start_q == pytest.approx(arm.qpos())
        assert goal_q == pytest.approx(contact.qpos_rad)
        assert attached_body_name is None
        assert attached_allowed_environment_geom_names == ()
        assert not ignore_initial_active_bread_contact_when_opening
        return ()

    def fake_move_ctrl(target, *, frames):
        events.append(("move_ctrl", frames))
        arm._qpos = np.asarray(target, dtype=float)

    monkeypatch.setattr(
        primitives,
        "unexpected_robot_contacts_along_edge",
        fake_edge_gate,
    )
    monkeypatch.setattr(arm, "move_ctrl", fake_move_ctrl)

    result = primitives._move_waypoint(arm, monitor, plan, contact)

    assert events[0] == (
        "edge_gate",
        ("press_switch_mechanism_contact", "black"),
    )
    assert events[1][0] == "move_ctrl"
    assert result["stage"] == "press_switch_mechanism_contact"


@pytest.mark.parametrize(
    ("stage", "expected_body", "expected_environment_geoms"),
    [
        ("pregrasp", None, ()),
        ("grasp_entry", None, ()),
        (
            "lift",
            "toaster_bread_left",
            toaster_slot_collision_geom_names("left"),
        ),
        ("carry_1", "toaster_bread_left", ()),
        (
            "insertion_hover",
            "toaster_bread_left",
            bread_box_collision_geom_names("right"),
        ),
        (
            "insertion_1",
            "toaster_bread_left",
            bread_box_collision_geom_names("right"),
        ),
        ("release", None, ()),
        ("retreat", None, ()),
    ],
)
def test_bread_waypoint_attaches_body_only_while_held(
    monkeypatch,
    stage,
    expected_body,
    expected_environment_geoms,
):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    monitor = _FakeMonitor(env)
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    waypoint = JointWaypoint(
        stage,
        tuple(arm.qpos() + 0.01),
        reference_target_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, 1.0),
    )
    plan = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(JointWaypoint("primitive_start", tuple(arm.qpos())), waypoint),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, 1.0),
    )
    captured: list[tuple[str | None, tuple[str, ...]]] = []

    def fake_edge_gate(
        *_args,
        attached_body_name,
        attached_allowed_environment_geom_names,
        **_kwargs,
    ):
        captured.append(
            (
                attached_body_name,
                tuple(attached_allowed_environment_geom_names),
            )
        )
        return ()

    monkeypatch.setattr(
        primitives,
        "unexpected_robot_contacts_along_edge",
        fake_edge_gate,
    )

    primitives._move_waypoint(arm, monitor, plan, waypoint)

    assert captured == [(expected_body, expected_environment_geoms)]


def test_grip_override_does_not_change_live_edge_kinematic_qpos(monkeypatch):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    monitor = _FakeMonitor(env)
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    kinematic = arm.qpos() + 0.01
    kinematic[5] = 0.21
    held_control = 0.08
    waypoint = JointWaypoint(
        "lift",
        tuple(kinematic),
        reference_target_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, 1.0),
    )
    plan = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(JointWaypoint("primitive_start", tuple(arm.qpos())), waypoint),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, 1.0),
    )
    edge_goals: list[np.ndarray] = []

    def fake_edge_gate(*args, **_kwargs):
        edge_goals.append(np.asarray(args[4], dtype=float).copy())
        return ()

    monkeypatch.setattr(
        primitives,
        "unexpected_robot_contacts_along_edge",
        fake_edge_gate,
    )

    result = primitives._move_waypoint(
        arm,
        monitor,
        plan,
        waypoint,
        grip_override=held_control,
    )

    assert len(edge_goals) == 1
    np.testing.assert_allclose(edge_goals[0], kinematic)
    assert arm.move_calls[0][:5] == pytest.approx(kinematic[:5])
    assert arm.move_calls[0][5] == pytest.approx(held_control)
    assert result["kinematic_target_qpos_rad"] == pytest.approx(kinematic)
    assert result["command_target_rad"][5] == pytest.approx(held_control)


def test_release_edge_opens_dynamically_without_rigid_bread_prediction(monkeypatch):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    monitor = _FakeMonitor(env)
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    release = JointWaypoint(
        "release",
        tuple(arm.qpos() + 0.01),
        reference_target_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, -1.0),
    )
    plan = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(JointWaypoint("primitive_start", tuple(arm.qpos())), release),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, -1.0),
    )
    captured: list[tuple[str | None, tuple[str, ...]]] = []

    def fake_edge_gate(
        *_args,
        attached_body_name,
        attached_allowed_environment_geom_names,
        **_kwargs,
    ):
        captured.append(
            (
                attached_body_name,
                tuple(attached_allowed_environment_geom_names),
            )
        )
        return ()

    monkeypatch.setattr(
        primitives,
        "unexpected_robot_contacts_along_edge",
        fake_edge_gate,
    )

    primitives._move_waypoint(arm, monitor, plan, release)

    assert captured == [(None, ())]
    assert len(arm.move_calls) == 1
    np.testing.assert_allclose(arm.move_calls[0], release.qpos_rad)


def test_release_move_completes_before_retention_ends(monkeypatch):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    release = JointWaypoint(
        "release",
        tuple(arm.qpos() + 0.01),
        reference_target_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, -1.0),
    )
    plan = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(JointWaypoint("primitive_start", tuple(arm.qpos())), release),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, -1.0),
    )
    events: list[str] = []
    monitor = SimpleNamespace(
        pre_release_loss=False,
        end_insertion_trace=lambda: (
            [[0.0, 0.0, 0.01], [0.0, 0.0, 0.0]],
            [np.eye(3).tolist(), np.eye(3).tolist()],
        ),
    )

    def fake_move_waypoint(*_args, **_kwargs):
        events.append("release_move")
        return {"stage": "bread_release"}

    def end_retention():
        events.append("end_retention")
        return {"failure_reason": None}

    monitor.end_retention = end_retention
    monkeypatch.setattr(primitives, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(primitives, "_move_waypoint", fake_move_waypoint)
    monkeypatch.setattr(
        primitives,
        "insertion_path_metrics",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        primitives,
        "evaluate_step",
        lambda *_args, **_kwargs: {"success": True},
    )

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.success is True
    assert events == ["release_move", "release_move", "release_move", "end_retention"]


def test_bread_transfer_replans_transport_from_live_post_close_state(monkeypatch):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    close = JointWaypoint(
        "grasp_close",
        tuple(arm.qpos()),
        reference_target_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 1.0, 0.0),
    )
    acquisition = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(JointWaypoint("primitive_start", tuple(arm.qpos())), close),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 1.0, 0.0),
        diagnostics={"phase": "acquisition"},
    )
    events: list[tuple[str, object]] = []
    live_q = arm.qpos() + np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    held_ctrl = 0.123

    def close_until_contact(*_args, **_kwargs):
        arm._qpos = live_q.copy()
        env.data.qpos[:6] = live_q
        env.data.ctrl[:6] = live_q
        env.data.ctrl[5] = held_ctrl
        events.append(("close", live_q.copy()))
        return True

    arm.close_until_contact = close_until_contact
    observation = quality.AcquisitionObservation(
        contact_close_succeeded=True,
        fixed_contact_valid=True,
        moving_contact_valid=True,
        fixed_force_n=4.0,
        moving_force_n=4.0,
        fixed_normal_alignment=0.95,
        moving_normal_alignment=0.95,
        maximum_penetration_m=0.001,
        pad_axis_alignment=0.95,
        opposing_normal_alignment=0.95,
    )
    monitor = SimpleNamespace(
        active_bread_maximum_penetration_m=0.001,
        pre_release_loss=False,
        activate_bread=lambda _step: None,
        begin_retention=lambda *_args: events.append(("retention", None)),
        begin_insertion_trace=lambda _body: None,
        end_insertion_trace=lambda: (
            [[0.0, 0.0, 0.01], [0.0, 0.0, 0.0]],
            [np.eye(3).tolist(), np.eye(3).tolist()],
        ),
        end_retention=lambda: {"failure_reason": None},
        deactivate_bread=lambda: None,
    )

    def fake_suffix(
        _env,
        actual_step,
        step_index,
        start_q,
        *,
        held_grip_rad,
        **_kwargs,
    ):
        assert actual_step is step
        assert step_index == 0
        assert start_q == pytest.approx(live_q)
        assert held_grip_rad == pytest.approx(held_ctrl)
        events.append(("replan", np.asarray(start_q).copy()))
        insertion = live_q.copy()
        insertion[2] += 0.01
        release = insertion.copy()
        release[5] += 0.1
        retreat = release.copy()
        retreat[2] += 0.01
        return PrimitivePlan(
            step_index=0,
            step=step,
            waypoints=(
                JointWaypoint("primitive_start", tuple(start_q)),
                JointWaypoint("insertion_hover", tuple(insertion)),
                JointWaypoint("insertion_1", tuple(insertion)),
                JointWaypoint("release", tuple(release)),
                JointWaypoint("retreat", tuple(retreat)),
            ),
            target_body="toaster_bread_left",
            target_position_m=(0.0, 0.0, 0.0),
            motion_axis=(0.0, 0.0, -1.0),
            diagnostics={
                "phase": "runtime_transport_suffix",
                "target_bread_rotation": np.eye(3).tolist(),
            },
        )

    def fake_move(_arm, _monitor, _plan, waypoint, *, grip_override=None):
        events.append(("move", waypoint.stage))
        arm._qpos = np.asarray(waypoint.qpos_rad, dtype=float)
        env.data.qpos[:6] = arm._qpos
        env.data.ctrl[:6] = arm._qpos
        return {"stage": f"bread_{waypoint.stage}"}

    monkeypatch.setattr(primitives, "bread_thickness_axis", lambda *_args: np.ones(3))
    monkeypatch.setattr(
        primitives,
        "intended_pad_geoms",
        lambda _model: {"static": (1,), "moving": (2,)},
    )
    monkeypatch.setattr(
        primitives, "observe_acquisition", lambda *_a, **_k: observation
    )
    monkeypatch.setattr(primitives, "plan_bread_transport_suffix", fake_suffix)
    monkeypatch.setattr(
        primitives,
        "_live_verify_bread_target_pose",
        lambda *_args, **_kwargs: ([], 0.0, 0.0),
    )
    monkeypatch.setattr(primitives, "_move_waypoint", fake_move)
    monkeypatch.setattr(primitives, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        primitives,
        "insertion_path_metrics",
        lambda *_args, **_kwargs: {"success": True},
    )
    monkeypatch.setattr(
        primitives,
        "evaluate_step",
        lambda *_args, **_kwargs: {"success": True},
    )

    result = primitives.execute_bread_transfer(env, arm, acquisition, monitor)

    assert result.success is True
    assert result.quality["runtime_transport_replan"]["success"] is True
    assert [event[0] for event in events[:3]] == ["close", "retention", "replan"]
    assert [event[1] for event in events if event[0] == "move"] == [
        "insertion_hover",
        "insertion_1",
        "release",
        "release",
        "release",
        "retreat",
    ]


def test_bread_transport_replan_failure_stops_before_lift(monkeypatch):
    env = _fake_env()
    arm = _FakeArm(env.model, env.data, None, action_hold_frames=2)
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    close = JointWaypoint("grasp_close", tuple(arm.qpos()))
    acquisition = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(JointWaypoint("primitive_start", tuple(arm.qpos())), close),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 1.0, 0.0),
    )
    arm.close_until_contact = lambda *_args, **_kwargs: True
    observation = quality.AcquisitionObservation(
        True,
        True,
        True,
        4.0,
        4.0,
        0.95,
        0.95,
        0.001,
        0.95,
        0.95,
    )
    monitor = SimpleNamespace(
        active_bread_maximum_penetration_m=0.001,
        pre_release_loss=False,
        activate_bread=lambda _step: None,
        begin_retention=lambda *_args: None,
        end_retention=lambda: {"failure_reason": None},
        deactivate_bread=lambda: None,
    )
    monkeypatch.setattr(primitives, "bread_thickness_axis", lambda *_args: np.ones(3))
    monkeypatch.setattr(
        primitives,
        "intended_pad_geoms",
        lambda _model: {"static": (1,), "moving": (2,)},
    )
    monkeypatch.setattr(
        primitives, "observe_acquisition", lambda *_a, **_k: observation
    )
    monkeypatch.setattr(
        primitives,
        "plan_bread_transport_suffix",
        lambda *_a, **_k: (_ for _ in ()).throw(
            PlanningError("insertion_orientation_failed")
        ),
    )
    monkeypatch.setattr(
        primitives,
        "_move_waypoint",
        lambda *_a, **_k: pytest.fail("failed suffix must not move"),
    )
    monkeypatch.setattr(primitives, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        primitives,
        "evaluate_step",
        lambda *_args, **_kwargs: {"success": False},
    )

    result = primitives.execute_bread_transfer(env, arm, acquisition, monitor)

    assert result.success is False
    assert result.failure_reason == (
        "runtime_transport_replan_failed:insertion_orientation_failed"
    )


def test_attached_body_follows_gripper_edge_samples_and_state_is_restored(
    monkeypatch,
):
    identity = np.eye(3).reshape(-1)
    model = SimpleNamespace(
        body_jntnum=np.array([0, 1]),
        body_jntadr=np.array([-1, 0]),
        jnt_type=np.array([int(quality.mujoco.mjtJoint.mjJNT_FREE)]),
        jnt_qposadr=np.array([6]),
    )
    initial_qpos = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]
    )
    data = SimpleNamespace(
        qpos=initial_qpos.copy(),
        qvel=np.arange(8, dtype=float),
        ctrl=np.arange(6, dtype=float),
        site_xmat=np.array([identity.copy()]),
        site_xpos=np.zeros((1, 3), dtype=float),
        xmat=np.array([identity.copy(), identity.copy()]),
        xpos=np.zeros((2, 3), dtype=float),
        solver_sentinel=np.array([7.0]),
    )
    initial_qvel = data.qvel.copy()
    initial_ctrl = data.ctrl.copy()
    initial_solver_sentinel = data.solver_sentinel.copy()
    scratch = SimpleNamespace(
        qpos=data.qpos.copy(),
        qvel=data.qvel.copy(),
        ctrl=data.ctrl.copy(),
        site_xmat=data.site_xmat.copy(),
        site_xpos=data.site_xpos.copy(),
        xmat=data.xmat.copy(),
        xpos=data.xpos.copy(),
        solver_sentinel=data.solver_sentinel.copy(),
    )
    samples: list[tuple[np.ndarray, np.ndarray]] = []

    def fake_named_id(_model, _kind, name):
        return {"toaster_bread_left": 1, "gripperframe": 0}[name]

    def fake_forward(_model, live_data):
        live_data.solver_sentinel[0] += 1.0
        live_data.site_xpos[0] = live_data.qpos[:3]
        live_data.site_xmat[0] = identity
        live_data.xpos[1] = live_data.qpos[6:9]
        live_data.xmat[1] = identity

    def fake_contacts(_model, live_data, **_kwargs):
        samples.append((live_data.qpos[:6].copy(), live_data.qpos[6:13].copy()))
        return ()

    monkeypatch.setattr(quality, "_named_id", fake_named_id)
    monkeypatch.setattr(
        quality,
        "_copy_live_data_for_edge",
        lambda _model, _data: scratch,
    )
    monkeypatch.setattr(quality.mujoco, "mj_forward", fake_forward)
    monkeypatch.setattr(quality, "unexpected_robot_contacts", fake_contacts)
    monkeypatch.setattr(
        quality,
        "_unexpected_attached_body_environment_contacts",
        lambda *_args, **_kwargs: (),
    )

    goal = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = quality.unexpected_robot_contacts_along_edge(
        model,
        data,
        np.arange(6),
        np.zeros(6),
        goal,
        stage="bread_lift",
        target="left",
        attached_body_name="toaster_bread_left",
        maximum_joint_step_rad=0.1,
    )

    assert result == ()
    assert [sample[0][0] for sample in samples] == pytest.approx([0.0, 0.1, 0.2])
    assert np.asarray([sample[1][:3] for sample in samples]) == pytest.approx(
        np.asarray([[1.0, 2.0, 3.0], [1.1, 2.0, 3.0], [1.2, 2.0, 3.0]])
    )
    assert data.qpos == pytest.approx(initial_qpos)
    assert data.qvel == pytest.approx(initial_qvel)
    assert data.ctrl == pytest.approx(initial_ctrl)
    assert data.solver_sentinel == pytest.approx(initial_solver_sentinel)
    assert scratch.solver_sentinel[0] > initial_solver_sentinel[0]
