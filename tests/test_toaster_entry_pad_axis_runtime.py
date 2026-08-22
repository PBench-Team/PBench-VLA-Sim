from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.toaster.catalog import BreadTransfer
from tasks.toaster.expert import execution, primitives, quality
from tasks.toaster.expert.models import JointWaypoint, PrimitivePlan


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("grasp_entry_1", True),
        ("bread_grasp_entry_2", True),
        ("grasp_entry", True),
        ("grasp_seating", True),
        ("bread_grasp_seating", True),
        ("acquisition_face_advance_1", True),
        ("bread_acquisition_face_advance_12", True),
        ("acquisition_strict_onset", False),
        ("acquisition_face_advance", False),
        ("acquisition_face_advance_tail", False),
        ("acquisition_face_descend_12", False),
        ("grasp_entry_12", False),
        ("grasp_close", True),
        ("bread_grasp_close", True),
    ],
)
def test_entry_pad_axis_gate_starts_after_strict_onset(stage, expected):
    assert quality.bread_entry_pad_axis_gate_required(stage) is expected


def test_entry_pad_axis_tracker_latches_first_failure_without_debounce():
    tracker = quality.BreadEntryPadAxisTracker()

    tracker.observe(0.95, stage="bread_grasp_entry_1")
    tracker.observe(0.89, stage="bread_grasp_entry_2")
    tracker.observe(0.99, stage="bread_grasp_entry")

    assert tracker.failure() == {
        "reason": "entry_pad_axis_misaligned",
        "stage": "bread_grasp_entry_2",
        "value": pytest.approx(0.89),
        "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
    }
    assert tracker.to_dict() == {
        "success": False,
        "sample_count": 3,
        "minimum_value": pytest.approx(0.89),
        "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
        "failure_reason": "entry_pad_axis_misaligned",
        "failure_stage": "bread_grasp_entry_2",
        "failure_value": pytest.approx(0.89),
    }


def test_execution_monitor_samples_entry_boundary_and_each_control_frame(
    monkeypatch,
):
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    monitor = execution.ExecutionMonitor(env)
    alignments = iter((0.95, 0.85, 1.0))
    live_bread_axis_reads: list[float] = []

    class FakeArm:
        m = env.model
        d = env.data

        def pad_axis(self):
            return np.array([0.0, 1.0, 0.0])

    def live_bread_axis(*_args):
        value = next(alignments)
        live_bread_axis_reads.append(value)
        return np.array([np.sqrt(1.0 - value * value), value, 0.0])

    step = BreadTransfer("left", "toaster_left_slot", "rear_container")
    monitor.activate_bread(step)
    monitor.begin_bread_entry_pad_axis_gate(FakeArm(), "toaster_bread_left")
    monkeypatch.setattr(
        execution,
        "bread_thickness_axis",
        live_bread_axis,
    )
    monkeypatch.setattr(monitor, "_observe_bread_contact", lambda: None)
    monkeypatch.setattr(execution, "unexpected_robot_contacts", lambda *_a, **_k: ())

    monitor.set_stage("bread_acquisition_face_descend_12", target=None)
    assert live_bread_axis_reads == []
    monitor.set_stage("bread_grasp_entry_1", target="left")
    monitor.capture(env.data)
    monitor.set_stage("bread_grasp_entry_2", target="left")

    assert live_bread_axis_reads == pytest.approx([0.95, 0.85, 1.0])
    assert monitor.bread_entry_pad_axis_failure() == {
        "reason": "entry_pad_axis_misaligned",
        "stage": "bread_grasp_entry_1",
        "value": pytest.approx(0.85),
        "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
    }


def test_execution_monitor_samples_strict_onset_at_first_face_advance(
    monkeypatch,
):
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    monitor = execution.ExecutionMonitor(env)
    live_bread_axis_reads: list[str] = []

    class FakeArm:
        m = env.model
        d = env.data

        def pad_axis(self):
            return np.array([0.0, 1.0, 0.0])

    def live_bread_axis(*_args):
        live_bread_axis_reads.append(monitor.stage)
        return np.array([0.0, 1.0, 0.0])

    step = BreadTransfer("left", "toaster_left_slot", "rear_container")
    monitor.activate_bread(step)
    monitor.begin_bread_entry_pad_axis_gate(FakeArm(), "toaster_bread_left")
    monkeypatch.setattr(execution, "bread_thickness_axis", live_bread_axis)
    monkeypatch.setattr(monitor, "_observe_bread_contact", lambda: None)
    monkeypatch.setattr(execution, "unexpected_robot_contacts", lambda *_a, **_k: ())

    monitor.set_stage("bread_acquisition_strict_onset", target=None)
    assert live_bread_axis_reads == []

    monitor.set_stage("bread_acquisition_face_advance_1", target=None)
    monitor.capture(env.data)

    assert live_bread_axis_reads == [
        "bread_acquisition_face_advance_1",
        "bread_acquisition_face_advance_1",
    ]


def test_execution_monitor_latches_mid_close_axis_dip_after_recovery(
    monkeypatch,
):
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    monitor = execution.ExecutionMonitor(env)
    alignments = iter((0.95, 0.89, 0.99))
    live_bread_axis_reads: list[float] = []

    class FakeArm:
        m = env.model
        d = env.data

        def pad_axis(self):
            return np.array([0.0, 1.0, 0.0])

    def live_bread_axis(*_args):
        value = next(alignments)
        live_bread_axis_reads.append(value)
        return np.array([np.sqrt(1.0 - value * value), value, 0.0])

    step = BreadTransfer("left", "toaster_left_slot", "rear_container")
    monitor.activate_bread(step)
    monitor.begin_bread_entry_pad_axis_gate(FakeArm(), "toaster_bread_left")
    monkeypatch.setattr(execution, "bread_thickness_axis", live_bread_axis)
    monkeypatch.setattr(monitor, "_observe_bread_contact", lambda: None)
    monkeypatch.setattr(execution, "unexpected_robot_contacts", lambda *_a, **_k: ())

    monitor.set_stage("bread_grasp_close", target="left")
    monitor.capture(env.data)
    monitor.capture(env.data)

    assert live_bread_axis_reads == pytest.approx([0.95, 0.89, 0.99])
    assert monitor.bread_entry_pad_axis_failure() == {
        "reason": "entry_pad_axis_misaligned",
        "stage": "bread_grasp_close",
        "value": pytest.approx(0.89),
        "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
    }


class _PrimitiveArm:
    def __init__(self):
        self.action_hold_frames = 2
        self._qpos = np.zeros(6)
        self.close_calls = 0
        self.step_callback = None

    def qpos(self):
        return self._qpos.copy()

    def close_until_contact(self, *_args, **_kwargs):
        self.close_calls += 1
        raise AssertionError("pre-close gate failure must skip dynamic closure")

    def step_frames(self, _frames):
        if self.step_callback is not None:
            self.step_callback()


class _PrimitiveMonitor:
    def __init__(self):
        self.unexpected_contacts: list[dict] = []
        self.failure: dict | None = None
        self.retention_calls = 0
        self.pre_release_loss = False
        self.set_stage_callback = None

    def activate_bread(self, _step):
        return

    def begin_bread_entry_pad_axis_gate(self, _arm, _body_name):
        return

    def set_stage(self, stage, **_kwargs):
        if self.set_stage_callback is not None:
            self.set_stage_callback(stage)

    def bread_entry_pad_axis_failure(self):
        return self.failure

    def bread_entry_pad_axis_summary(self):
        return {
            "success": self.failure is None,
            "sample_count": 1,
            "minimum_value": None if self.failure is None else self.failure["value"],
            "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
            "failure_reason": None if self.failure is None else self.failure["reason"],
            "failure_stage": None if self.failure is None else self.failure["stage"],
            "failure_value": None if self.failure is None else self.failure["value"],
        }

    def begin_retention(self, *_args):
        self.retention_calls += 1

    def deactivate_bread(self):
        return


def _entry_plan(*stages, source="toaster_left_slot"):
    target = "toaster_left_slot" if source.endswith("_container") else "rear_container"
    step = BreadTransfer("left", source, target)
    waypoints = [JointWaypoint("primitive_start", (0.0,) * 6)]
    waypoints.extend(JointWaypoint(stage, (0.0,) * 6) for stage in stages)
    return PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=tuple(waypoints),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 1.0, 0.0),
    )


def _patch_failed_transfer_tail(monkeypatch):
    monkeypatch.setattr(primitives, "capture_task_state", lambda _env: object())
    monkeypatch.setattr(
        primitives,
        "evaluate_step",
        lambda *_args, **_kwargs: {"success": False},
    )


@pytest.mark.parametrize(
    "entry_stage",
    [
        "acquisition_face_advance_1",
        "grasp_entry_1",
        "grasp_entry_2",
        "grasp_entry",
    ],
)
def test_approach_axis_failure_after_move_skips_close_and_retention(
    monkeypatch,
    entry_stage,
):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan(entry_stage, "grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    move_calls: list[str] = []

    def fake_move(_arm, _monitor, _plan, waypoint, **_kwargs):
        move_calls.append(waypoint.stage)
        monitor.failure = {
            "reason": "entry_pad_axis_misaligned",
            "stage": f"bread_{entry_stage}",
            "value": 0.89,
            "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
        }
        return {"stage": f"bread_{waypoint.stage}"}

    monkeypatch.setattr(primitives, "_move_waypoint", fake_move)
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert not result.success
    assert result.failure_reason == "entry_pad_axis_misaligned"
    assert move_calls == [entry_stage]
    assert arm.close_calls == 0
    assert monitor.retention_calls == 0
    assert result.stage_results[-1]["preclose_gate_failure"]["entry_pad_axis_failure"][
        "value"
    ] == pytest.approx(0.89)


def test_entry_axis_failure_at_stage_boundary_skips_move_and_close(monkeypatch):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_entry_1", "grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    move_calls: list[str] = []

    def fail_on_entry_stage(stage):
        if stage == "bread_grasp_entry_1":
            monitor.failure = {
                "reason": "entry_pad_axis_misaligned",
                "stage": stage,
                "value": 0.89,
                "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
            }

    monitor.set_stage_callback = fail_on_entry_stage
    monkeypatch.setattr(
        primitives,
        "_move_waypoint",
        lambda *_args, **_kwargs: move_calls.append("called"),
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "entry_pad_axis_misaligned"
    assert move_calls == []
    assert arm.close_calls == 0
    assert result.stage_results[-1]["move_skipped"] is True


def test_unexpected_contact_at_entry_stage_boundary_skips_move_and_close(
    monkeypatch,
):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_entry_1", "grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    move_calls: list[str] = []

    def contact_on_entry_stage(stage):
        if stage == "bread_grasp_entry_1":
            monitor.unexpected_contacts.append(
                {
                    "stage": stage,
                    "robot_geom": "fixed_jaw_box4",
                    "other_geom": "table",
                }
            )

    monitor.set_stage_callback = contact_on_entry_stage
    monkeypatch.setattr(
        primitives,
        "_move_waypoint",
        lambda *_args, **_kwargs: move_calls.append("called"),
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "unexpected_robot_contact_before_close"
    assert move_calls == []
    assert arm.close_calls == 0
    assert result.stage_results[-1]["move_skipped"] is True
    assert (
        result.stage_results[-1]["preclose_gate_failure"]["unexpected_contacts"][0][
            "other_geom"
        ]
        == "table"
    )


def test_final_entry_hold_failure_is_checked_before_dynamic_close(monkeypatch):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_entry", "grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())

    def fail_during_hold():
        if monitor.failure is None:
            monitor.failure = {
                "reason": "entry_pad_axis_misaligned",
                "stage": "bread_grasp_entry",
                "value": 0.88,
                "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
            }

    arm.step_callback = fail_during_hold
    monkeypatch.setattr(
        primitives,
        "_move_waypoint",
        lambda *_args, **_kwargs: {"stage": "bread_grasp_entry"},
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "entry_pad_axis_misaligned"
    assert arm.close_calls == 0
    assert monitor.retention_calls == 0
    assert (
        result.quality["preclose_gate_failure"]["entry_pad_axis_failure"]["stage"]
        == "bread_grasp_entry"
    )


def test_front_seating_runs_once_after_entry_hold_gate_and_before_close(monkeypatch):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_entry", "grasp_close", source="front_container")
    env = SimpleNamespace(model=object(), data=SimpleNamespace(ctrl=np.zeros(6)))
    arm.m = env.model
    arm.d = env.data
    arm.aids = np.arange(6)
    events: list[str] = []

    original_gate = primitives._preclose_gate_failure

    def record_gate(*args, **kwargs):
        events.append("gate")
        return original_gate(*args, **kwargs)

    def move(_arm, _monitor, _plan, waypoint, **_kwargs):
        events.append(f"move:{waypoint.stage}")
        return {"stage": f"bread_{waypoint.stage}"}

    def plan_seating(_env, step, step_index, start_q):
        events.append("plan_seating")
        assert step.source == "front_container"
        assert step_index == 0
        assert start_q == pytest.approx(arm.qpos())
        return PrimitivePlan(
            step_index=step_index,
            step=step,
            waypoints=(
                JointWaypoint("primitive_start", tuple(start_q)),
                JointWaypoint("grasp_seating", tuple(start_q)),
            ),
            target_body="toaster_bread_left",
            target_position_m=(0.0, 0.0, 0.0),
            motion_axis=(0.0, 1.0, 0.0),
            diagnostics={"implementation": "mock_seating"},
        )

    def close(*_args, **_kwargs):
        arm.close_calls += 1
        events.append("close")
        return True

    arm.step_frames = lambda _frames: events.append("hold")
    arm.close_until_contact = close
    monkeypatch.setattr(primitives, "_preclose_gate_failure", record_gate)
    monkeypatch.setattr(primitives, "_move_waypoint", move)
    monkeypatch.setattr(primitives, "plan_bread_grasp_seating", plan_seating)
    monkeypatch.setattr(
        primitives,
        "bread_thickness_axis",
        lambda *_args: np.array([0.0, 1.0, 0.0]),
    )
    monkeypatch.setattr(
        primitives,
        "intended_pad_geoms",
        lambda _model: {"static": (1,), "moving": (2,)},
    )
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
    monkeypatch.setattr(
        primitives,
        "observe_acquisition",
        lambda *_args, **_kwargs: observation,
    )
    monkeypatch.setattr(
        primitives,
        "plan_bread_transport_suffix",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            primitives.PlanningError("expected_suffix_stop")
        ),
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert events.count("plan_seating") == 1
    entry_move = events.index("move:grasp_entry")
    entry_hold = events.index("hold", entry_move)
    first_gate = events.index("gate", entry_hold)
    seating_plan = events.index("plan_seating")
    seating_move = events.index("move:grasp_seating")
    postseating_gate = events.index("gate", seating_move)
    close = events.index("close")
    assert entry_move < entry_hold < first_gate < seating_plan
    assert seating_plan < seating_move < postseating_gate < close
    assert result.failure_reason == (
        "runtime_transport_replan_failed:expected_suffix_stop"
    )


def test_front_seating_planning_failure_skips_dynamic_close(monkeypatch):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_entry", "grasp_close", source="front_container")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())

    monkeypatch.setattr(
        primitives,
        "_move_waypoint",
        lambda *_args, **_kwargs: {"stage": "bread_grasp_entry"},
    )
    monkeypatch.setattr(
        primitives,
        "plan_bread_grasp_seating",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            primitives.PlanningError(
                "bread_grasp_seating_realization_failed",
                {"residual_m": 0.001},
            )
        ),
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert arm.close_calls == 0
    assert result.failure_reason == (
        "bread_grasp_seating_failed:bread_grasp_seating_realization_failed"
    )
    assert result.quality["grasp_seating"]["planning"]["reason"] == (
        "bread_grasp_seating_realization_failed"
    )


def test_new_unexpected_contact_during_entry_skips_close(monkeypatch):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_entry_1", "grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    move_calls: list[str] = []

    def fake_move(_arm, _monitor, _plan, waypoint, **_kwargs):
        move_calls.append(waypoint.stage)
        monitor.unexpected_contacts.append(
            {
                "stage": "bread_grasp_entry_1",
                "robot_geom": "fixed_jaw_box4",
                "other_geom": "table",
            }
        )
        return {"stage": f"bread_{waypoint.stage}"}

    monkeypatch.setattr(primitives, "_move_waypoint", fake_move)
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "unexpected_robot_contact_before_close"
    assert move_calls == ["grasp_entry_1"]
    assert (
        result.stage_results[-1]["preclose_gate_failure"]["unexpected_contacts"][0][
            "other_geom"
        ]
        == "table"
    )
    assert arm.close_calls == 0
    assert monitor.retention_calls == 0


@pytest.mark.parametrize(
    "stage",
    [
        "acquisition_high_world_down",
        "acquisition_frame_transition_1",
        "acquisition_standoff_descend_1",
        "acquisition_strict_onset",
    ],
)
def test_unexpected_contact_after_any_preclose_move_stops_immediately(
    monkeypatch,
    stage,
):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan(stage, "grasp_entry_1", "grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    move_calls: list[str] = []

    def fake_move(_arm, _monitor, _plan, waypoint, **_kwargs):
        move_calls.append(waypoint.stage)
        monitor.unexpected_contacts.append(
            {
                "stage": f"bread_{waypoint.stage}",
                "robot_geom": "fixed_jaw_box4",
                "other_geom": "table",
            }
        )
        return {"stage": f"bread_{waypoint.stage}"}

    monkeypatch.setattr(primitives, "_move_waypoint", fake_move)
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "unexpected_robot_contact_before_close"
    assert move_calls == [stage]
    assert arm.close_calls == 0
    assert monitor.retention_calls == 0
    assert (
        result.stage_results[-1]["preclose_gate_failure"]["unexpected_contacts"][0][
            "stage"
        ]
        == f"bread_{stage}"
    )


def test_close_stage_boundary_axis_failure_skips_dynamic_close(monkeypatch):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())

    def fail_at_close_boundary(stage):
        if stage == "bread_grasp_close":
            monitor.failure = {
                "reason": "entry_pad_axis_misaligned",
                "stage": stage,
                "value": 0.89,
                "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
            }

    monitor.set_stage_callback = fail_at_close_boundary
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "entry_pad_axis_misaligned"
    assert arm.close_calls == 0
    assert monitor.retention_calls == 0
    assert result.stage_results[-1]["dynamic_close_skipped"] is True
    assert (
        result.quality["close_boundary_gate_failure"]["entry_pad_axis_failure"]["stage"]
        == "bread_grasp_close"
    )


def test_close_stage_boundary_unexpected_contact_skips_dynamic_close(
    monkeypatch,
):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())

    def contact_at_close_boundary(stage):
        if stage == "bread_grasp_close":
            monitor.unexpected_contacts.append(
                {
                    "stage": stage,
                    "robot_geom": "fixed_jaw_box4",
                    "other_geom": "toaster_bread_left_collision",
                    "bread_large_face_valid": False,
                }
            )

    monitor.set_stage_callback = contact_at_close_boundary
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "unexpected_robot_contact_during_close"
    assert arm.close_calls == 0
    assert monitor.retention_calls == 0
    assert result.stage_results[-1]["dynamic_close_skipped"] is True
    assert (
        result.quality["close_boundary_gate_failure"]["unexpected_contacts"][0]["stage"]
        == "bread_grasp_close"
    )


def test_mid_close_axis_failure_stops_before_acquisition_retention_and_suffix(
    monkeypatch,
):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())
    tracker = quality.BreadEntryPadAxisTracker()

    def close_with_recovered_dip(*_args, **_kwargs):
        arm.close_calls += 1
        tracker.observe(0.95, stage="bread_grasp_close")
        tracker.observe(0.89, stage="bread_grasp_close")
        tracker.observe(0.99, stage="bread_grasp_close")
        monitor.failure = tracker.failure()
        return True

    arm.close_until_contact = close_with_recovered_dip
    monkeypatch.setattr(
        primitives,
        "bread_thickness_axis",
        lambda *_args: np.array([0.0, 1.0, 0.0]),
    )
    monkeypatch.setattr(
        primitives,
        "intended_pad_geoms",
        lambda _model: {"static": (1,), "moving": (2,)},
    )
    monkeypatch.setattr(
        primitives,
        "observe_acquisition",
        lambda *_args, **_kwargs: pytest.fail(
            "close axis failure must precede acquisition observation"
        ),
    )
    monkeypatch.setattr(
        primitives,
        "plan_bread_transport_suffix",
        lambda *_args, **_kwargs: pytest.fail(
            "close axis failure must not plan transport"
        ),
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "entry_pad_axis_misaligned"
    assert arm.close_calls == 1
    assert monitor.retention_calls == 0
    assert result.quality["close_gate_failure"]["entry_pad_axis_failure"] == {
        "reason": "entry_pad_axis_misaligned",
        "stage": "bread_grasp_close",
        "value": pytest.approx(0.89),
        "threshold": quality.MINIMUM_PAD_AXIS_ALIGNMENT,
    }


def test_invalid_surface_contact_during_close_stops_before_acquisition(
    monkeypatch,
):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_close")
    env = SimpleNamespace(model=object(), data=SimpleNamespace())

    def close_with_invalid_surface(*_args, **_kwargs):
        arm.close_calls += 1
        monitor.unexpected_contacts.append(
            {
                "stage": "bread_grasp_close",
                "robot_geom": "fixed_jaw_box4",
                "other_geom": "toaster_bread_left_collision",
                "bread_large_face_valid": False,
                "bread_large_face_failure_reason": ("outside_large_face_interior"),
            }
        )
        return True

    arm.close_until_contact = close_with_invalid_surface
    monkeypatch.setattr(
        primitives,
        "bread_thickness_axis",
        lambda *_args: np.array([0.0, 1.0, 0.0]),
    )
    monkeypatch.setattr(
        primitives,
        "intended_pad_geoms",
        lambda _model: {"static": (1,), "moving": (2,)},
    )
    monkeypatch.setattr(
        primitives,
        "observe_acquisition",
        lambda *_args, **_kwargs: pytest.fail(
            "unexpected close contact must precede acquisition observation"
        ),
    )
    monkeypatch.setattr(
        primitives,
        "plan_bread_transport_suffix",
        lambda *_args, **_kwargs: pytest.fail(
            "unexpected close contact must not plan transport"
        ),
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert result.failure_reason == "unexpected_robot_contact_during_close"
    assert arm.close_calls == 1
    assert monitor.retention_calls == 0
    assert (
        result.quality["close_gate_failure"]["unexpected_contacts"][0][
            "bread_large_face_failure_reason"
        ]
        == "outside_large_face_interior"
    )


def test_preclose_unexpected_contact_is_not_relabelled_as_close_contact():
    monitor = _PrimitiveMonitor()
    monitor.unexpected_contacts.append(
        {
            "stage": "bread_grasp_entry",
            "robot_geom": "fixed_jaw_box4",
            "other_geom": "table",
        }
    )
    close_baseline = len(monitor.unexpected_contacts)

    assert (
        primitives._bread_runtime_gate_failure(
            monitor,
            close_baseline,
            unexpected_contact_reason="unexpected_robot_contact_during_close",
        )
        is None
    )


def test_valid_entry_closes_once_and_acquisition_uses_postclose_live_axis(
    monkeypatch,
):
    arm = _PrimitiveArm()
    monitor = _PrimitiveMonitor()
    plan = _entry_plan("grasp_entry_1", "grasp_entry_2", "grasp_entry", "grasp_close")
    env = SimpleNamespace(
        model=object(),
        data=SimpleNamespace(ctrl=np.zeros(6)),
    )
    arm.m = env.model
    arm.d = env.data
    arm.aids = np.arange(6)
    observed_calls: list[tuple[tuple, dict]] = []
    close_kwargs = {}

    def close_once(*_args, **kwargs):
        arm.close_calls += 1
        close_kwargs.update(kwargs)
        return True

    arm.close_until_contact = close_once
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

    def observe(*args, **kwargs):
        observed_calls.append((args, kwargs))
        return observation

    def move_valid_entry(_arm, _monitor, _plan, waypoint, **_kwargs):
        return {"stage": f"bread_{waypoint.stage}"}

    monkeypatch.setattr(primitives, "_move_waypoint", move_valid_entry)
    monkeypatch.setattr(
        primitives,
        "bread_thickness_axis",
        lambda *_args: np.array([0.0, 1.0, 0.0]),
    )
    monkeypatch.setattr(
        primitives,
        "intended_pad_geoms",
        lambda _model: {"static": (1,), "moving": (2,)},
    )
    monkeypatch.setattr(primitives, "observe_acquisition", observe)
    monkeypatch.setattr(
        primitives,
        "plan_bread_grasp_seating",
        lambda *_args, **_kwargs: pytest.fail(
            "non-front source must not plan grasp seating"
        ),
    )
    monkeypatch.setattr(
        primitives,
        "plan_bread_transport_suffix",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            primitives.PlanningError("expected_suffix_stop")
        ),
    )
    _patch_failed_transfer_tail(monkeypatch)

    result = primitives.execute_bread_transfer(env, arm, plan, monitor)

    assert arm.close_calls == 1
    assert close_kwargs["start_pct"] == pytest.approx(12.0)
    assert monitor.retention_calls == 1
    assert len(observed_calls) == 1
    args, kwargs = observed_calls[0]
    assert args == (arm, "toaster_bread_left")
    assert set(kwargs) == {"contact_close_succeeded", "maximum_penetration_m"}
    assert (
        result.failure_reason == "runtime_transport_replan_failed:expected_suffix_stop"
    )
