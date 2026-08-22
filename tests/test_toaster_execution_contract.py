from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.toaster.catalog import get_task
from tasks.toaster.expert import execution
from tasks.toaster.instance import instance_for_task
from tasks.toaster.layout import scene_for_layout


class _FakeArm:
    def __init__(self, model, data, recorder, *, action_hold_frames):
        self.m = model
        self.d = data
        self.recorder = recorder
        self.action_hold_frames = action_hold_frames
        self.aids = np.arange(6)
        self._qpos = np.asarray(data.qpos[:6], dtype=float).copy()

    def init_rest(self, *, settle, pose):
        self._qpos = np.asarray(pose, dtype=float).copy()
        self.d.qpos[:6] = self._qpos
        self.d.ctrl[:6] = self._qpos

    def qpos(self):
        return self._qpos.copy()


class _FakeMonitor:
    def __init__(self, env, recorder=None):
        self.env = env
        self.recorder = recorder
        self.unexpected_contacts = []
        self.pre_release_loss = False
        self.pre_release_loss_stage = None

    def set_stage(self, _stage, **_metadata):
        return


def _fake_env():
    home = np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
    scene = scene_for_layout(0)
    return SimpleNamespace(
        model=object(),
        data=SimpleNamespace(qpos=home.copy(), ctrl=home.copy()),
        scene=scene,
        instance=instance_for_task("task2", scene=scene),
        reset_generation=1,
        initial_qpos=lambda: home.copy(),
    )


def _plan(spec, **overrides):
    values = {
        "task_id": spec.task_id,
        "instruction": spec.instruction,
        "initial_profile": spec.initial_profile,
        "start_qpos_rad": tuple(float(value) for value in ROBOT_INITIAL_QPOS_RAD),
        "primitive_plans": (SimpleNamespace(step=spec.steps[0]),),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"instruction": "wrong instruction"}, "plan instruction differs"),
        ({"initial_profile": "wrong_profile"}, "plan initial profile differs"),
        (
            {
                "start_qpos_rad": tuple(
                    float(value)
                    for value in (
                        np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
                        + np.array([1e-12, 0.0, 0.0, 0.0, 0.0, 0.0])
                    )
                )
            },
            "plan start qpos differs",
        ),
    ],
)
def test_execute_plan_rejects_stale_contract_before_capture(
    monkeypatch,
    override,
    message,
):
    spec = get_task("task2")
    monkeypatch.setattr(
        execution,
        "capture_task_state",
        lambda _env: pytest.fail("state captured before plan contract validation"),
    )

    with pytest.raises(ValueError, match=message):
        execution.execute_plan(_fake_env(), _plan(spec, **override), spec=spec)


@pytest.mark.parametrize(
    "instance",
    [None, instance_for_task("task3")],
)
def test_execute_plan_rejects_wrong_environment_instance_before_capture(
    monkeypatch,
    instance,
):
    spec = get_task("task2")
    env = _fake_env()
    env.instance = instance
    monkeypatch.setattr(
        execution,
        "capture_task_state",
        lambda _env: pytest.fail("state captured before instance validation"),
    )

    with pytest.raises(ValueError, match="environment instance differs"):
        execution.execute_plan(env, _plan(spec), spec=spec)


def test_execute_plan_rejects_non_target_change_before_planning_home(monkeypatch):
    spec = get_task("task2")
    env = _fake_env()
    initial_state = object()
    pre_home_state = object()
    captured_states = iter((initial_state, pre_home_state))
    runtime_primitive = SimpleNamespace(step=spec.steps[0])

    monkeypatch.setattr(execution, "Arm", _FakeArm)
    monkeypatch.setattr(execution, "ExecutionMonitor", _FakeMonitor)
    monkeypatch.setattr(
        execution,
        "capture_task_state",
        lambda _env: next(captured_states),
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

    def reject_preservation(initial, final, actual_spec):
        assert initial is initial_state
        assert final is pre_home_state
        assert actual_spec is spec
        return {"success": False}

    monkeypatch.setattr(execution, "preservation_metrics", reject_preservation)
    monkeypatch.setattr(
        execution,
        "plan_return_home",
        lambda *_args: pytest.fail("changed state must not plan return home"),
    )
    monkeypatch.setattr(
        execution,
        "_move_home_suffix",
        lambda *_args: pytest.fail("changed state must not execute return home"),
    )
    monkeypatch.setattr(
        execution,
        "evaluate_task",
        lambda *_args, **_kwargs: {
            "success": False,
            "failure_reason": "non_target_state_changed",
        },
    )

    result = execution.execute_plan(env, _plan(spec), spec=spec)

    assert result.success is False
    assert result.failure_reason == "non_target_state_changed"
    assert result.home_count == 0
    assert result.completed_step_count == 1
