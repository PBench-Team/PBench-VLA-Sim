from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.toaster.catalog import TASKS, BreadTransfer, get_task
from tasks.toaster.environment import make_env
from tasks.toaster.expert import planning
from tasks.toaster.expert.models import JointWaypoint, PrimitivePlan
from tasks.toaster.expert.planning import (
    BREAD_PINCH_AXIS_SCORE_MIN,
    INSERTION_CARTESIAN_STEP_M,
    _return_home_template,
    plan_task,
)
from tasks.toaster.instance import (
    CONTAINER_BODY_BY_POSITION,
    TOASTER_SLOT_REFERENCE_SITE_BY_SIDE,
    apply_instance,
    instance_for_task,
)
from tasks.toaster.layout import LAYOUT_IDS, scene_for_layout
from tasks.toaster.strategy import strategy_for_layout


def _plan(task_id: str):
    spec = next(task for task in TASKS if task.task_id == task_id)
    env = make_env()
    try:
        apply_instance(env.model, env.data, instance_for_task(spec))
        return plan_task(env, spec, env.initial_qpos())
    finally:
        env.close()


def test_planner_uses_the_physical_antipodal_axis_threshold() -> None:
    assert BREAD_PINCH_AXIS_SCORE_MIN == 0.9


@pytest.mark.parametrize("layout_id", LAYOUT_IDS)
def test_slider_up_trajectory_follows_the_live_handle(layout_id: int) -> None:
    spec = get_task("task5")
    scene = scene_for_layout(layout_id)
    env = make_env(scene, instance=instance_for_task(spec, scene=scene))
    try:
        plan = plan_task(env, spec, env.initial_qpos())
        primitive = plan.primitive_plans[0]
        handle_center = env.data.geom("toaster_slider_handle_collision").xpos
        assert primitive.target_position_m == pytest.approx(
            (handle_center[0] - 0.040, handle_center[1] - 0.014, 0.040)
        )
    finally:
        env.close()


@pytest.mark.parametrize("layout_id", LAYOUT_IDS)
def test_bread_targets_follow_the_live_layout(layout_id: int) -> None:
    spec = get_task("task1")
    scene = scene_for_layout(layout_id)
    env = make_env(scene, instance=instance_for_task(spec, scene=scene))
    try:
        slot_target = planning._bread_target_body_origin(
            "toaster_left_slot",
            env=env,
        )
        container_target = planning._bread_target_body_origin(
            "rear_container",
            env=env,
        )
        assert slot_target == pytest.approx(
            env.data.site(TOASTER_SLOT_REFERENCE_SITE_BY_SIDE["left"]).xpos
        )
        assert container_target[:2] == pytest.approx(
            env.data.body(CONTAINER_BODY_BY_POSITION["rear"]).xpos[:2]
        )
    finally:
        env.close()


def _mock_grasp_seating_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reference_residual_m: float = 0.0,
):
    start = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    goal = start.copy()
    goal[0] += 0.01
    initial_geom_xpos = np.array(
        [
            [1.0, 2.0, 3.0],
            [9.0, 9.0, 9.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    data = SimpleNamespace(
        qpos=start.copy(),
        qvel=np.arange(6, dtype=float) + 10.0,
        ctrl=np.arange(6, dtype=float) + 20.0,
        xpos=np.array([[0.2, 0.3, 0.4]]),
        xmat=np.eye(3).reshape(1, 9),
        geom_xpos=initial_geom_xpos.copy(),
    )
    seen: dict[str, object] = {}

    class FakeArm:
        def __init__(self, model, arm_data):
            self.m = model
            self.d = arm_data
            self.qadr = np.arange(6)
            self.aids = np.arange(6)
            self.pads = {"static": (2,), "moving": (3,)}

        def qpos(self):
            return self.d.qpos[self.qadr].copy()

        def pad_axis(self):
            delta = self.d.geom_xpos[3] - self.d.geom_xpos[2]
            return delta / np.linalg.norm(delta)

        def grip_rad(self, percentage):
            assert percentage == planning.OPEN_GRIPPER_PCT
            return goal[5]

    offset = (
        strategy_for_layout(0).bread_source("front_container").grasp_seating_offset_m
    )
    assert offset is not None

    def forward(_model, arm_data):
        arm_data.geom_xpos[:] = initial_geom_xpos
        if np.allclose(arm_data.qpos[:6], goal, rtol=0.0, atol=1e-12):
            arm_data.geom_xpos[0, 1] += offset + reference_residual_m
            arm_data.geom_xpos[2, 1] += 0.0004
            arm_data.geom_xpos[3, 1] += 0.0003

    def solve(_arm, target, source_pinch, start_q, _stats, **kwargs):
        seen["target"] = target
        seen["source_pinch"] = source_pinch.copy()
        seen["solver_start"] = start_q.copy()
        seen["solver_kwargs"] = kwargs
        return goal.copy(), {"mock": True}

    def allowlist(_model, **kwargs):
        seen["allowlist_kwargs"] = kwargs
        return {(11, 30)}

    def append(waypoints, _checker, **kwargs):
        seen["append"] = kwargs
        waypoints.append(
            JointWaypoint(
                kwargs["stage"],
                tuple(kwargs["qpos"]),
                tuple(kwargs["reference_target_m"]),
                tuple(kwargs["motion_axis"]),
            )
        )

    env = SimpleNamespace(model=object(), data=data, scene=scene_for_layout(0))
    monkeypatch.setattr(planning, "Arm", FakeArm)
    monkeypatch.setattr(planning.mujoco, "mj_forward", forward)
    monkeypatch.setattr(planning.mujoco, "mj_name2id", lambda *_args: 0)
    monkeypatch.setattr(planning, "_jaw_reference_ids", lambda _model: (0, 1))
    monkeypatch.setattr(
        planning,
        "_bread_pose_measurements",
        lambda arm, *_args: (arm.d.geom_xpos[0].copy(),),
    )
    monkeypatch.setattr(
        planning,
        "bread_thickness_axis",
        lambda *_args: np.array([0.0, 1.0, 0.0]),
    )
    monkeypatch.setattr(
        planning,
        "_bread_acquisition_geometry",
        lambda *_args: SimpleNamespace(face_approach_axis=np.array([0.0, 0.0, -1.0])),
    )
    monkeypatch.setattr(planning, "_solve_bread_acquisition_target", solve)
    monkeypatch.setattr(
        planning,
        "KinematicCollisionChecker",
        lambda *_args: seen.setdefault("checker", object()),
    )
    monkeypatch.setattr(planning, "bread_contact_allowlist", allowlist)
    monkeypatch.setattr(planning, "_append_checked_waypoint", append)
    monkeypatch.setattr(
        planning,
        "_require_bread_acquisition_pad_axis_along_edge",
        lambda *args, **kwargs: seen.setdefault("axis_edge", (args, kwargs)),
    )
    monkeypatch.setattr(
        planning,
        "_bread_target_body_origin",
        lambda _target, **_kwargs: np.zeros(3),
    )
    return env, start, goal, seen


def test_front_grasp_seating_uses_live_fixed_pad_target_and_restores_state(
    monkeypatch,
):
    env, start, goal, seen = _mock_grasp_seating_world(monkeypatch)
    before = tuple(
        value.copy() for value in (env.data.qpos, env.data.qvel, env.data.ctrl)
    )
    step = BreadTransfer("left", "front_container", "toaster_left_slot")

    result = planning.plan_bread_grasp_seating(env, step, 3, start.copy())

    offset = (
        strategy_for_layout(0).bread_source("front_container").grasp_seating_offset_m
    )
    assert offset is not None
    expected_target = np.array([1.0, 2.0 + offset, 3.0])
    target = seen["target"]
    assert target.stage == "grasp_seating"
    assert target.reference_m == pytest.approx(expected_target)
    assert target.motion_axis == pytest.approx([0.0, 1.0, 0.0])
    assert target.active_bread_contact and target.pad_axis_edge_required
    assert seen["solver_kwargs"]["branch_reference_q"] == pytest.approx(start)
    assert [waypoint.stage for waypoint in result.waypoints] == [
        "primitive_start",
        "grasp_seating",
    ]
    assert result.final_qpos_rad == pytest.approx(goal)
    assert result.diagnostics["offset_m"] == pytest.approx(0.00058)
    assert result.diagnostics["realization"][
        "fixed_reference_target_residual_m"
    ] == pytest.approx(0.0)
    assert seen["append"]["active_bread_target"] == "left"
    assert seen["allowlist_kwargs"] == {"stage": "grasp_seating", "target": "left"}
    assert "plan_bread_grasp_seating" in planning.__all__
    for actual, expected in zip((env.data.qpos, env.data.qvel, env.data.ctrl), before):
        assert np.array_equal(actual, expected)


def test_front_grasp_seating_rejects_bad_realization_and_restores_state(
    monkeypatch,
):
    residual = planning.BREAD_GRASP_SEATING_REALIZATION_LIMIT_M + 1e-6
    env, start, _goal, _seen = _mock_grasp_seating_world(
        monkeypatch,
        reference_residual_m=residual,
    )
    before = tuple(
        value.copy() for value in (env.data.qpos, env.data.qvel, env.data.ctrl)
    )

    with pytest.raises(planning.PlanningError) as error:
        planning.plan_bread_grasp_seating(
            env,
            BreadTransfer("left", "front_container", "toaster_left_slot"),
            0,
            start,
        )

    assert error.value.reason == "bread_grasp_seating_realization_failed"
    for actual, expected in zip((env.data.qpos, env.data.qvel, env.data.ctrl), before):
        assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "task_id",
    ["task1", "task2", "task3", "task4", "task5", "task7", "task9"],
)
def test_currently_feasible_tasks_produce_executor_ready_plans(task_id: str) -> None:
    plan = _plan(task_id)
    spec = next(task for task in TASKS if task.task_id == task_id)

    assert [primitive.step for primitive in plan.ordered_primitives] == list(spec.steps)
    assert len(plan.primitive_plans) == len(spec.steps)
    assert all(
        len(waypoint.qpos_rad) == 6
        for primitive in plan.primitive_plans
        for waypoint in primitive.waypoints
    )
    assert all(primitive.target_position_m for primitive in plan.primitive_plans)
    assert all(primitive.motion_axis for primitive in plan.primitive_plans)
    assert all(primitive.diagnostics for primitive in plan.primitive_plans)
    assert not any(
        waypoint.stage == "return_home"
        for primitive in plan.primitive_plans
        for waypoint in primitive.waypoints
    )
    assert plan.final_waypoints[-1].stage == "return_home"
    assert plan.final_qpos_rad == pytest.approx(ROBOT_INITIAL_QPOS_RAD)
    assert plan.transition_mode == "continuous"
    assert plan.planning_metrics["primitive_count"] == len(spec.steps)
    assert plan.planning_metrics["home_suffix_count"] == 1
    assert (
        plan.planning_metrics["final_waypoints_runtime_revalidation_required"] is True
    )
    json.dumps(plan.to_dict(), sort_keys=True)


@pytest.mark.parametrize("task_id", ["task1"])
def test_two_bread_transfers_are_continuous_and_only_home_at_end(
    task_id: str,
) -> None:
    plan = _plan(task_id)

    assert len(plan.primitive_plans) == 2
    first, second = plan.primitive_plans
    assert isinstance(first.step, BreadTransfer)
    assert isinstance(second.step, BreadTransfer)
    assert second.start_qpos_rad == pytest.approx(first.final_qpos_rad)
    assert second.waypoints[0].stage == "primitive_start"
    assert first.waypoints[-1].stage == "grasp_close"
    assert first.waypoints[-1].qpos_rad == pytest.approx(first.waypoints[-2].qpos_rad)
    assert first.diagnostics["phase"] == "acquisition"
    assert first.diagnostics["runtime_transport_replan_required"] is True
    assert second.diagnostics["phase"] == "runtime_acquisition_replan_pending"
    assert len(second.waypoints) == 1
    assert all(
        waypoint.qpos_rad != pytest.approx(ROBOT_INITIAL_QPOS_RAD)
        for primitive in plan.primitive_plans
        for waypoint in primitive.waypoints[1:]
    )
    assert first.diagnostics["insertion_cartesian_step_m"] == pytest.approx(
        INSERTION_CARTESIAN_STEP_M
    )
    assert plan.planning_metrics["runtime_replan_placeholder_count"] == 1
    assert not any(
        waypoint.stage.startswith("insertion_")
        for primitive in plan.primitive_plans
        for waypoint in primitive.waypoints
    )


def test_primitive_plan_keeps_step_target_axis_and_diagnostics() -> None:
    step = BreadTransfer(
        bread="left",
        source="front_container",
        target="toaster_left_slot",
    )
    start = JointWaypoint("start", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    finish = JointWaypoint(
        "finish",
        (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
        reference_target_m=(0.1, 0.2, 0.3),
        motion_axis=(0.0, 0.0, -2.0),
    )

    primitive = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(start, finish),
        target_body="toaster_bread_left",
        target_position_m=(0.1, 0.2, 0.3),
        motion_axis=(0.0, 0.0, -3.0),
        diagnostics={"reference": "fixed_pad"},
    )

    assert primitive.kind == "bread_transfer"
    assert primitive.start_qpos_rad == start.qpos_rad
    assert primitive.final_qpos_rad == finish.qpos_rad
    assert primitive.motion_axis == pytest.approx((0.0, 0.0, -1.0))
    assert primitive.to_dict()["step"] == step.to_dict()


def test_return_home_template_closes_gripper_then_returns_home() -> None:
    start = np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float).copy()
    start[:5] += 0.1
    start[5] += 0.2

    result = _return_home_template(start)

    assert [waypoint.stage for waypoint in result] == [
        "post_task_close",
        "return_home",
    ]
    assert result[0].qpos_rad[:5] == pytest.approx(start[:5])
    assert result[0].qpos_rad[5] == pytest.approx(ROBOT_INITIAL_QPOS_RAD[5])
    assert result[-1].qpos_rad == pytest.approx(ROBOT_INITIAL_QPOS_RAD)


def test_plan_task_does_not_collision_check_stale_home_template(monkeypatch) -> None:
    spec = get_task("task2")
    start = np.asarray(ROBOT_INITIAL_QPOS_RAD, dtype=float)
    terminal = start.copy()
    terminal[0] += 0.1
    primitive = PrimitivePlan(
        step_index=0,
        step=spec.steps[0],
        waypoints=(
            JointWaypoint("primitive_start", tuple(start)),
            JointWaypoint("mechanism_retreat", tuple(terminal)),
        ),
        target_body="toaster_right_button",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 1.0, 0.0),
    )
    checker = SimpleNamespace(
        edge_is_free=lambda *_args, **_kwargs: pytest.fail(
            "nominal plan must not check stale return-home scene"
        )
    )
    monkeypatch.setattr(
        planning,
        "_planning_context",
        lambda _env, _start: (object(), checker),
    )
    monkeypatch.setattr(
        planning,
        "_plan_primitive",
        lambda *_args, **_kwargs: primitive,
    )

    plan = plan_task(object(), spec, start)

    assert plan.final_waypoints[-1].stage == "return_home"
    assert plan.final_waypoints[-1].qpos_rad == pytest.approx(ROBOT_INITIAL_QPOS_RAD)
    assert (
        plan.planning_metrics["final_waypoints_runtime_revalidation_required"] is True
    )


@pytest.mark.parametrize(
    "bad_qpos",
    [
        (0.0,) * 5,
        (0.0, 0.0, 0.0, 0.0, 0.0, float("nan")),
    ],
)
def test_waypoint_rejects_non_six_dimensional_or_nonfinite_qpos(
    bad_qpos: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="six|6 finite"):
        JointWaypoint("bad", bad_qpos)  # type: ignore[arg-type]
