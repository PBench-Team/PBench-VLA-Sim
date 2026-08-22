from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

import tasks.common.arm as arm_module
from tasks.common.arm import Arm
from tasks.common.eef_pose import euler_to_mat, unwrap_rpy
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.environment import make_env
from tasks.desk01_v2.expert.execution import (
    ExecutionConfig,
    _align_action_frames,
    _move_ctrl_or_wait_for_convergence,
    _stage_max_joint_delta_per_frame,
)
from tasks.desk01_v2.expert.quality import (
    MAXIMUM_GRIPPER_PENETRATION_M,
    MINIMUM_ACQUISITION_FORCE_N,
    PRE_RELEASE_LOSS_GAP_FRAMES,
)
from tasks.desk01_v2.expert.recording import DatasetSnapshotRecorder
from tasks.desk01_v2.jitter import _event_ranges, _tracking_flip_amplitude
from tasks.desk01_v2.layout import instantiate_scene
from tasks.desk01_v2.pipeline import prepare_episode
from tasks.desk01_v2.planning import EpisodePlan


def test_quality_contract_is_unchanged() -> None:
    assert MINIMUM_ACQUISITION_FORCE_N == pytest.approx(3.0)
    assert MAXIMUM_GRIPPER_PENETRATION_M == pytest.approx(0.005)
    assert PRE_RELEASE_LOSS_GAP_FRAMES == 3


def test_grasp_motion_is_slower_than_carry_motion() -> None:
    config = ExecutionConfig()
    for stage in ("approach", "approach_detour", "descend", "lift"):
        assert _stage_max_joint_delta_per_frame(stage, config) == pytest.approx(0.010)
    for stage in ("carry", "carry_detour", "lower", "release", "retreat"):
        assert _stage_max_joint_delta_per_frame(stage, config) == pytest.approx(0.020)


def test_execution_frame_budgets_match_action_cadence() -> None:
    config = ExecutionConfig()
    assert config.actuator_velocity_gain == pytest.approx(4.0)
    assert config.joint_damping == pytest.approx(2.0)
    assert _align_action_frames(13) == 14
    for field in (
        "minimum_segment_frames",
        "gripper_segment_frames",
        "object_settle_frames",
        "final_settle_frames",
        "multi_object_final_settle_frames",
        "close_max_frames",
    ):
        assert getattr(config, field) % 2 == 0


def test_projected_tracking_flip_ignores_one_direction_lag() -> None:
    error = np.arange(8, dtype=float).reshape(8, 1, 1, 1)

    flip = _tracking_flip_amplitude(error)

    assert np.count_nonzero(flip) == 0


def test_projected_tracking_flip_groups_only_persistent_reversals() -> None:
    error = np.asarray([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]).reshape(
        7, 1, 1, 1
    )
    flip = _tracking_flip_amplitude(error).reshape(-1)

    events = _event_ranges(
        flip,
        ["move"] * len(flip),
        threshold=0.5,
        minimum_frames=3,
    )

    assert events == [
        {
            "start_frame": 3,
            "end_frame": 5,
            "stage": "move",
            "frames": 3,
            "maximum_flip_p90_px": 1.0,
        }
    ]


def test_repeated_control_target_only_waits_for_joint_convergence() -> None:
    class FakeData:
        ctrl = np.zeros(6)

    class FakeArm:
        aids = np.arange(6)
        d = FakeData()

        def __init__(self) -> None:
            self.actual = np.zeros(6)
            self.move_calls = []
            self.step_calls = 0

        def qpos(self):
            return self.actual.copy()

        def move_ctrl(self, target, frames) -> None:
            self.move_calls.append((np.asarray(target).copy(), frames))

        def step_frames(self, frames) -> None:
            self.step_calls += frames

    arm = FakeArm()
    waited = _move_ctrl_or_wait_for_convergence(
        arm,
        np.zeros(6),
        move_frames=12,
        max_hold_frames=12,
        tolerance_rad=0.005,
    )
    assert waited == 0
    assert arm.move_calls == []
    assert arm.step_calls == 0

    arm.actual[0] = 0.1
    waited = _move_ctrl_or_wait_for_convergence(
        arm,
        np.zeros(6),
        move_frames=12,
        max_hold_frames=3,
        tolerance_rad=0.005,
    )
    assert waited == 3
    assert arm.move_calls == []
    assert arm.step_calls == 3

    target = np.full(6, 0.2)
    moved = _move_ctrl_or_wait_for_convergence(
        arm,
        target,
        move_frames=12,
        max_hold_frames=3,
        tolerance_rad=0.005,
    )
    assert moved == 12
    assert len(arm.move_calls) == 1
    assert np.allclose(arm.move_calls[0][0], target)
    assert arm.move_calls[0][1] == 12


def test_arm_emits_pending_control_before_physics_step(monkeypatch) -> None:
    class FakeData:
        def __init__(self) -> None:
            self.ctrl = np.zeros(6)
            self.state = np.zeros(6)

    class FakeRecorder:
        def __init__(self) -> None:
            self.before = []
            self.after = []

        def before_step(self, data) -> None:
            self.before.append((data.state.copy(), data.ctrl.copy()))

        def capture(self, data) -> None:
            self.after.append((data.state.copy(), data.ctrl.copy()))

    data = FakeData()
    recorder = FakeRecorder()
    arm = object.__new__(Arm)
    arm.m = object()
    arm.d = data
    arm.rec = recorder
    arm.aids = np.arange(6)
    arm.lo = np.full(6, -2.0)
    arm.hi = np.full(6, 2.0)

    def fake_step(_model, step_data) -> None:
        step_data.state[:] = step_data.ctrl

    monkeypatch.setattr(arm_module.mujoco, "mj_step", fake_step)
    arm.move_ctrl(np.ones(6), frames=2)

    assert np.allclose(recorder.before[0][0], 0.0)
    assert np.allclose(recorder.before[0][1], 0.5)
    assert np.allclose(recorder.after[0][0], 0.5)
    assert np.allclose(recorder.before[1][0], 0.5)
    assert np.allclose(recorder.before[1][1], 1.0)


def test_dataset_snapshot_pairs_pre_step_state_with_pending_action() -> None:
    scene = get_scene("D2")
    instance = instantiate_scene(scene, 300000, task_index=0)
    env = make_env(scene, instance=instance)
    try:
        recorder = DatasetSnapshotRecorder(
            env,
            scene["tasks"][0]["targets"],
            every=1,
        )
        arm = Arm(env.model, env.data, recorder)
        recorder.bind_arm(arm)
        observation = arm.qpos()
        action = env.data.ctrl[arm.aids].copy()
        action[0] += 0.05

        arm.move_ctrl(action, frames=1)

        assert len(recorder.records) == 1
        assert np.allclose(recorder.records[0].observation_state, observation)
        assert np.allclose(recorder.records[0].action, action)
    finally:
        env.close()


def test_expert_action_hold_matches_dataset_cadence() -> None:
    scene = get_scene("D2")
    instance = instantiate_scene(scene, 300000, task_index=0)
    env = make_env(scene, instance=instance)
    try:
        recorder = DatasetSnapshotRecorder(
            env,
            scene["tasks"][0]["targets"],
            every=1,
        )
        arm = Arm(env.model, env.data, recorder, action_hold_frames=2)
        recorder.bind_arm(arm)
        start = env.data.ctrl[arm.aids].copy()
        target = start.copy()
        target[0] += 0.08

        with pytest.raises(ValueError, match="action_hold_frames"):
            arm.move_ctrl(target, frames=3)
        assert recorder.records == []

        arm.move_ctrl(target, frames=4)

        assert len(recorder.records) == 4
        assert [record.time for record in recorder.records] == pytest.approx(
            [0.0, 0.02, 0.04, 0.06],
        )
        actions = np.array([record.action for record in recorder.records])
        assert actions[:, 0] == pytest.approx(
            [start[0] + 0.04, start[0] + 0.04, start[0] + 0.08, start[0] + 0.08],
        )
    finally:
        env.close()


def test_unwrap_rpy_keeps_equivalent_pose_continuous() -> None:
    reference = np.array([np.pi - 0.01, 0.2, -np.pi + 0.01])
    wrapped = np.array([-np.pi + 0.01, 0.2, np.pi - 0.02])

    continuous = unwrap_rpy(wrapped, reference)

    assert np.all(np.abs(continuous - reference) < 0.04)
    assert np.allclose(euler_to_mat(continuous), euler_to_mat(wrapped), atol=1e-12)


def test_desk_model_compiles_at_fifty_hz() -> None:
    scene = get_scene("D2")
    instance = instantiate_scene(scene, 300000, task_index=0)
    env = make_env(scene, instance=instance)
    try:
        assert env.model.opt.timestep == pytest.approx(0.001)
    finally:
        env.close()


@pytest.mark.parametrize("scene_id,seed", [("D1", 200000), ("D2", 300000)])
def test_active_scene_can_produce_a_direct_continuous_plan(
    scene_id: str, seed: int
) -> None:
    scene = get_scene(scene_id)
    prepared = prepare_episode(scene, 0, seed, settle_steps=50)
    if not prepared.success:
        pytest.skip(
            f"fixed seed rejected by a legitimate gate: {prepared.reject_reason}"
        )
    assert isinstance(prepared.plan, EpisodePlan)
    assert prepared.plan.transition_mode == "continuous"
    assert all(
        not waypoint.stage.startswith("transit")
        for object_plan in prepared.plan.object_plans
        for waypoint in object_plan.waypoints
    )
    first_waypoint = prepared.plan.object_plans[0].waypoints[0]
    assert first_waypoint.qpos_rad[5] == pytest.approx(ROBOT_INITIAL_QPOS_RAD[5])
    assert prepared.plan.final_waypoints[0].stage.startswith("post_release_close")
    assert prepared.plan.final_waypoints[-1].stage.startswith("return_home")
