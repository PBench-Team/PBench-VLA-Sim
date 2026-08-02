"""Randomized layout, planner, and automatic expert integration tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

import tasks.desk01.expert.retry as retry_module
import tasks.desk01.expert.recording as recording_module
import tasks.desk01.planning as planning_module
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01.feasibility.build_grasp_reliability_v3 import (
    build_v3_calibration,
)
from tasks.desk01.feasibility.compare_grasp_sweep_rollouts import (
    compare_rollouts,
)
from tasks.desk01.feasibility.merge_grasp_sweep_results import merge_results
from tasks.desk01.feasibility.probe_single_grasp_sweep import (
    EXCLUDED_CELLS_BY_SHAPE,
    _admission_report,
    _calibrated_score,
    _execute_pick_cycle,
    _included_cells,
    _plan_pick_cycle_candidates,
    _reset_and_settle,
    _sample_pose,
    make_single_block_env,
)
from tasks.desk01.feasibility.probe_recorded_grasp_candidates import (
    recorded_poses,
)
from tasks.desk01.expert.collect import (
    _recorded_transport_contact_audit,
    attempt_schedule,
)
from tasks.desk01.expert.collect_parallel import split_quota
from tasks.desk01.expert.merge_shards import _aggregate_manifest, _validate_shards
from tasks.desk01.expert.executor import (
    ExecutionConfig,
    _final_settle_frame_count,
    _transport_failure_reason,
    execute_episode_plan,
)
from tasks.desk01.expert.recording import (
    StepSnapshot,
    materialize_step_records,
)
from tasks.desk01.grasp_quality import (
    AcquisitionObservation,
    MINIMUM_ACQUISITION_FORCE_N,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PreReleaseContactTracker,
    acquisition_failure_reason,
    intended_pad_geoms,
)
from tasks.desk01.grasp_reliability import (
    estimate_grasp_reliability,
    radial_alignment_bin,
)
from tasks.desk01.layout import (
    BLOCK_REACH_RADIUS_M,
    AssetPlacement,
    instantiate_scene,
    placement_gap_m,
    placement_overlaps_initial_robot,
)
from tasks.desk01.pipeline import build_difficulty_quotas, prepare_episode
from tasks.desk01.planning import (
    EpisodePlan,
    GraspCandidate,
    PICK_FACE_CLEARANCE_M,
    PlanningFailure,
    generate_grasp_candidates,
    grasp_geometry_priority,
    pick_fixed_pad_target,
    plan_box_placement_options,
    plan_episode,
)
from tasks.desk01.scene import get_scene, make_env
from tasks.desk01.validation import validate_instance_physics
from tasks.desk01.timing import reliability_status, summarize_timings


def _successful_acquisition_observation(
    penetration_m: float,
) -> AcquisitionObservation:
    return AcquisitionObservation(
        contact_close_succeeded=True,
        fixed_contact_valid=True,
        moving_contact_valid=True,
        fixed_force_n=3.0,
        moving_force_n=3.0,
        fixed_normal_alignment=0.8,
        moving_normal_alignment=0.8,
        maximum_penetration_m=penetration_m,
    )


def test_grasp_penetration_accepts_five_mm_but_not_more() -> None:
    assert MINIMUM_INITIAL_CONTACT_FORCE_N == 0.5
    assert MINIMUM_ACQUISITION_FORCE_N == 3.0
    assert (
        acquisition_failure_reason(
            _successful_acquisition_observation(0.005)
        )
        is None
    )
    assert (
        acquisition_failure_reason(
            _successful_acquisition_observation(0.005001)
        )
        == "excessive_penetration"
    )


def test_acquisition_has_no_lift_or_hold_gate() -> None:
    observation = _successful_acquisition_observation(0.001)
    assert not hasattr(observation, "lift_m")
    assert not hasattr(observation, "hold_drop_m")
    assert acquisition_failure_reason(observation) is None


def test_retention_tolerates_two_gap_frames_but_rejects_three() -> None:
    tracker = PreReleaseContactTracker()
    tracker.observe(has_robot_contact=False, stage="translation_out")
    tracker.observe(has_robot_contact=False, stage="translation_out")
    assert not tracker.pre_release_loss
    assert tracker.maximum_gap_frames == 2
    tracker.observe(has_robot_contact=True, stage="translation_out")
    tracker.observe(has_robot_contact=False, stage="translation_back")
    tracker.observe(has_robot_contact=False, stage="translation_back")
    tracker.observe(has_robot_contact=False, stage="translation_back")
    assert tracker.pre_release_loss
    assert tracker.failure_stage == "translation_back"


def test_radial_alignment_reliability_prefers_tangential_cube_grasp() -> None:
    center = (0.15, 0.0, 0.015)
    radial = estimate_grasp_reliability(
        "cube",
        "axis_x_neg",
        center,
        (1.0, 0.0, 0.0),
    )
    tangential = estimate_grasp_reliability(
        "cube",
        "axis_x_neg",
        center,
        (0.0, 1.0, 0.0),
    )
    assert radial_alignment_bin(center, (1.0, 0.0, 0.0)) == "0.75_1.00"
    assert radial_alignment_bin(center, (0.0, 1.0, 0.0)) == "0.00_0.25"
    assert tangential.probability > radial.probability


def test_multi_object_tasks_receive_a_longer_final_settle() -> None:
    config = ExecutionConfig()
    assert config.close_squeeze_pct == 2.5
    assert config.l_block_close_squeeze_pct == 2.5
    assert _final_settle_frame_count(
        {"cube_red": "large_red", "l_block_blue": None},
        config,
    ) == 80
    assert _final_settle_frame_count(
        {"cube_red": "large_red", "cube_blue": "large_red"},
        config,
    ) == 200


def test_transport_requires_contact_until_release_and_target_alignment() -> None:
    assert (
        _transport_failure_reason(
            acquisition_failure=None,
            pre_release_loss=False,
            excessive_penetration=False,
            pre_release_xy_error_m=0.020,
        )
        is None
    )
    assert (
        _transport_failure_reason(
            acquisition_failure=None,
            pre_release_loss=True,
            excessive_penetration=False,
            pre_release_xy_error_m=0.001,
        )
        == "lost_before_release"
    )
    assert (
        _transport_failure_reason(
            acquisition_failure=None,
            pre_release_loss=False,
            excessive_penetration=False,
            pre_release_xy_error_m=0.020001,
        )
        == "pre_release_target_miss"
    )


def test_recorded_transport_contact_audit_rejects_pre_release_drop() -> None:
    records = [
        SimpleNamespace(stage="cube/close", metrics={}),
        SimpleNamespace(
            stage="cube/lift",
            metrics={"pre_release_loss": 0.0, "contact_gap_frames": 2.0},
        ),
        SimpleNamespace(
            stage="cube/carry_detour",
            metrics={"pre_release_loss": 1.0, "contact_gap_frames": 3.0},
        ),
        SimpleNamespace(stage="cube/release", metrics={}),
    ]
    audit = _recorded_transport_contact_audit(records)
    assert not audit["passed"]
    assert audit["checked_frames"] == 2
    assert audit["first_failure_stage"] == "cube/carry_detour"
    assert audit["max_contact_gap_frames"] == 3


def test_recorded_transport_contact_audit_allows_drop_during_release() -> None:
    records = [
        SimpleNamespace(
            stage="cube/lift",
            metrics={"pre_release_loss": 0.0, "contact_gap_frames": 1.0},
        ),
        SimpleNamespace(
            stage="cube/carry",
            metrics={"pre_release_loss": 0.0, "contact_gap_frames": 2.0},
        ),
        SimpleNamespace(
            stage="cube/lower",
            metrics={"pre_release_loss": 0.0, "contact_gap_frames": 2.0},
        ),
        SimpleNamespace(stage="cube/release", metrics={}),
    ]
    audit = _recorded_transport_contact_audit(records)
    assert audit == {
        "passed": True,
        "checked_frames": 3,
        "first_failure_stage": None,
        "max_contact_gap_frames": 2,
    }


def test_snapshot_materialization_restores_exact_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeData:
        qpos = np.array([9.0, 8.0])
        qvel = np.array([7.0])
        ctrl = np.array([6.0])
        geom_xpos = np.array([9.0])
        time = 5.0

    class FakeEnv:
        model = object()
        data = FakeData()

        def render_cameras(self):
            value = int(self.data.geom_xpos[0])
            frame = np.full((2, 2, 3), value, dtype=np.uint8)
            return {
                "wrist_camera": frame.copy(),
                "overhead_left_camera": frame.copy(),
                "overhead_right_camera": frame.copy(),
            }

    monkeypatch.setattr(
        recording_module.mujoco,
        "mj_forward",
        lambda model, data: data.geom_xpos.__setitem__(0, data.qpos[0]),
    )
    snapshot = StepSnapshot(
        qpos=np.array([3.0, 4.0]),
        qvel=np.array([2.0]),
        ctrl=np.array([1.0]),
        time=0.25,
        observation_state=np.arange(6, dtype=np.float32),
        action=np.arange(6, dtype=np.float32) + 1,
        eef_state=np.arange(7, dtype=np.float32),
        eef_action=np.arange(7, dtype=np.float32) + 1,
        stage="cube/carry",
        tcp_pos=[1.0, 2.0, 3.0],
        target_pos=[4.0, 5.0, 6.0],
        env_success=False,
        effective_success=False,
        metrics={"contact_gap_frames": 0.0},
        render_state={"geom_xpos": np.array([4.0])},
    )
    env = FakeEnv()
    records = materialize_step_records(env, [snapshot])
    assert len(records) == 1
    assert np.all(records[0].wrist_image == 4)
    np.testing.assert_array_equal(records[0].observation_state, snapshot.observation_state)
    np.testing.assert_array_equal(env.data.qpos, [9.0, 8.0])
    np.testing.assert_array_equal(env.data.qvel, [7.0])
    np.testing.assert_array_equal(env.data.ctrl, [6.0])
    np.testing.assert_array_equal(env.data.geom_xpos, [9.0])
    assert env.data.time == 5.0


def test_warning_only_reliability_and_timing_summary() -> None:
    met, warning = reliability_status(
        15,
        20,
        target=0.80,
        minimum_samples=20,
    )
    assert met is False
    assert warning is not None and "saved episodes remain valid" in warning
    assert reliability_status(
        16,
        20,
        target=0.80,
        minimum_samples=20,
    ) == (True, None)
    summary = summarize_timings(
        [{"planning_total": 1.0}, {"planning_total": 3.0, "offline_render": 2.0}]
    )
    assert summary["planning_total"] == {
        "count": 2,
        "sum_s": 4.0,
        "mean_s": 2.0,
        "p50_s": 2.0,
        "p95_s": pytest.approx(2.9),
        "max_s": 3.0,
    }


def test_parallel_attempt_schedule_is_disjoint_and_reproducible() -> None:
    schedules = [
        [
            attempt_schedule(
                local,
                shard_index=shard,
                num_shards=2,
                scene_task_count=3,
                base_seed=100,
            )
            for local in range(4)
        ]
        for shard in range(2)
    ]
    assert {item[0] for item in schedules[0]} == {0, 2, 4, 6}
    assert {item[0] for item in schedules[1]} == {1, 3, 5, 7}
    assert not set(schedules[0]) & set(schedules[1])
    assert split_quota(10, 3) == [4, 3, 3]


def test_merged_manifest_accumulates_reliability_and_timings() -> None:
    common = {
        "schema": "desk01.expert_collection.v1",
        "video_keys": ["wrist_camera"],
        "requested_episodes": 7,
        "successful_episodes": 7,
        "attempts": 12,
        "physics_passes": 11,
        "planning_successes": 10,
        "executed_rollouts": 10,
        "successful_dynamic_rollouts": 7,
        "prepared_executions": 10,
        "top1_successes": 6,
        "rollout_successes": 7,
        "recording_mode": "state_snapshot_offline_render",
        "recording_materializations": 7,
        "recording_materialization_failures": 0,
        "max_grasp_attempts": 2,
        "target_expert_success_rate": 0.80,
        "minimum_reliability_samples": 20,
        "sampling_mode": "initial_clearance_guided",
        "difficulty_policy": "natural",
        "requested_scene_tasks": [{"scene_id": "A", "task_index": 0}],
        "planning_work_totals": {"ik_solve_calls": 10},
    }
    manifests = [
        {**common, "success_at_2": 7, "collection_wall_time_s": 90.0},
        {
            **common,
            "success_at_2": 8,
            "successful_dynamic_rollouts": 8,
            "rollout_successes": 8,
            "collection_wall_time_s": 100.0,
        },
    ]
    merged = _aggregate_manifest(
        [Path("shard_0"), Path("shard_1")],
        manifests,
        [],
        [
            {"trial": {"timings_s": {"planning_total": 1.0}}},
            {"trial": {"timings_s": {"planning_total": 3.0}}},
        ],
    )
    assert merged["success_at_2"] == 15
    assert merged["prepared_executions"] == 20
    assert merged["reliability_target_met"] is False
    assert merged["reliability_warning"] is not None
    assert merged["planning_work_totals"]["ik_solve_calls"] == 20
    assert merged["timing_summary"]["planning_total"]["sum_s"] == 4.0
    assert merged["collection_wall_time_s"] == 100.0
    assert merged["inter_object_transition"] == "return_to_transit"


def test_incomplete_shard_is_rejected_before_merge(tmp_path: Path) -> None:
    shard = tmp_path / "shard"
    meta = shard / "meta"
    meta.mkdir(parents=True)
    (meta / "collection_manifest.json").write_text(
        json.dumps({"successful_episodes": 0, "requested_episodes": 1})
    )
    (meta / "info.json").write_text(json.dumps({"total_episodes": 0}))
    with pytest.raises(ValueError, match="incomplete shard"):
        _validate_shards([shard])


def test_grasp_fallback_replans_only_failed_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = object()
    first_plan = object()
    second_plan = object()
    environments = []

    class FakeEnv:
        closed = False

        def close(self) -> None:
            self.closed = True

    def fake_make_env(received_instance):
        assert received_instance is instance
        env = FakeEnv()
        environments.append(env)
        return env

    def fake_replan_failed_object(
        env,
        targets,
        received_plan,
        block_id,
        *,
        excluded_grasp_candidates,
    ):
        assert env is environments[1]
        assert targets == {"cube_red": "large_red"}
        assert received_plan is first_plan
        assert block_id == "cube_red"
        assert excluded_grasp_candidates == {"axis_x_pos"}
        return second_plan

    executions = iter(
        (
            SimpleNamespace(
                success=False,
                reject_reason="lost_during_transport",
                object_results=(
                    {
                        "block_id": "cube_red",
                        "grasp_candidate": "axis_x_pos",
                        "grasp_success": True,
                        "transport_success": False,
                    },
                ),
            ),
            SimpleNamespace(
                success=True,
                reject_reason=None,
                object_results=(
                    {
                        "block_id": "cube_red",
                        "grasp_candidate": "axis_y_pos",
                        "grasp_success": True,
                        "transport_success": True,
                    },
                ),
            ),
        )
    )
    monkeypatch.setattr(
        retry_module,
        "replan_failed_object",
        fake_replan_failed_object,
    )
    monkeypatch.setattr(
        retry_module,
        "execute_episode_plan",
        lambda *args, **kwargs: next(executions),
    )

    result = retry_module.execute_with_grasp_fallback(
        instance,
        {"cube_red": "large_red"},
        first_plan,
        max_grasp_attempts=2,
        env_factory=fake_make_env,
    )
    assert not result.top1_success
    assert result.success
    assert result.success_at(2)
    assert result.first_success_rank == 2
    assert result.dynamic_rollouts == 2
    assert len(environments) == 2
    assert environments[0] is not environments[1]
    assert all(env.closed for env in environments)


def test_targeted_replan_preserves_order_placements_and_other_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_placement = SimpleNamespace(block_id="first")
    second_placement = SimpleNamespace(block_id="second")
    first = SimpleNamespace(
        block_id="first",
        placement=first_placement,
        joint_path_length=4.0,
        grasp_success_probability=0.8,
    )
    failed = SimpleNamespace(
        block_id="second",
        placement=second_placement,
        joint_path_length=6.0,
        grasp_success_probability=0.5,
    )
    replacement = SimpleNamespace(
        block_id="second",
        placement=second_placement,
        joint_path_length=3.0,
        grasp_success_probability=0.9,
    )
    placements = {"first": first_placement, "second": second_placement}
    plan = EpisodePlan(
        object_plans=(first, failed),
        placement_targets=placements,
        total_joint_path_length=12.0,
        explored_order_states=3,
        placement_option_index=2,
        estimated_grasp_success_probability=0.4,
    )

    class FakeData:
        qpos = np.zeros(12)
        qvel = np.zeros(10)
        ctrl = np.zeros(6)

    env = SimpleNamespace(model=object(), data=FakeData())
    fake_arm = SimpleNamespace(
        qpos=lambda: np.zeros(6),
        grip_rad=lambda value: value,
    )
    set_placements = []
    captured = {}
    monkeypatch.setattr(planning_module, "Arm", lambda model, data: fake_arm)
    monkeypatch.setattr(
        planning_module,
        "KinematicCollisionChecker",
        lambda received_env, arm: object(),
    )
    monkeypatch.setattr(
        planning_module,
        "_set_block_pose",
        lambda received_env, placement: set_placements.append(placement),
    )
    monkeypatch.setattr(
        planning_module.mujoco,
        "mj_forward",
        lambda model, data: None,
    )
    monkeypatch.setattr(
        planning_module,
        "_transit_qpos",
        lambda arm: np.ones(6),
    )

    def fake_plan_one_object(
        received_env,
        arm,
        checker,
        block_id,
        target_box_id,
        placement,
        start_q,
        diagnostics,
        excluded,
        stats,
    ):
        captured.update(
            block_id=block_id,
            target_box_id=target_box_id,
            placement=placement,
            start_q=start_q.copy(),
            excluded=excluded,
        )
        return replacement

    monkeypatch.setattr(
        planning_module,
        "_plan_one_object",
        fake_plan_one_object,
    )
    result = planning_module.replan_failed_object(
        env,
        {"first": "large_red", "second": "small_blue"},
        plan,
        "second",
        excluded_grasp_candidates={"axis_x_pos"},
    )
    assert isinstance(result, EpisodePlan)
    assert result.object_plans[0] is first
    assert result.object_plans[1] is replacement
    assert result.placement_targets is placements
    assert result.placement_option_index == 2
    assert result.total_joint_path_length == pytest.approx(9.0)
    assert result.estimated_grasp_success_probability == pytest.approx(0.72)
    assert result.planning_metrics["fallback_replans"] == 1
    assert set_placements == [first_placement]
    assert captured["block_id"] == "second"
    assert captured["target_box_id"] == "small_blue"
    assert captured["placement"] is second_placement
    np.testing.assert_array_equal(captured["start_q"], np.ones(6))
    assert captured["excluded"] == frozenset({"axis_x_pos"})


def test_continuous_plan_preserves_reference_order_and_uses_retreat_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_placement = SimpleNamespace(block_id="first")
    second_placement = SimpleNamespace(block_id="second")
    reference = EpisodePlan(
        object_plans=(
            SimpleNamespace(block_id="first", placement=first_placement),
            SimpleNamespace(block_id="second", placement=second_placement),
        ),
        placement_targets={
            "first": first_placement,
            "second": second_placement,
        },
        total_joint_path_length=20.0,
        explored_order_states=3,
        placement_option_index=4,
    )

    class FakeData:
        qpos = np.zeros(12)
        qvel = np.zeros(10)
        ctrl = np.zeros(6)

    env = SimpleNamespace(model=object(), data=FakeData())
    fake_arm = SimpleNamespace(
        qpos=lambda: np.zeros(6),
        grip_rad=lambda value: value,
    )
    starts = []
    placed = []
    terminals = {
        "first": np.arange(6, dtype=float) + 1.0,
        "second": np.arange(6, dtype=float) + 11.0,
    }
    monkeypatch.setattr(planning_module, "Arm", lambda model, data: fake_arm)
    monkeypatch.setattr(
        planning_module,
        "KinematicCollisionChecker",
        lambda received_env, arm: object(),
    )
    monkeypatch.setattr(
        planning_module,
        "_set_block_pose",
        lambda received_env, placement: placed.append(placement),
    )
    monkeypatch.setattr(
        planning_module.mujoco,
        "mj_forward",
        lambda model, data: None,
    )

    def fake_plan_one_object(
        received_env,
        arm,
        checker,
        block_id,
        target_box_id,
        placement,
        start_q,
        diagnostics,
        excluded,
        stats,
        *,
        return_to_transit,
    ):
        starts.append((block_id, start_q.copy(), return_to_transit))
        return SimpleNamespace(
            block_id=block_id,
            placement=placement,
            waypoints=(
                SimpleNamespace(
                    qpos_rad=tuple(terminals[block_id]),
                    stage="retreat",
                ),
            ),
            joint_path_length=3.0,
            grasp_success_probability=0.9,
        )

    monkeypatch.setattr(
        planning_module,
        "_plan_one_object",
        fake_plan_one_object,
    )
    monkeypatch.setattr(
        planning_module,
        "_plan_return_home",
        lambda checker, arm, start_q: (
            SimpleNamespace(qpos_rad=tuple(np.zeros(6)), stage="return_home"),
        ),
    )

    result = planning_module.plan_continuous_episode(
        env,
        {"first": "large_red", "second": "small_blue"},
        reference,
    )
    assert isinstance(result, EpisodePlan)
    assert result.transition_mode == "continuous"
    assert [item.block_id for item in result.object_plans] == [
        "first",
        "second",
    ]
    assert result.placement_targets is reference.placement_targets
    assert result.placement_option_index == 4
    assert starts[0][0] == "first"
    assert starts[0][2] is False
    assert starts[0][1][5] == planning_module.OPEN_GRIPPER_PCT
    np.testing.assert_array_equal(starts[1][1], terminals["first"])
    assert all(not return_to_transit for _, _, return_to_transit in starts)
    assert placed == [first_placement, first_placement, second_placement]


def test_continuous_fallback_replans_failed_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plans = tuple(
        SimpleNamespace(block_id=block_id)
        for block_id in ("first", "failed", "downstream")
    )
    plan = EpisodePlan(
        object_plans=plans,
        placement_targets={},
        total_joint_path_length=10.0,
        explored_order_states=4,
        transition_mode="continuous",
    )
    expected = EpisodePlan(
        object_plans=plans,
        placement_targets={},
        total_joint_path_length=9.0,
        explored_order_states=4,
        transition_mode="continuous",
    )
    captured = {}

    def fake_replan(
        env,
        targets,
        reference_plan,
        *,
        excluded_grasp_candidates,
        start_index,
        planning_stats,
    ):
        captured.update(
            reference_plan=reference_plan,
            excluded=excluded_grasp_candidates,
            start_index=start_index,
        )
        return expected

    monkeypatch.setattr(
        planning_module,
        "_plan_continuous_with_reference",
        fake_replan,
    )
    result = planning_module.replan_failed_object(
        object(),
        {
            "first": "box",
            "failed": "box",
            "downstream": "box",
        },
        plan,
        "failed",
        excluded_grasp_candidates={"axis_x_pos"},
    )
    assert isinstance(result, EpisodePlan)
    assert result.object_plans == plans
    assert result.planning_metrics["fallback_replans"] == 1
    assert captured["reference_plan"] is plan
    assert captured["excluded"] == {"failed": {"axis_x_pos"}}
    assert captured["start_index"] == 1


def test_grasp_library_covers_both_fixed_jaw_sides() -> None:
    env = make_env(get_scene("C"))
    try:
        candidates = generate_grasp_candidates(env, "cube_yellow")
        assert len(candidates) == 4
        by_id = {candidate.candidate_id: candidate for candidate in candidates}
        np.testing.assert_allclose(
            by_id["axis_x_pos"].local_pinch_axis,
            -np.asarray(by_id["axis_x_neg"].local_pinch_axis),
        )
        np.testing.assert_allclose(
            by_id["axis_y_pos"].local_pinch_axis,
            -np.asarray(by_id["axis_y_neg"].local_pinch_axis),
        )
    finally:
        env.close()


@pytest.mark.parametrize(
    ("scene_id", "block_id", "expected"),
    (
        ("C", "cube_yellow", 36),
        ("A", "cuboid_red", 36),
        ("B", "l_block_yellow", 30),
    ),
)
def test_expanded_grasp_library_has_planned_candidate_counts(
    scene_id: str,
    block_id: str,
    expected: int,
) -> None:
    env = make_env(get_scene(scene_id))
    try:
        candidates = generate_grasp_candidates(
            env,
            block_id,
            profile="expanded_v2",
        )
        assert len(candidates) == expected
        assert all("height_" in item.candidate_id for item in candidates)
        assert all("fixed_" in item.candidate_id for item in candidates)
    finally:
        env.close()


def test_acquisition_uses_only_named_planar_jaw_geoms() -> None:
    env = make_env(get_scene("C"))
    try:
        pads = intended_pad_geoms(env.model)
        names = {
            side: {
                mujoco.mj_id2name(
                    env.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom,
                )
                for geom in geoms
            }
            for side, geoms in pads.items()
        }
        assert names["static"] == {
            "fixed_jaw_box4",
            "fixed_jaw_box5",
            "fixed_jaw_box6",
            "fixed_jaw_box7",
        }
        assert names["moving"] == {
            "moving_jaw_box2",
            "moving_jaw_box3",
        }
    finally:
        env.close()


def test_grasp_sweep_merge_combines_disjoint_shape_results(
    tmp_path,
) -> None:
    common = {
        "schema": "desk01_single_grasp_sweep_v2",
        "phase": "a",
        "seed": 11101,
        "poses_per_cell": 4,
        "candidate_profile": "production",
        "motion": {"cartesian_node_m": 0.005},
        "thresholds": {"maximum_gripper_penetration_m": 0.003},
    }
    paths = []
    for shape in ("cube", "cuboid"):
        path = tmp_path / f"{shape}.jsonl"
        path.write_text(
            json.dumps({"shape": shape}) + "\n"
            + json.dumps(
                {
                    "summary": {
                        **common,
                        "shapes": [shape],
                        "by_shape": {shape: {"initial_valid": 36}},
                    }
                }
            )
            + "\n"
        )
        paths.append(path)
    rollouts, summary = merge_results(paths)
    assert len(rollouts) == 2
    assert summary["shapes"] == ["cube", "cuboid"]
    assert set(summary["by_shape"]) == {"cube", "cuboid"}


def test_grasp_sweep_merge_reconstructs_failure_stage_counts(
    tmp_path,
) -> None:
    path = tmp_path / "cube.jsonl"
    summary = {
        "schema": "desk01_single_grasp_sweep_v2",
        "phase": "a",
        "seed": 11101,
        "poses_per_cell": 4,
        "candidate_profile": "production",
        "motion": {"cartesian_node_m": 0.005},
        "thresholds": {"maximum_gripper_penetration_m": 0.003},
        "shapes": ["cube"],
        "by_shape": {"cube": {"initial_valid": 36}},
    }
    rows = [
        {
            "shape": "cube",
            "failure_stage": "no_opposing_pad_contact",
            "candidate_attempts": [
                {"failure_stage": "no_opposing_pad_contact"},
                {"failure_stage": None},
            ],
        },
        {
            "shape": "cube",
            "failure_stage": "unreachable",
            "candidate_attempts": [],
        },
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
        + json.dumps({"summary": summary})
        + "\n"
    )

    _, merged = merge_results([path])

    metrics = merged["by_shape"]["cube"]
    assert metrics["top1_failure_stage_counts"] == {
        "no_opposing_pad_contact": 1,
        "unreachable": 1,
    }
    assert metrics["candidate_attempt_failure_stage_counts"] == {
        "no_opposing_pad_contact": 1,
    }


def test_v3_radial_calibration_uses_every_phase_b_candidate_attempt() -> None:
    base = {
        "schema": "desk01_grasp_reliability_v2",
        "source": {},
        "by_shape": {"cube": {}},
    }
    rows = [
        {
            "shape": "cube",
            "center_xy_m": [0.2, 0.0],
            "candidate_attempts": [
                {
                    "candidate_id": "candidate",
                    "candidate_geometry": {
                        "world_pinch_axis": [0.0, 1.0, 0.0],
                    },
                    "acquisition_success": True,
                    "retention_success": True,
                },
                {
                    "candidate_id": "candidate",
                    "candidate_geometry": {
                        "world_pinch_axis": [1.0, 0.0, 0.0],
                    },
                    "acquisition_success": False,
                    "retention_success": False,
                },
            ],
        }
    ]

    calibration = build_v3_calibration(base, rows)

    radial = calibration["by_shape"]["cube"][
        "candidate_radial_reliability"
    ]
    assert set(radial) == {"candidate"}
    radial = radial["candidate"]
    assert radial["0.00_0.25"] == {
        "attempts": 1,
        "acquisition_successes": 1,
        "retention_successes": 1,
    }
    assert radial["0.75_1.00"] == {
        "attempts": 1,
        "acquisition_successes": 0,
        "retention_successes": 0,
    }


def test_v3_radial_calibration_can_target_one_shape() -> None:
    base = {
        "schema": "desk01_grasp_reliability_v2",
        "source": {},
        "by_shape": {"cube": {}, "l_block": {}},
    }

    calibration = build_v3_calibration(base, [], {"l_block"})

    assert "candidate_radial_reliability" not in calibration["by_shape"]["cube"]
    assert calibration["by_shape"]["l_block"][
        "candidate_radial_reliability"
    ] == {}


def test_v3_score_prefers_reliable_radial_alignment() -> None:
    candidate = {
        "retention_posterior_mean": 0.75,
        "acquisition_posterior_mean": 0.75,
        "penetration_p95_m": 0.002,
        "mean_path_length": 1.0,
    }
    calibration = {
        "schema": "desk01_grasp_reliability_v3",
        "by_shape": {
            "cube": {
                "candidate_reliability": {"candidate": candidate},
                "candidate_reliability_by_cell": {},
                "candidate_radial_reliability": {
                    "candidate": {
                        "0.00_0.25": {
                            "attempts": 10,
                            "acquisition_successes": 9,
                            "retention_successes": 9,
                        },
                        "0.75_1.00": {
                            "attempts": 10,
                            "acquisition_successes": 2,
                            "retention_successes": 1,
                        },
                    },
                },
            }
        },
    }

    tangential = _calibrated_score(
        calibration,
        "cube",
        "right_near",
        "candidate",
        (0.2, 0.0),
        (0.0, 1.0, 0.0),
    )
    radial = _calibrated_score(
        calibration,
        "cube",
        "right_near",
        "candidate",
        (0.2, 0.0),
        (1.0, 0.0, 0.0),
    )

    assert tangential[0] > radial[0]
    assert tangential[1] > radial[1]
    assert tangential[4] == "v3_global_radial"


def test_grasp_sweep_comparison_requires_and_reports_paired_poses() -> None:
    row = {
        "shape": "cube",
        "cell": "left_near",
        "proposal_index": 3,
        "center_xy_m": [-0.1, 0.05],
        "yaw_rad": 0.25,
        "candidate_attempts": [{"candidate_id": "baseline"}],
        "acquisition_success": False,
        "retention_success": False,
        "cycle_success": False,
    }
    changed = {
        **row,
        "candidate_attempts": [{"candidate_id": "v3"}],
        "acquisition_success": True,
        "retention_success": True,
        "retention_success_at_2": True,
        "cycle_success": True,
    }

    comparison = compare_rollouts([row], [changed])["by_shape"]["cube"]

    assert comparison["baseline"]["top1_retention_successes"] == 0
    assert comparison["experiment"]["top1_retention_successes"] == 1
    assert comparison["top1_retention_transitions"] == {
        "False_to_True": 1
    }
    assert comparison["top1_candidate_changed"] == 1


def test_recorded_candidate_probe_selects_only_exact_scored_poses(
    tmp_path,
) -> None:
    path = tmp_path / "rollouts.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "shape": "l_block",
                    "cell": "center_near",
                    "proposal_index": 4,
                    "center_xy_m": [0.01, 0.12],
                    "yaw_rad": 0.5,
                    "retention_success": False,
                    "failure_stage": "unreachable",
                },
                {
                    "shape": "l_block",
                    "cell": "center_near",
                    "proposal_index": 5,
                    "center_xy_m": [0.02, 0.13],
                    "yaw_rad": 0.6,
                },
                {
                    "shape": "cube",
                    "cell": "center_near",
                    "proposal_index": 6,
                    "center_xy_m": [0.03, 0.14],
                    "yaw_rad": 0.7,
                    "retention_success": True,
                },
            )
        )
        + "\n"
    )

    assert recorded_poses(path, "l_block", "center_near") == [
        {
            "proposal_index": 4,
            "center_xy_m": [0.01, 0.12],
            "yaw_rad": 0.5,
        }
    ]
    assert recorded_poses(
        path,
        "l_block",
        "center_near",
        "unreachable",
    ) == [
        {
            "proposal_index": 4,
            "center_xy_m": [0.01, 0.12],
            "yaw_rad": 0.5,
        }
    ]
    with pytest.raises(ValueError, match="has no scored"):
        recorded_poses(
            path,
            "l_block",
            "center_near",
            "lost_on_lift",
        )


def test_single_grasp_sweep_samples_every_cell_inside_reach_ring() -> None:
    rng = np.random.default_rng(123)
    for shape in ("cube", "cuboid", "l_block"):
        attrs = {"id": "probe_block", "shape": shape}
        for x_bin, y_bin, _ in _included_cells(shape):
            for _ in range(3):
                center_xy, yaw = _sample_pose(
                    rng,
                    shape,
                    x_bin,
                    y_bin,
                )
                radius = np.linalg.norm(center_xy)
                assert BLOCK_REACH_RADIUS_M[0] <= radius
                assert radius <= BLOCK_REACH_RADIUS_M[1]
                placement = AssetPlacement(
                    "probe_block",
                    "block",
                    (*center_xy, 0.015),
                    yaw,
                )
                assert not placement_overlaps_initial_robot(
                    placement,
                    attrs,
                )


def test_grasp_sweep_excludes_only_deployment_empty_l_block_cell() -> None:
    assert EXCLUDED_CELLS_BY_SHAPE == {
        "cube": (),
        "cuboid": (),
        "l_block": ("center_near",),
    }
    assert len(_included_cells("cube")) == 9
    assert len(_included_cells("cuboid")) == 9
    assert len(_included_cells("l_block")) == 8
    with pytest.raises(RuntimeError, match="deployment-valid"):
        _sample_pose(
            np.random.default_rng(123),
            "l_block",
            1,
            0,
        )


def test_grasp_sweep_admission_scales_with_deployment_valid_cells() -> None:
    cells = [cell for _, _, cell in _included_cells("l_block")]
    metrics = {
        "initial_valid": 160,
        "top1_retention_successes": 144,
        "retention_success_at_2": 152,
        "planning_coverage": 0.95,
        "maximum_successful_penetration_m": 0.005,
        "by_cell": {
            cell: {
                "initial_valid": 20,
                "top1_retention_successes": 18,
            }
            for cell in cells
        },
    }
    report = _admission_report(
        {
            "poses_per_cell": 20,
            "cell_sampling": {
                "included_by_shape": {"l_block": cells},
            },
            "by_shape": {"l_block": metrics},
        }
    )["l_block"]

    assert report["passed"]
    assert report["expected_denominator"] == 160
    assert report["required_top1_retention_successes"] == 144
    assert report["required_retention_success_at_2"] == 152


def test_grasp_sweep_records_planned_and_realized_ik_accuracy() -> None:
    center_xy = (0.15, 0.20)
    yaw_rad = 0.3
    env = make_single_block_env("cube", center_xy, yaw_rad)
    try:
        plans, _ = _plan_pick_cycle_candidates(
            env,
            profile="production",
            cell="right_middle",
            calibration=None,
            allowed_candidate_ids=None,
            max_feasible_plans=1,
        )
    finally:
        env.close()

    rollout_env = make_single_block_env("cube", center_xy, yaw_rad)
    try:
        result = _execute_pick_cycle(
            rollout_env,
            plans[0],
            settle_frames=25,
            close_squeeze_pct=1.5,
        )
    finally:
        rollout_env.close()

    target = np.asarray(result["target_fixed_pad_position_m"])
    realized = np.asarray(result["realized_fixed_pad_position_m"])
    assert result["realized_at_grasp_position_residual_m"] == pytest.approx(
        np.linalg.norm(realized - target)
    )
    assert result["planned_at_grasp_position_residual_m"] >= 0.0
    assert -1.0 <= result["realized_at_grasp_pinch_axis_score"] <= 1.0
    assert 0.0 <= result["realized_at_grasp_approach_error_rad"] <= np.pi
    assert result["realized_at_grasp_max_joint_error_rad"] >= 0.0
    assert result["realized_at_grasp_max_ctrl_error_rad"] >= 0.0
    assert result["realized_at_grasp_max_joint_velocity_rad_s"] >= 0.0
    assert result["maximum_preclose_displacement_m"] >= 0.0


def test_fixed_pad_correction_recovers_phase_c_near_pose() -> None:
    env = make_single_block_env(
        "cube",
        (0.06494516242859702, 0.14442585968397062),
        0.007802490170763843,
    )
    try:
        _reset_and_settle(env, settle_frames=25)
        plans, _ = _plan_pick_cycle_candidates(
            env,
            profile="expanded_v2",
            cell="center_near",
            calibration=None,
            allowed_candidate_ids={
                "axis_x_offset_+0mm_height_+8mm_fixed_pos"
            },
            max_feasible_plans=None,
        )
    finally:
        env.close()

    assert len(plans) == 1


def test_grasp_geometry_prefers_long_faces_and_l_block_top_down() -> None:
    def candidate(shape: str, candidate_id: str) -> GraspCandidate:
        return GraspCandidate(
            block_id="block",
            shape=shape,
            candidate_id=candidate_id,
            local_point_m=(0.0, 0.0, 0.0),
            local_pinch_axis=(1.0, 0.0, 0.0),
            world_point_m=(0.0, 0.0, 0.0),
            world_pinch_axis=(1.0, 0.0, 0.0),
            required_opening_m=0.02,
        )

    l_block_order = (
        "vertical_high_height_+0mm_fixed_pos",
        "vertical_mid_height_+0mm_fixed_pos",
        "vertical_low_height_+0mm_fixed_pos",
        "horizontal_tip_height_+0mm_fixed_pos",
        "horizontal_mid_height_+0mm_fixed_pos",
    )
    assert [
        grasp_geometry_priority(candidate("l_block", item))
        for item in l_block_order
    ] == list(range(5))
    assert grasp_geometry_priority(
        candidate("cuboid", "short_axis_x_offset_+0mm_height_+0mm_fixed_pos")
    ) < grasp_geometry_priority(
        candidate("cuboid", "long_axis_y_offset_+0mm_height_+0mm_fixed_pos")
    )


def test_pick_fixed_pad_target_keeps_open_static_jaw_clear() -> None:
    grasp = GraspCandidate(
        block_id="block",
        shape="cube",
        candidate_id="face",
        local_point_m=(0.0, 0.0, 0.0),
        local_pinch_axis=(1.0, 0.0, 0.0),
        world_point_m=(0.2, 0.1, 0.02),
        world_pinch_axis=(0.0, 1.0, 0.0),
        required_opening_m=0.03,
    )

    target = pick_fixed_pad_target(grasp)

    assert target == pytest.approx(
        [0.2, 0.1 - 0.015 - PICK_FACE_CLEARANCE_M, 0.02]
    )


def test_exact_footprint_gap_for_rotated_assets() -> None:
    attrs = {"id": "cube_red", "shape": "cube"}
    first = AssetPlacement("first", "block", (0.0, 0.0, 0.015), 0.0)
    second = AssetPlacement("second", "block", (0.05, 0.0, 0.015), 0.0)
    assert placement_gap_m(first, attrs, second, attrs) == pytest.approx(0.02)


def test_initial_robot_exclusion_defers_boxes_to_exact_physics() -> None:
    small_box = {"id": "small_blue", "size": "small", "color": "blue"}
    near_side = AssetPlacement(
        "small_blue",
        "box",
        (0.15, 0.06, 0.0),
        0.0,
    )
    near_center = AssetPlacement(
        "small_blue",
        "box",
        (0.0, 0.14, 0.0),
        0.0,
    )
    jaw_sweep = AssetPlacement(
        "small_blue",
        "box",
        (0.0, 0.23, 0.0),
        0.0,
    )
    assert not placement_overlaps_initial_robot(near_side, small_box)
    assert not placement_overlaps_initial_robot(near_center, small_box)
    assert not placement_overlaps_initial_robot(jaw_sweep, small_box)

    cube = {"id": "cube_red", "shape": "cube", "color": "red"}
    block_in_jaw_sweep = AssetPlacement(
        "cube_red",
        "block",
        (0.0, 0.14, 0.015),
        0.0,
    )
    assert placement_overlaps_initial_robot(block_in_jaw_sweep, cube)


def test_generated_layouts_avoid_initial_robot_occupancy() -> None:
    scene = get_scene("B")
    attrs = {
        item["id"]: item for item in (*scene["boxes"], *scene["blocks"])
    }
    for seed in range(10):
        instance = instantiate_scene(scene, seed, task_index=0)
        assert all(
            BLOCK_REACH_RADIUS_M[0]
            <= np.linalg.norm(placement.center_xy)
            <= BLOCK_REACH_RADIUS_M[1]
            for placement in instance.blocks
        )
        assert all(
            not placement_overlaps_initial_robot(
                placement,
                attrs[placement.asset_id],
            )
            for placement in instance.blocks
        )


def test_full_table_sampling_can_produce_a_physics_safe_near_large_box() -> None:
    scene = get_scene("A")
    instance = instantiate_scene(scene, 2, task_index=0)
    assert instance.sampling_mode == "full_table"
    assert instance.placement("large_red").center_m[1] < 0.20
    physics = validate_instance_physics(instance, scene=scene, settle_steps=50)
    assert physics.passed, physics


def test_guided_sampling_remains_available_without_being_the_only_mode() -> None:
    scene = get_scene("A")
    guided = instantiate_scene(scene, 1, task_index=0)
    assert guided.sampling_mode == "initial_clearance_guided"
    assert guided.placement("large_red").center_m[1] > 0.28


def test_production_can_force_guided_sampling_independent_of_seed_parity() -> None:
    scene = get_scene("A")
    first = instantiate_scene(
        scene,
        2,
        task_index=0,
        sampling_mode="initial_clearance_guided",
    )
    second = instantiate_scene(
        scene,
        2,
        task_index=0,
        sampling_mode="initial_clearance_guided",
    )
    assert first == second
    assert first.sampling_mode == "initial_clearance_guided"


def test_randomized_plan_preserves_state_and_executes_successfully() -> None:
    scene = get_scene("C")
    targets = scene["tasks"][0]["targets"]
    instance = instantiate_scene(scene, 15, task_index=0)
    physics = validate_instance_physics(instance, settle_steps=50)
    assert physics.passed, physics
    env = make_env(instance)
    try:
        before = env.data.qpos.copy()
        plan = plan_episode(env, targets)
        assert isinstance(plan, EpisodePlan), plan
        np.testing.assert_allclose(env.data.qpos, before)
        assert all(
            object_plan.waypoints[-1].stage == "transit"
            for object_plan in plan.object_plans
        )
        np.testing.assert_allclose(
            plan.object_plans[-1].waypoints[-1].qpos_rad[:5],
            ROBOT_INITIAL_QPOS_RAD[:5],
        )
        assert plan.final_waypoints[-1].stage == "home_close"
        np.testing.assert_allclose(
            plan.final_waypoints[-1].qpos_rad,
            ROBOT_INITIAL_QPOS_RAD,
        )

        execution = execute_episode_plan(env, targets, plan)
        assert execution.success, execution
        assert execution.unexpected_contacts == ()
        assert execution.robot_home
        assert execution.home_qpos_error_rad <= 0.020
        assert execution.home_ctrl_error_rad <= 1e-9
        assert all(item["placed"] for item in execution.object_results)
    finally:
        env.close()


def test_joint_box_packing_keeps_alternative_orientations() -> None:
    scene = get_scene("A")
    instance = instantiate_scene(scene, 4, task_index=0)
    env = make_env(instance)
    try:
        options = plan_box_placement_options(
            env,
            scene["tasks"][0]["targets"],
            max_solutions=4,
        )
        assert not isinstance(options, PlanningFailure)
        assert len(options) == 4
        cuboid_yaws = {
            round(option["cuboid_red"].yaw_rad, 6)
            for option in options
        }
        assert len(cuboid_yaws) >= 2
    finally:
        env.close()


def test_cuboid_and_l_block_use_higher_small_box_release() -> None:
    cuboid = SimpleNamespace(shape="cuboid")
    l_block = SimpleNamespace(shape="l_block")
    cube = SimpleNamespace(shape="cube")
    small = SimpleNamespace(kind="small")
    large = SimpleNamespace(kind="large")
    assert planning_module._release_object_center_z_m(
        cuboid,
        small,
    ) == pytest.approx(0.070)
    assert planning_module._release_object_center_z_m(
        cuboid,
        large,
    ) == pytest.approx(0.060)
    assert planning_module._release_object_center_z_m(
        l_block,
        small,
    ) == pytest.approx(0.070)
    assert planning_module._release_object_center_z_m(
        l_block,
        large,
    ) == pytest.approx(0.060)
    assert planning_module._release_object_center_z_m(
        cube,
        small,
    ) == pytest.approx(0.060)


def test_l_block_small_box_uses_d1_candidate_priority() -> None:
    box = SimpleNamespace(kind="small")

    def candidate(candidate_id: str) -> GraspCandidate:
        return GraspCandidate(
            block_id="l_block_blue",
            shape="l_block",
            candidate_id=candidate_id,
            local_point_m=(0.0, 0.0, 0.0),
            local_pinch_axis=(1.0, 0.0, 0.0),
            world_point_m=(0.0, 0.0, 0.0),
            world_pinch_axis=(1.0, 0.0, 0.0),
            required_opening_m=0.02,
        )

    ordered = (
        "vertical_high_neg",
        "vertical_mid_neg",
        "horizontal_tip_neg",
        "vertical_mid_pos",
        "vertical_high_pos",
        "vertical_low_pos",
        "vertical_low_neg",
    )
    assert [
        planning_module._target_grasp_priority(candidate(item), box)
        for item in ordered
    ] == list(range(len(ordered)))
    assert planning_module._target_grasp_priority(
        candidate("vertical_low_neg"),
        SimpleNamespace(kind="large"),
    ) == grasp_geometry_priority(candidate("vertical_low_neg"))


def test_difficulty_quotas_are_balanced_and_exact() -> None:
    quotas = build_difficulty_quotas(8)
    assert quotas == {"simple": 3, "interleaved": 3, "crowded": 2}
    assert sum(quotas.values()) == 8


def test_prepare_episode_rejects_unknown_transition_mode() -> None:
    with pytest.raises(ValueError, match="unsupported transition_mode"):
        prepare_episode(
            get_scene("C"),
            0,
            15,
            transition_mode="teleport",
        )
