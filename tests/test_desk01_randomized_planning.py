"""Randomized layout, planner, and automatic expert integration tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

import tasks.desk01.expert.retry as retry_module
import tasks.desk01.planning as planning_module
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01.feasibility.merge_grasp_sweep_results import merge_results
from tasks.desk01.feasibility.probe_single_grasp_sweep import _sample_pose
from tasks.desk01.expert.collect import _recorded_transport_contact_audit
from tasks.desk01.expert.executor import (
    ExecutionConfig,
    _final_settle_frame_count,
    _transport_failure_reason,
    execute_episode_plan,
)
from tasks.desk01.grasp_quality import (
    AcquisitionObservation,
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
from tasks.desk01.pipeline import build_difficulty_quotas
from tasks.desk01.planning import (
    EpisodePlan,
    PlanningFailure,
    generate_grasp_candidates,
    plan_box_placement_options,
    plan_episode,
)
from tasks.desk01.scene import get_scene, make_env
from tasks.desk01.validation import validate_instance_physics


def _successful_acquisition_observation(
    penetration_m: float,
) -> AcquisitionObservation:
    return AcquisitionObservation(
        contact_close_succeeded=True,
        fixed_contact_valid=True,
        moving_contact_valid=True,
        fixed_force_n=0.05,
        moving_force_n=0.05,
        fixed_normal_alignment=0.8,
        moving_normal_alignment=0.8,
        maximum_penetration_m=penetration_m,
    )


def test_grasp_penetration_accepts_three_mm_but_not_more() -> None:
    assert (
        acquisition_failure_reason(
            _successful_acquisition_observation(0.003)
        )
        is None
    )
    assert (
        acquisition_failure_reason(
            _successful_acquisition_observation(0.003001)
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


def test_grasp_fallback_rebuilds_same_instance_and_excludes_failure(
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

    def fake_plan_episode(env, targets, *, excluded_grasp_candidates):
        assert env is environments[1]
        assert targets == {"cube_red": "large_red"}
        assert excluded_grasp_candidates == {"cube_red": {"axis_x_pos"}}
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
    monkeypatch.setattr(retry_module, "plan_episode", fake_plan_episode)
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


def test_single_grasp_sweep_samples_every_cell_inside_reach_ring() -> None:
    rng = np.random.default_rng(123)
    for shape in ("cube", "cuboid", "l_block"):
        for y_bin in range(3):
            for x_bin in range(3):
                for _ in range(3):
                    center_xy, _ = _sample_pose(
                        rng,
                        shape,
                        x_bin,
                        y_bin,
                    )
                    radius = np.linalg.norm(center_xy)
                    assert BLOCK_REACH_RADIUS_M[0] <= radius
                    assert radius <= BLOCK_REACH_RADIUS_M[1]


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


def test_only_cuboid_to_small_box_uses_higher_release() -> None:
    scene = get_scene("A")
    env = make_env(scene)
    try:
        cuboid = next(block for block in env.blocks if block.shape == "cuboid")
        cube = next(block for block in env.blocks if block.shape == "cube")
        small = next(box for box in env.boxes if box.kind == "small")
        large = next(box for box in env.boxes if box.kind == "large")
        assert planning_module._release_object_center_z_m(
            cuboid,
            small,
        ) == pytest.approx(0.070)
        assert planning_module._release_object_center_z_m(
            cuboid,
            large,
        ) == pytest.approx(0.060)
        assert planning_module._release_object_center_z_m(
            cube,
            small,
        ) == pytest.approx(0.060)
    finally:
        env.close()


def test_difficulty_quotas_are_balanced_and_exact() -> None:
    quotas = build_difficulty_quotas(8)
    assert quotas == {"simple": 3, "interleaved": 3, "crowded": 2}
    assert sum(quotas.values()) == 8
