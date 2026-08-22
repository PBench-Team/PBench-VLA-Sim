from __future__ import annotations

import inspect
import math
from itertools import pairwise
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.assets.toaster.model import toaster_slot_collision_geom_names
from tasks.toaster.catalog import BreadTransfer
from tasks.toaster.expert import planning, primitives, quality
from tasks.toaster.expert.models import JointWaypoint, PrimitivePlan
from tasks.toaster.strategy import strategy_for_layout


def _axis_angle(axis, angle):
    unit = np.asarray(axis, dtype=float)
    unit /= np.linalg.norm(unit)
    cross = np.array(
        [
            [0.0, -unit[2], unit[1]],
            [unit[2], 0.0, -unit[0]],
            [-unit[1], unit[0], 0.0],
        ]
    )
    return (
        np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)
    )


def test_held_transport_waypoint_bypasses_static_bread_checker():
    waypoints = [JointWaypoint("primitive_start", (0.0,) * 6)]

    planning._append_held_waypoint_for_live_tgb_validation(
        waypoints,
        stage="lift",
        qpos=np.full(6, 0.1),
        reference_target_m=np.array([0.0, 0.0, 0.2]),
        motion_axis=np.array([0.0, 0.0, 1.0]),
    )

    assert [waypoint.stage for waypoint in waypoints] == ["primitive_start", "lift"]
    assert waypoints[-1].qpos_rad == pytest.approx((0.1,) * 6)
    assert waypoints[-1].reference_target_m == pytest.approx((0.0, 0.0, 0.2))


def test_post_release_retreat_uses_actual_state_live_edge_authority():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)
    retreat = source[source.index("for retreat_index, path_q in enumerate(") :]
    retreat = retreat[: retreat.index('diagnostics["insertion_steps"]')]

    assert "_append_checked_waypoint(" not in retreat
    assert 'stage=f"retreat_{retreat_index}"' in retreat
    assert (
        "reverse_guided_path_post_release_actual_state_live_edge_preflight" in retreat
    )


def test_transport_axis_threshold_is_relaxed_without_changing_acquisition_threshold():
    assert planning.BREAD_PINCH_AXIS_SCORE_MIN == pytest.approx(0.9)
    assert planning.BREAD_TRANSPORT_PINCH_AXIS_SCORE_MIN == pytest.approx(0.70)
    assert planning.BREAD_LIFT_PINCH_AXIS_SCORE_MIN == pytest.approx(0.7)


def test_runtime_transport_executes_rejected_placement_for_evidence():
    source = inspect.getsource(primitives.execute_bread_transfer)
    assert "execute_rejected_placement=True" in source
    assert "runtime_transport_replan_failed:{replan['reason']}" in source


def test_transport_preserves_grasp_pose_then_aligns_complete_target_pose():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    assert '"world_pose_transport"' in source
    assert '"grasp_full_so3_then_target_long_and_thickness_axes"' in source
    assert source.count("_solve_held_reference_pose(") >= 1
    assert "for lift_index in range(1, lift_steps + 1)" in source
    assert '"carry_stage_target_rotations"' in source
    assert "carry_goal_source_rotation_held" not in source
    assert '"direct_joint_transport": True' in source
    assert '"intermediate_pose_constrained": False' in source
    assert '"cartesian_escape_then_direct_joint"' in source
    assert '"intermediate_pose_constrained": "cartesian_escape_only"' in source
    assert "layout_strategy.slot_to_container.transport" in source
    assert '"cartesian_escape_transport"' in source
    assert "qpos = lift_q + alpha * joint_delta" in source
    assert "_select_direct_wrist_roll_placement_q(" in source
    assert '"placement_alignment_1" if index == segments' in source
    assert "fixed_wrist_roll_rad" not in source
    assert "bread_transport_wrist_roll_lock_failed" not in source

    runtime = inspect.getsource(primitives._live_verify_bread_target_pose)
    assert "target_rotation.T" in runtime
    assert "target_q[4]" not in runtime
    assert "arm.move_ctrl" not in runtime


def test_insertion_uses_same_attachment_long_and_top_axis_solver():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    insertion = source[source.index("insertion_hover_held =") :]
    assert insertion.count("_solve_held_long_axis_pose(") == 2
    assert "attachment=attachment" in insertion
    assert "branch_reference_q=seed" in insertion
    assert "center_limit_m=GUIDED_INSERTION_CENTER_ERROR_M" in insertion
    assert "target_top_axis=target_rotation[:, 2]" in insertion
    assert "target_thickness_axis=target_rotation[:, 1]" in insertion


def test_container_descent_constrains_center_before_reaching_the_rim():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)
    descent = source[source.index("for descent_index in range") :]
    descent = descent[: descent.index("predicted_hover =")]

    assert "_solve_held_long_axis_pose(" in descent
    assert "_solve_bread_reference_pose(" not in descent
    assert "prealignment_q = seed" in descent
    assert "hover_q = seed" in descent


def test_carry_targets_stay_in_local_pose_solver_neighborhood():
    assert planning.CARRY_CARTESIAN_STEP_M == pytest.approx(0.005)
    assert planning.CARRY_AXIS_STEP_RAD == pytest.approx(math.radians(5.0))
    assert planning.GUIDED_INSERTION_CENTER_ERROR_M == pytest.approx(0.001)
    assert planning.SAFE_ORIENTATION_ALIGNMENT_CENTER_ERROR_M == pytest.approx(0.015)
    assert planning.GUIDED_INSERTION_TARGET_STEP_M == pytest.approx(0.003)
    assert planning.GUIDED_INSERTION_AXIS_ERROR_DEG == pytest.approx(10.0)
    assert planning.GUIDED_INSERTION_LONG_AXIS_ERROR_DEG == pytest.approx(5.0)
    assert planning.GUIDED_INSERTION_THICKNESS_AXIS_ERROR_DEG == pytest.approx(12.0)
    assert planning.GUIDED_INSERTION_MAXIMUM_JOINT_DISTANCE_RAD == pytest.approx(0.25)
    assert (
        planning.GUIDED_INSERTION_ALIGNMENT_MAXIMUM_JOINT_DISTANCE_RAD
        == pytest.approx(1.0)
    )
    assert planning.GUIDED_INSERTION_RELEASE_CLEARANCE_M == pytest.approx(0.019)
    assert planning.GUIDED_RELEASE_FIXED_PAD_DETACH_M == pytest.approx(0.012)
    for layout_id in range(4):
        strategy = strategy_for_layout(layout_id).container_to_slot
        assert strategy.leading_point_right_offset_m == pytest.approx(0.012)
        assert strategy.leading_point_up_offset_m == pytest.approx(0.015)


def test_guided_insertion_stops_at_first_hard_contact_boundary():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)
    assert "release_from_previous_hard_collision_free_waypoint" in source
    assert "if edge_contacts:" in source
    assert 'stage="release"' in source


def test_guided_release_detaches_fixed_pad_before_vertical_retreat():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    assert 'reference="fixed_pad"' in source
    assert "GUIDED_RELEASE_FIXED_PAD_DETACH_M * detach_axis" in source
    assert "guided_retreat_q.append(retreat_seed.copy())" in source
    assert "retreat_path_q = guided_retreat_q" in source


def test_toaster_slot_releases_from_aligned_hover_and_retreats_upward():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    assert "high_carry_gravity_drop" in source
    assert 'step.target.endswith("_container")' in source
    assert "layout_strategy.slot_to_container.release_for" in source
    assert "if toaster_slot_target or high_carry_gravity_drop" in source
    assert '"gravity_drop_from_aligned_hover"' in source
    assert "insertion_steps = (" in source
    assert '"preserve_live_closed_jaw_midpoint"' in source
    assert 'reference="jaw_midpoint"' in source
    assert "gravity_retreat_q.append(retreat_seed.copy())" in source


def test_container_source_lifts_directly_from_the_live_grasp_pose():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    assert '"policy": "direct_vertical_lift_from_live_grasp"' in source
    assert "recenter_bread_xy_in_container_before_vertical_lift" not in source


def test_toaster_source_clears_the_other_slot_bread_before_carry():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    assert planning.TOASTER_SOURCE_MINIMUM_LIFT_DELTA_Z_M == pytest.approx(0.060)
    assert 'if step.source.startswith("toaster_")' in source
    assert 'stage = f"lift_{lift_index}"' in source
    assert "math.ceil(lift_delta_z / INSERTION_CARTESIAN_STEP_M)" in source


def test_gravity_drop_uses_final_physical_placement_as_authority():
    source = inspect.getsource(primitives.execute_bread_transfer)
    planning_source = inspect.getsource(
        planning._plan_bread_transport_suffix_from_attachment
    )

    assert '== "gravity_drop_from_aligned_hover"' in source
    assert 'path["contract_enforced"] = not gravity_drop_release' in source
    assert '"post_release_physical_target_evaluation"' in source
    assert "not gravity_drop_from_hover" in planning_source


def test_gravity_release_opens_while_preserving_planned_jaw_midpoint():
    source = inspect.getsource(primitives.execute_bread_transfer)

    assert "release_start = arm.qpos()" in source
    assert "release_goal = np.asarray(waypoint.qpos_rad" in source
    assert "(target_grip - release_start[5]) / denominator" in source
    assert "alpha * release_goal[:5]" in source
    assert "end_world_pose_gate" in source


def test_toaster_to_container_drop_opens_without_lateral_arm_motion():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    assert 'opening_compensation = "fixed_arm_pose_high_carry_drop"' in source
    assert "release_q = hover_q.copy()" in source


def test_release_edge_ignores_only_inherited_active_bread_contact_when_opening():
    source = inspect.getsource(primitives._move_waypoint)
    edge_source = inspect.getsource(quality.unexpected_robot_contacts_along_edge)

    assert "ignore_initial_active_bread_contact_when_opening" in source
    assert 'waypoint.stage == "release"' in source
    assert "float(kinematic_target[5]) > float(arm.qpos()[5])" in source
    assert "separating_active_bread_contacts" in edge_source
    assert 'depth_m <= float(previous["depth_m"]) + 1e-12' in edge_source
    assert '"contact_persisted_to_edge_goal"' in edge_source


def test_placement_alignment_keeps_the_same_valid_large_face_contact_gate():
    assert quality.bread_auxiliary_large_face_contact_allowed(
        "bread_placement_alignment_1"
    )
    assert not quality.bread_auxiliary_large_face_contact_allowed(
        "bread_placement_alignment_invalid"
    )


def test_runtime_releases_at_actual_pose_when_target_guide_stops_insertion():
    source = inspect.getsource(primitives.execute_bread_transfer)
    assert "_guided_insertion_contact_boundary(" in source
    assert '"behavior": "release_at_current_actual_pose"' in source
    assert "release_q = arm.qpos()" in source
    assert "release_completed_at_guidance_boundary = True" in source
    assert "item for item in suffix.waypoints if item.stage" in source


def test_guided_insertion_trace_ends_before_release_motion():
    source = inspect.getsource(primitives.execute_bread_transfer)
    release = source[source.index('if waypoint.stage == "release"') :]

    assert "if insertion_trace_active and end_insertion is not None" in release
    assert "insertion_trace_active = False" in release
    assert 'if step.target.endswith("_container")' in source
    assert 'path["orientation_required"] = False' in source
    assert 'path.get("downward", path["success"])' in source


def test_container_placement_keeps_infeasible_orientation_diagnostic_nonfatal():
    source = inspect.getsource(planning._plan_bread_transport_suffix_from_attachment)

    assert "placement_face_infeasible and not container_target" in source
    assert 'diagnostics["placement_face_alignment_infeasible"]' in source
    assert (
        'diagnostics["placement_orientation_required"] = not container_target'
        in source
    )
def test_runtime_mechanical_stop_includes_target_printed_top_cover() -> None:
    step = BreadTransfer(
        bread="left",
        source="front_container",
        target="toaster_left_slot",
    )
    waypoint = JointWaypoint("insertion_1", (0.0,) * 6)
    plan = PrimitivePlan(
        step_index=0,
        step=step,
        waypoints=(JointWaypoint("primitive_start", (0.0,) * 6), waypoint),
        target_body="toaster_bread_left",
        target_position_m=(0.0, 0.0, 0.0),
        motion_axis=(0.0, 0.0, -1.0),
    )
    base = {
        "contact_kind": "attached_body_allowed_environment_excessive_penetration",
    }
    allowed = toaster_slot_collision_geom_names("left")
    guide = next(name for name in allowed if "bread_slot_guide" in name)
    top_cover = next(name for name in allowed if "top_cover" in name)

    assert primitives._guided_insertion_contact_boundary(
        plan,
        waypoint,
        ({**base, "other_geom": guide},),
    )
    assert primitives._guided_insertion_contact_boundary(
        plan,
        waypoint,
        ({**base, "other_geom": top_cover},),
    )
    assert not primitives._guided_insertion_contact_boundary(
        plan,
        waypoint,
        ({**base, "other_geom": "table_collision"},),
    )


def test_runtime_mechanical_stop_skips_remaining_insertion_after_release() -> None:
    source = inspect.getsource(primitives.execute_bread_transfer)

    assert "release_completed_at_guidance_boundary = True" in source
    assert 'waypoint.stage.startswith("insertion_")' in source
    assert 'or waypoint.stage == "release"' in source


def test_runtime_verifies_live_bread_only_after_reaching_hover():
    source = inspect.getsource(primitives.execute_bread_transfer)
    hover = source[source.index('if waypoint.stage == "insertion_hover":') :]
    assert "_live_verify_bread_target_pose(" in hover
    assert "_offset_held_insertion_waypoint(" not in hover
    assert "begin_insertion_trace" in hover
    assert hover.index("_live_verify_bread_target_pose(") < hover.index(
        "begin_insertion_trace"
    )


def test_release_verifies_live_world_pose_and_unloads_grip_in_three_steps():
    source = inspect.getsource(primitives.execute_bread_transfer)
    release = source[source.index('if waypoint.stage == "release"') :]
    assert "pre_release_world_pose_alignment" in release
    assert "GUIDED_RELEASE_GRIP_PCTS" in release
    assert "guided_release_grip_pct" in release
    assert primitives.GUIDED_RELEASE_GRIP_PCTS == (20.0, 40.0, 60.0)


def test_target_long_axis_has_a_valid_xy_projection():
    target = planning._target_bread_rotation(SimpleNamespace(), "front_container")
    projected = target[:2, 0]
    assert np.linalg.norm(projected) == pytest.approx(1.0)


def test_full_pose_gate_detects_roll_that_projected_long_axis_cannot_see():
    angle = math.radians(20.0)
    rotation = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ]
    )
    held = SimpleNamespace(bread_rotation=rotation)

    assert rotation[:, 0] == pytest.approx(np.array([1.0, 0.0, 0.0]))
    assert planning._held_world_pose_error_deg(held, np.eye(3)) == pytest.approx(20.0)


@pytest.mark.parametrize(
    (
        "source",
        "local_x_m",
        "local_z_m",
        "phi_deg",
        "clearance_m",
        "face_sign",
    ),
    [
        ("toaster_left_slot", 0.0, 0.025, 40.0, 0.006, 1.0),
        ("toaster_right_slot", 0.0, 0.028, 40.0, 0.002, 1.0),
        ("front_container", 0.004, 0.025, 60.0, 0.002, 1.0),
        ("rear_container", 0.004, 0.025, 60.0, 0.002261154, 1.0),
    ],
)
def test_fixed_source_candidate_mapping_is_semantic_and_local(
    source,
    local_x_m,
    local_z_m,
    phi_deg,
    clearance_m,
    face_sign,
):
    candidate = planning._bread_source_candidate(source)

    assert candidate.local_x_m == pytest.approx(local_x_m)
    assert candidate.local_z_m == pytest.approx(local_z_m)
    assert candidate.approach_phi_rad == pytest.approx(math.radians(phi_deg))
    assert candidate.requested_face_clearance_m == pytest.approx(clearance_m)
    assert candidate.fixed_pad_face_sign == pytest.approx(face_sign)


def test_toaster_sources_preclose_before_entry_without_changing_container_opening():
    assert planning._bread_source_pregrasp_gripper_pct(
        "toaster_left_slot"
    ) == pytest.approx(12.0)
    assert planning._bread_source_pregrasp_gripper_pct(
        "toaster_right_slot"
    ) == pytest.approx(12.0)
    assert planning._bread_source_pregrasp_gripper_pct(
        "front_container"
    ) == pytest.approx(planning.OPEN_GRIPPER_PCT)


def test_strict_suffix_branch_anchors_match_candidate_evidence() -> None:
    assert {
        source: anchor.candidate_id
        for source, anchor in (
            planning._BREAD_STRICT_SUFFIX_BRANCH_ANCHOR_BY_LOCATION.items()
        )
    } == {
        "toaster_left_slot": "task1_layout0_left_preclosed_12pct",
        "toaster_right_slot": "task1_layout0_right_preclosed_12pct",
        "front_container": "bdf005603ab56775",
        "rear_container": "374dd304c2633f31",
    }
    assert set(planning._BREAD_STRICT_SUFFIX_BRANCH_ANCHOR_BY_LOCATION) == set(
        planning._BREAD_SOURCE_CANDIDATE_BY_LOCATION
    )
    for anchor in planning._BREAD_STRICT_SUFFIX_BRANCH_ANCHOR_BY_LOCATION.values():
        assert len(anchor.endpoint_qpos_rad) == 6
        assert np.all(np.isfinite(anchor.endpoint_qpos_rad))


def test_fixed_source_branch_policies_are_exact() -> None:
    assert planning._BREAD_BRANCH_POLICY_BY_LOCATION == {
        "toaster_left_slot": "strict_suffix_reverse",
        "toaster_right_slot": "strict_suffix_reverse",
        "front_container": "strict_suffix_reverse",
        "rear_container": "full_path_reverse",
    }
    assert set(planning._BREAD_BRANCH_POLICY_BY_LOCATION) == set(
        planning._BREAD_SOURCE_CANDIDATE_BY_LOCATION
    )


@pytest.mark.parametrize("source", planning._BREAD_SOURCE_CANDIDATE_BY_LOCATION)
def test_far_standoff_acquisition_targets_rebuild_from_live_bread_pose(source):
    center = np.array([0.14, 0.27, 0.08])
    rotation = _axis_angle([1.0, 0.0, 0.0], math.radians(20.0))
    candidate = planning._bread_source_candidate(source)
    geometry = planning._bread_acquisition_geometry(source, center, rotation)
    targets = planning._bread_acquisition_targets(geometry)

    endpoint_local = rotation.T @ (geometry.endpoint_reference_m - center)
    assert endpoint_local == pytest.approx(
        [
            candidate.local_x_m,
            -candidate.fixed_pad_face_sign
            * (
                planning.BREAD_COLLISION_HALF_Y_M + candidate.requested_face_clearance_m
            ),
            candidate.local_z_m,
        ]
    )
    assert geometry.face_precontact_reference_m == pytest.approx(
        geometry.endpoint_reference_m
        - planning.GRASP_FACE_PRECONTACT_DISTANCE_M * geometry.face_approach_axis
    )
    assert geometry.far_standoff_reference_m == pytest.approx(
        geometry.endpoint_reference_m
        - planning.GRASP_FAR_STANDOFF_DISTANCE_M * geometry.face_approach_axis
    )
    assert np.linalg.norm(
        geometry.endpoint_reference_m - geometry.far_standoff_reference_m
    ) == pytest.approx(0.030)
    assert np.linalg.norm(
        geometry.face_precontact_reference_m - geometry.far_standoff_reference_m
    ) == pytest.approx(0.018)
    assert np.linalg.norm(
        geometry.endpoint_reference_m - geometry.face_precontact_reference_m
    ) == pytest.approx(0.012)
    assert geometry.high_reference_m[:2] == pytest.approx(
        geometry.far_standoff_reference_m[:2]
    )
    assert geometry.high_reference_m[2] == pytest.approx(
        max(
            planning.MINIMUM_CARRY_REFERENCE_Z_M,
            geometry.far_standoff_reference_m[2] + 0.045,
        )
    )

    stages = [target.stage for target in targets]
    assert stages[0] == "acquisition_high_world_down"
    frame_targets = [
        target
        for target in targets
        if target.stage.startswith("acquisition_frame_transition_")
    ]
    descent_targets = [
        target
        for target in targets
        if target.stage.startswith("acquisition_standoff_descend_")
    ]
    strict_onset_targets = [
        target for target in targets if target.stage == "acquisition_strict_onset"
    ]
    face_advance_targets = [
        target
        for target in targets
        if target.stage.startswith("acquisition_face_advance_")
    ]
    assert stages[-3:] == ["grasp_entry_1", "grasp_entry_2", "grasp_entry"]
    assert all(not target.active_bread_contact for target in targets[:-3])
    assert all(target.active_bread_contact for target in targets[-3:])
    strict_onset_target = strict_onset_targets[0]
    strict_onset_index = targets.index(strict_onset_target)
    assert all(
        target.relaxed_constraints and not target.active_bread_contact
        for target in targets[:strict_onset_index]
    )
    assert all(
        not target.relaxed_constraints for target in targets[strict_onset_index:]
    )
    assert strict_onset_target.active_bread_contact is False
    assert strict_onset_target.pad_axis_edge_required is False
    assert all(
        not target.pad_axis_edge_required
        for target in targets[: strict_onset_index + 1]
    )
    assert all(
        target.pad_axis_edge_required
        for target in [*face_advance_targets, *targets[-3:]]
    )

    frame_axes = [targets[0].approach_axis] + [
        target.approach_axis for target in frame_targets
    ]
    for first, second in pairwise(frame_axes):
        angle = math.acos(np.clip(float(np.dot(first, second)), -1.0, 1.0))
        assert angle <= planning.GRASP_FRAME_TRANSITION_STEP_RAD + 1e-12
    assert frame_targets[-1].approach_axis == pytest.approx(geometry.face_approach_axis)

    previous = geometry.high_reference_m
    for target in descent_targets:
        delta = target.reference_m - previous
        assert delta[:2] == pytest.approx([0.0, 0.0])
        assert -planning.GRASP_DESCENT_CARTESIAN_STEP_M - 1e-12 <= delta[2] < 0.0
        previous = target.reference_m
    assert planning.GRASP_DESCENT_CARTESIAN_STEP_M == pytest.approx(0.004)
    assert descent_targets[-1].reference_m == pytest.approx(
        geometry.far_standoff_reference_m
    )

    assert strict_onset_target.reference_m == pytest.approx(
        geometry.far_standoff_reference_m
    )
    previous = geometry.far_standoff_reference_m
    for target in face_advance_targets:
        delta = target.reference_m - previous
        assert (
            0.0
            < np.linalg.norm(delta)
            <= (planning.GRASP_FACE_ADVANCE_CARTESIAN_STEP_M + 1e-12)
        )
        assert delta / np.linalg.norm(delta) == pytest.approx(
            geometry.face_approach_axis
        )
        previous = target.reference_m
    assert face_advance_targets[-1].reference_m == pytest.approx(
        geometry.face_precontact_reference_m
    )

    previous = geometry.face_precontact_reference_m
    for target in targets[-3:]:
        assert target.reference_m - previous == pytest.approx(
            planning.GRASP_ENTRY_CARTESIAN_STEP_M * geometry.face_approach_axis
        )
        previous = target.reference_m
    assert targets[-1].reference_m == pytest.approx(geometry.endpoint_reference_m)


def test_acquisition_pad_axis_gate_samples_at_live_edge_resolution_and_restores(
    monkeypatch,
):
    initial_qpos = np.linspace(0.1, 0.8, 8)
    initial_qvel = np.linspace(-0.2, 0.2, 8)
    initial_ctrl = np.linspace(0.3, 0.8, 6)
    data = SimpleNamespace(
        qpos=initial_qpos.copy(),
        qvel=initial_qvel.copy(),
        ctrl=initial_ctrl.copy(),
        xmat=np.eye(3).reshape(1, 9),
    )
    samples: list[float] = []

    def pad_axis():
        samples.append(float(data.qpos[0]))
        return np.array([0.0, -1.0, 0.0])

    arm = SimpleNamespace(
        m=object(),
        d=data,
        qadr=np.arange(6),
        pad_axis=pad_axis,
    )
    monkeypatch.setattr(planning.mujoco, "mj_forward", lambda *_args: None)
    monkeypatch.setattr(
        planning,
        "bread_thickness_axis",
        lambda actual_arm, body_name: (
            np.asarray(actual_arm.d.xmat[0], dtype=float).reshape(3, 3)[:, 1]
            if body_name == "toaster_bread_left"
            else pytest.fail("unexpected bread body")
        ),
    )

    planning._require_bread_acquisition_pad_axis_along_edge(
        arm,
        np.zeros(6),
        np.array([0.025, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "toaster_bread_left",
        stage="grasp_entry",
    )

    assert samples[0] == pytest.approx(0.0)
    assert samples[-1] == pytest.approx(0.025)
    assert np.max(np.diff(samples)) <= (
        planning.LIVE_EDGE_MAXIMUM_JOINT_STEP_RAD + 1e-12
    )
    assert data.qpos == pytest.approx(initial_qpos)
    assert data.qvel == pytest.approx(initial_qvel)
    assert data.ctrl == pytest.approx(initial_ctrl)


def test_acquisition_pad_axis_gate_detects_mid_edge_failure_and_restores(
    monkeypatch,
):
    initial_qpos = np.linspace(0.1, 0.8, 8)
    initial_qvel = np.linspace(-0.2, 0.2, 8)
    initial_ctrl = np.linspace(0.3, 0.8, 6)
    data = SimpleNamespace(
        qpos=initial_qpos.copy(),
        qvel=initial_qvel.copy(),
        ctrl=initial_ctrl.copy(),
        xmat=np.eye(3).reshape(1, 9),
    )

    def pad_axis():
        return np.array([0.0, -1.0, 0.0])

    arm = SimpleNamespace(
        m=object(),
        d=data,
        qadr=np.arange(6),
        pad_axis=pad_axis,
    )

    def forward(_model, actual_data):
        rotation = np.eye(3)
        if 0.005 <= actual_data.qpos[0] <= 0.015:
            rotation[:, 1] = np.array([0.0, 0.8, 0.6])
            rotation[:, 2] = np.array([0.0, -0.6, 0.8])
        actual_data.xmat[0] = rotation.reshape(9)

    monkeypatch.setattr(planning.mujoco, "mj_forward", forward)
    monkeypatch.setattr(
        planning,
        "bread_thickness_axis",
        lambda actual_arm, body_name: (
            np.asarray(actual_arm.d.xmat[0], dtype=float).reshape(3, 3)[:, 1]
            if body_name == "toaster_bread_right"
            else pytest.fail("unexpected bread body")
        ),
    )

    with pytest.raises(planning.PlanningError) as raised:
        planning._require_bread_acquisition_pad_axis_along_edge(
            arm,
            np.zeros(6),
            np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "toaster_bread_right",
            stage="grasp_entry_2",
        )

    assert raised.value.reason == "bread_acquisition_pad_axis_misaligned"
    assert raised.value.details == {
        "stage": "grasp_entry_2",
        "alpha": pytest.approx(0.5),
        "value": pytest.approx(0.8),
        "threshold": planning.MINIMUM_PAD_AXIS_ALIGNMENT,
    }
    assert data.qpos == pytest.approx(initial_qpos)
    assert data.qvel == pytest.approx(initial_qvel)
    assert data.ctrl == pytest.approx(initial_ctrl)


def test_acquisition_pad_axis_gate_covers_face_advance_and_entry_edges(monkeypatch):
    calls: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    def fake_gate(_arm, start_q, goal_q, bread_body_name, *, stage):
        calls.append(
            (
                stage,
                np.asarray(start_q, dtype=float),
                np.asarray(goal_q, dtype=float),
                bread_body_name,
            )
        )

    monkeypatch.setattr(
        planning,
        "_require_bread_acquisition_pad_axis_along_edge",
        fake_gate,
    )
    q_c = np.zeros(6)
    q_entry_1 = np.full(6, 0.01)
    q_entry_2 = np.full(6, 0.02)
    q_final = np.full(6, 0.03)

    planning._require_bread_acquisition_pad_axis_edges(
        object(),
        "toaster_bread_left",
        (
            ("acquisition_face_advance_1", q_c - 0.01, q_c),
            ("grasp_entry_1", q_c, q_entry_1),
            ("grasp_entry_2", q_entry_1, q_entry_2),
            ("grasp_entry", q_entry_2, q_final),
        ),
    )

    assert [stage for stage, _start, _goal, _body in calls] == [
        "acquisition_face_advance_1",
        "grasp_entry_1",
        "grasp_entry_2",
        "grasp_entry",
    ]
    assert calls[0][1] == pytest.approx(q_c - 0.01)
    assert calls[0][2] == pytest.approx(q_c)
    assert calls[1][1] == pytest.approx(q_c)
    assert calls[1][2] == pytest.approx(q_entry_1)
    assert calls[2][1] == pytest.approx(q_entry_1)
    assert calls[2][2] == pytest.approx(q_entry_2)
    assert calls[3][1] == pytest.approx(q_entry_2)
    assert calls[3][2] == pytest.approx(q_final)
    assert all(body == "toaster_bread_left" for _stage, _start, _goal, body in calls)


@pytest.mark.parametrize("surface_valid", [False, True])
def test_planning_exact_pad_pair_cannot_bypass_active_bread_surface_gate(
    monkeypatch,
    surface_valid,
):
    contact = SimpleNamespace(geom1=0, geom2=1, dist=-0.001)
    checker = object.__new__(planning.KinematicCollisionChecker)
    checker.model = SimpleNamespace(geom_bodyid=np.array([1, 2]))
    checker.data = SimpleNamespace(
        qpos=np.zeros(6),
        qvel=np.zeros(6),
        ctrl=np.zeros(6),
        contact=[contact],
    )
    checker.arm = SimpleNamespace(qadr=np.arange(6))
    checker.robot_bodies = {1}
    checker.mechanism_contact_geoms = {0}
    checker._body_name = MethodType(lambda _self, _body: "bread", checker)
    monkeypatch.setattr(planning.mujoco, "mj_forward", lambda *_args: None)
    monkeypatch.setattr(
        planning.mujoco,
        "mj_id2name",
        lambda _model, _kind, geom: {0: "fixed_pad", 1: "bread"}[geom],
    )
    monkeypatch.setattr(
        planning,
        "auxiliary_gripper_bread_contact_geoms",
        lambda _model: frozenset({0}),
    )
    observation = SimpleNamespace(
        valid=surface_valid,
        to_dict=lambda: {"bread_large_face_valid": surface_valid},
    )
    classifier_kwargs = {}

    def classify(*_args, **kwargs):
        classifier_kwargs.update(kwargs)
        return observation

    monkeypatch.setattr(
        planning,
        "classify_active_bread_surface_contact",
        classify,
    )

    rows = checker.contacts(
        np.zeros(6),
        allowed_contact_pairs={(0, 1)},
        stage="grasp_entry",
        active_bread_target="left",
    )

    assert bool(rows) is (not surface_valid)
    assert classifier_kwargs["require_normal_alignment"] is False
    if rows:
        assert rows[0]["bread_large_face_valid"] is False


def test_source_attachment_freeze_roundtrips_all_measured_references():
    rotation_world_gripper = _axis_angle([1.0, 2.0, -1.0], 0.7)
    rotation_world_bread = _axis_angle([-2.0, 1.0, 3.0], -0.45)
    site_position = np.array([0.18, 0.27, 0.31])
    bread_position = np.array([-0.09, 0.22, 0.16])
    fixed_pad_position = np.array([0.16, 0.25, 0.29])
    pad_axis = rotation_world_gripper @ np.array([0.0, 1.0, 0.0])
    approach_axis = rotation_world_gripper @ np.array([0.0, 0.0, -1.0])

    attachment = planning._freeze_bread_attachment(
        bread_position_m=bread_position,
        bread_rotation=rotation_world_bread,
        site_gripper_position_m=site_position,
        site_gripper_rotation=rotation_world_gripper,
        fixed_pad_position_m=fixed_pad_position,
        pad_axis_world=pad_axis,
        approach_axis_world=approach_axis,
    )
    held = planning._held_pose_from_site_pose(
        attachment,
        site_gripper_position_m=site_position,
        site_gripper_rotation=rotation_world_gripper,
    )

    assert held.bread_position_m == pytest.approx(bread_position)
    assert held.bread_rotation == pytest.approx(rotation_world_bread)
    assert held.fixed_reference_position_m == pytest.approx(fixed_pad_position)
    assert held.pinch_axis == pytest.approx(pad_axis)
    assert held.approach_axis == pytest.approx(approach_axis)
    assert attachment.rotation_gripper_bread == pytest.approx(
        rotation_world_gripper.T @ rotation_world_bread
    )
    assert attachment.bread_from_site_gripper_m == pytest.approx(
        rotation_world_gripper.T @ (bread_position - site_position)
    )


def test_arbitrary_target_bread_pose_reconstructs_tcp_and_translation():
    attachment = planning._freeze_bread_attachment(
        bread_position_m=np.array([0.12, -0.08, 0.24]),
        bread_rotation=_axis_angle([0.0, 0.0, 1.0], 0.4),
        site_gripper_position_m=np.array([0.15, -0.04, 0.28]),
        site_gripper_rotation=_axis_angle([1.0, 0.0, 0.0], -0.3),
        fixed_pad_position_m=np.array([0.14, -0.05, 0.25]),
        pad_axis_world=np.array([0.0, 1.0, 0.0]),
        approach_axis_world=np.array([0.0, 0.0, -1.0]),
    )
    target_position = np.array([-0.11, 0.33, 0.19])
    target_rotation = _axis_angle([1.0, -1.0, 2.0], 1.1)

    held = planning._held_pose_for_bread_target(
        attachment,
        bread_position_m=target_position,
        bread_rotation=target_rotation,
    )

    assert held.bread_position_m == pytest.approx(target_position)
    assert held.bread_rotation == pytest.approx(target_rotation)
    assert held.site_gripper_rotation @ attachment.rotation_gripper_bread == (
        pytest.approx(target_rotation)
    )
    assert (
        held.site_gripper_position_m
        + held.site_gripper_rotation @ attachment.bread_from_site_gripper_m
    ) == pytest.approx(target_position)
    assert held.fixed_reference_position_m == pytest.approx(
        held.site_gripper_position_m
        + held.site_gripper_rotation @ attachment.fixed_pad_from_site_gripper_m
    )


def test_measurement_uses_tcp_frame_and_fixed_box4_center_once(monkeypatch):
    rotation_world_gripper = _axis_angle([0.0, 0.0, 1.0], 0.5)
    rotation_world_bread = _axis_angle([1.0, 0.0, 0.0], -0.2)
    names = {
        (planning.mujoco.mjtObj.mjOBJ_BODY, "toaster_bread_left"): 2,
        (planning.mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_box4"): 3,
    }
    monkeypatch.setattr(
        planning.mujoco,
        "mj_name2id",
        lambda _model, kind, name: names.get((kind, name), -1),
    )
    site_position = np.array([0.2, 0.1, 0.3])
    fixed_pad_position = np.array([0.19, 0.08, 0.27])
    bread_position = np.array([0.16, 0.12, 0.21])
    data = SimpleNamespace(
        site_xmat=np.array([rotation_world_gripper.ravel()]),
        site_xpos=np.array([site_position]),
        xpos=np.vstack((np.zeros((2, 3)), bread_position)),
        xmat=np.vstack((np.zeros((2, 9)), rotation_world_bread.ravel())),
        geom_xpos=np.vstack((np.zeros((3, 3)), fixed_pad_position)),
    )
    arm = SimpleNamespace(
        m=object(),
        d=data,
        tcp=0,
        pad_axis=lambda: rotation_world_gripper @ np.array([0.0, 1.0, 0.0]),
        approach_axis_local=lambda: np.array([0.0, 0.0, -1.0]),
    )

    attachment = planning._measure_bread_attachment(arm, "toaster_bread_left")

    assert attachment.fixed_pad_from_site_gripper_m == pytest.approx(
        rotation_world_gripper.T @ (fixed_pad_position - site_position)
    )
    reconstructed = planning._held_pose_from_site_pose(
        attachment,
        site_gripper_position_m=site_position,
        site_gripper_rotation=rotation_world_gripper,
    )
    assert reconstructed.fixed_reference_position_m == pytest.approx(fixed_pad_position)
    assert reconstructed.bread_position_m == pytest.approx(bread_position)


def test_attachment_is_measured_at_exact_final_grasp_q_and_restores_state(
    monkeypatch,
):
    names = {
        (planning.mujoco.mjtObj.mjOBJ_BODY, "toaster_bread_left"): 2,
        (planning.mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_box4"): 3,
    }
    monkeypatch.setattr(
        planning.mujoco,
        "mj_name2id",
        lambda _model, kind, name: names.get((kind, name), -1),
    )
    forwarded_qpos = []
    monkeypatch.setattr(
        planning.mujoco,
        "mj_forward",
        lambda _model, data: forwarded_qpos.append(data.qpos.copy()),
    )
    initial_qpos = np.linspace(-0.4, 0.4, 10)
    data = SimpleNamespace(
        qpos=initial_qpos.copy(),
        qvel=np.linspace(-0.2, 0.2, 9),
        ctrl=np.linspace(-0.1, 0.1, 6),
        site_xmat=np.array([np.eye(3).ravel()]),
        site_xpos=np.array([[0.2, 0.1, 0.3]]),
        xpos=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.16, 0.12, 0.21]]),
        xmat=np.array([np.eye(3).ravel(), np.eye(3).ravel(), np.eye(3).ravel()]),
        geom_xpos=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.19, 0.08, 0.27],
            ]
        ),
    )
    arm = SimpleNamespace(
        m=object(),
        d=data,
        qadr=np.arange(6),
        tcp=0,
        pad_axis=lambda: np.array([0.0, 1.0, 0.0]),
        approach_axis_local=lambda: np.array([0.0, 0.0, -1.0]),
    )
    final_grasp_q = np.array([0.6, -0.5, 0.4, -0.3, 0.2, -0.1])

    _, held, diagnostics = planning._measure_bread_attachment_at_q(
        arm,
        "toaster_bread_left",
        final_grasp_q,
    )

    assert forwarded_qpos[0][:6] == pytest.approx(final_grasp_q)
    assert data.qpos == pytest.approx(initial_qpos)
    assert held.bread_position_m == pytest.approx([0.16, 0.12, 0.21])
    assert diagnostics["bread_position_residual_m"] == pytest.approx(0.0)
    assert diagnostics["fixed_reference_residual_m"] == pytest.approx(0.0)
    assert diagnostics["pinch_axis_score"] == pytest.approx(1.0)


@pytest.mark.parametrize("location", ["toaster_left_slot", "front_container"])
def test_target_bread_rotation_is_proper_and_matches_insertion_axes(location):
    env = SimpleNamespace(scene=SimpleNamespace(toaster_yaw_rad=0.37))
    rotation = planning._target_bread_rotation(env, location)
    thickness, _ = planning._target_bread_axes(env, location)

    assert rotation.T @ rotation == pytest.approx(np.eye(3), abs=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert rotation[:, 1] == pytest.approx(thickness)
    assert rotation[:, 2] == pytest.approx([0.0, 0.0, 1.0])


def test_rotation_slerp_preserves_so3_and_endpoints():
    start = _axis_angle([1.0, 0.0, 0.0], -0.6)
    goal = _axis_angle([0.0, 1.0, 1.0], 1.2)

    assert planning._interpolate_rotation(start, goal, 0.0) == pytest.approx(start)
    assert planning._interpolate_rotation(start, goal, 1.0) == pytest.approx(goal)
    midpoint = planning._interpolate_rotation(start, goal, 0.5)
    assert midpoint.T @ midpoint == pytest.approx(np.eye(3), abs=1e-9)
    assert np.linalg.det(midpoint) == pytest.approx(1.0)


def test_target_reference_reuses_source_attachment_without_double_clearance():
    face_offset = planning.BREAD_COLLISION_HALF_Y_M + 0.001
    source_fixed_reference = np.array([0.0, -face_offset, 0.015])
    attachment = planning._freeze_bread_attachment(
        bread_position_m=np.zeros(3),
        bread_rotation=np.eye(3),
        site_gripper_position_m=np.array([0.03, -0.02, 0.04]),
        site_gripper_rotation=np.eye(3),
        fixed_pad_position_m=source_fixed_reference,
        pad_axis_world=np.array([0.0, 1.0, 0.0]),
        approach_axis_world=np.array([0.0, 0.0, -1.0]),
    )
    target_position = np.array([0.14, 0.31, 0.09])
    target_rotation = _axis_angle([0.0, 0.0, 1.0], 0.7)

    held = planning._held_pose_for_bread_target(
        attachment,
        bread_position_m=target_position,
        bread_rotation=target_rotation,
    )

    assert held.fixed_reference_position_m == pytest.approx(
        target_position + target_rotation @ source_fixed_reference
    )
    target_local_offset = target_rotation.T @ (
        held.fixed_reference_position_m - target_position
    )
    assert target_local_offset[1] == pytest.approx(-face_offset)
    assert target_local_offset[1] != pytest.approx(-2.0 * face_offset)


def test_target_held_axes_preserve_source_local_axis_offsets():
    source_bread_rotation = _axis_angle([1.0, 0.0, 0.0], 0.35)
    source_gripper_rotation = _axis_angle([0.0, 0.0, 1.0], -0.2)
    source_pinch = (
        source_bread_rotation
        @ _axis_angle([0.0, 0.0, 1.0], 0.18)
        @ np.array([0.0, 1.0, 0.0])
    )
    source_approach = (
        source_bread_rotation
        @ _axis_angle([0.0, 1.0, 0.0], -0.22)
        @ np.array([0.0, 0.0, -1.0])
    )
    attachment = planning._freeze_bread_attachment(
        bread_position_m=np.array([0.1, 0.2, 0.3]),
        bread_rotation=source_bread_rotation,
        site_gripper_position_m=np.array([0.12, 0.18, 0.34]),
        site_gripper_rotation=source_gripper_rotation,
        fixed_pad_position_m=np.array([0.11, 0.19, 0.31]),
        pad_axis_world=source_pinch,
        approach_axis_world=source_approach,
    )
    target_rotation = _axis_angle([0.0, 0.0, 1.0], 1.1)

    held = planning._held_pose_for_bread_target(
        attachment,
        bread_position_m=np.array([-0.1, 0.3, 0.2]),
        bread_rotation=target_rotation,
    )

    source_local_pinch = source_bread_rotation.T @ source_pinch
    source_local_approach = source_bread_rotation.T @ source_approach
    assert held.bread_rotation == pytest.approx(target_rotation)
    assert held.pinch_axis == pytest.approx(target_rotation @ source_local_pinch)
    assert held.approach_axis == pytest.approx(target_rotation @ source_local_approach)


def test_carry_interpolates_bread_origin_and_gripper_so3_with_exact_endpoints():
    attachment = planning._freeze_bread_attachment(
        bread_position_m=np.array([0.1, 0.2, 0.3]),
        bread_rotation=_axis_angle([1.0, 0.0, 0.0], 0.2),
        site_gripper_position_m=np.array([0.12, 0.17, 0.35]),
        site_gripper_rotation=_axis_angle([0.0, 1.0, 0.0], -0.4),
        fixed_pad_position_m=np.array([0.11, 0.18, 0.31]),
        pad_axis_world=np.array([0.0, 1.0, 0.0]),
        approach_axis_world=np.array([0.0, 0.0, -1.0]),
    )
    start = planning._held_pose_for_bread_target(
        attachment,
        bread_position_m=np.array([0.1, 0.2, 0.25]),
        bread_rotation=_axis_angle([1.0, 0.0, 0.0], 0.2),
    )
    goal = planning._held_pose_for_bread_target(
        attachment,
        bread_position_m=np.array([-0.2, 0.4, 0.3]),
        bread_rotation=_axis_angle([0.0, 0.0, 1.0], 1.0),
    )

    at_start = planning._interpolate_held_pose(attachment, start, goal, 0.0)
    midpoint = planning._interpolate_held_pose(attachment, start, goal, 0.5)
    at_goal = planning._interpolate_held_pose(attachment, start, goal, 1.0)

    assert at_start.bread_position_m == pytest.approx(start.bread_position_m)
    assert at_start.site_gripper_rotation == pytest.approx(start.site_gripper_rotation)
    assert at_goal.bread_position_m == pytest.approx(goal.bread_position_m)
    assert at_goal.site_gripper_rotation == pytest.approx(goal.site_gripper_rotation)
    assert midpoint.bread_position_m == pytest.approx(
        0.5 * (start.bread_position_m + goal.bread_position_m)
    )
    assert midpoint.site_gripper_rotation.T @ midpoint.site_gripper_rotation == (
        pytest.approx(np.eye(3), abs=1e-9)
    )
    assert np.linalg.det(midpoint.site_gripper_rotation) == pytest.approx(1.0)
    assert midpoint.bread_rotation == pytest.approx(
        midpoint.site_gripper_rotation @ attachment.rotation_gripper_bread
    )


def test_fixed_target_rotation_makes_insertion_reference_translate_only_in_z():
    attachment = planning._freeze_bread_attachment(
        bread_position_m=np.zeros(3),
        bread_rotation=np.eye(3),
        site_gripper_position_m=np.array([0.02, -0.03, 0.04]),
        site_gripper_rotation=_axis_angle([1.0, 0.0, 0.0], 0.3),
        fixed_pad_position_m=np.array([-0.01, -0.02, 0.01]),
        pad_axis_world=np.array([0.0, 1.0, 0.0]),
        approach_axis_world=np.array([0.0, 0.0, -1.0]),
    )
    target_position = np.array([0.15, 0.25, 0.08])
    target_rotation = _axis_angle([0.0, 0.0, 1.0], 0.6)
    positions = [
        target_position + np.array([0.0, 0.0, z])
        for z in np.linspace(planning.INSERTION_CLEARANCE_M, 0.0, 11)
    ]
    held = [
        planning._held_pose_for_bread_target(
            attachment,
            bread_position_m=position,
            bread_rotation=target_rotation,
        )
        for position in positions
    ]

    deltas = np.diff(
        np.asarray([item.fixed_reference_position_m for item in held]),
        axis=0,
    )
    assert deltas[:, :2] == pytest.approx(np.zeros((10, 2)), abs=1e-12)
    assert deltas[:, 2] == pytest.approx(
        np.full(10, -planning.INSERTION_CLEARANCE_M / 10.0)
    )
    for item in held:
        assert item.bread_rotation == pytest.approx(target_rotation)


def test_runtime_suffix_freezes_measured_q_and_live_grip_control(monkeypatch):
    measured_q = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.07])
    live_grip_ctrl = 0.11
    env = SimpleNamespace(
        model=object(),
        data=SimpleNamespace(ctrl=np.array([0.0] * 5 + [live_grip_ctrl])),
    )
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    calls: dict[str, object] = {}

    class FakeArm:
        def __init__(self, _model, _data):
            self.aids = np.arange(6)
            self.qadr = np.arange(6)
            self.lo = np.array([-1.0] * 5 + [0.0])
            self.hi = np.array([1.0] * 6)

        def qpos(self):
            return measured_q.copy()

    class FakeChecker:
        def __init__(self, _env, _arm):
            return

        def contacts(
            self,
            qpos,
            *,
            allowed_contact_pairs,
            stage,
            active_bread_target,
        ):
            calls["contact_q"] = np.asarray(qpos).copy()
            calls["allowed"] = allowed_contact_pairs
            calls["contact_stage"] = stage
            calls["active_bread_target"] = active_bread_target
            return ()

    held = SimpleNamespace(bread_rotation=np.eye(3))
    attachment = object()
    monkeypatch.setattr(planning, "Arm", FakeArm)
    monkeypatch.setattr(planning, "KinematicCollisionChecker", FakeChecker)
    monkeypatch.setattr(
        planning,
        "bread_contact_allowlist",
        lambda *_args, **_kwargs: frozenset({(1, 2)}),
    )

    def fake_measure(_arm, body_name, qpos):
        calls["measure"] = (body_name, np.asarray(qpos).copy())
        return attachment, held, {"bread_position_residual_m": 0.0}

    monkeypatch.setattr(planning, "_measure_bread_attachment_at_q", fake_measure)

    def fake_core(
        _env,
        _arm,
        _checker,
        actual_step,
        step_index,
        start_q,
        actual_attachment,
        actual_held,
        source_pinch,
        measured_grip_pct,
        _roundtrip,
        _stats,
        **_kwargs,
    ):
        calls["core"] = {
            "step": actual_step,
            "step_index": step_index,
            "start_q": np.asarray(start_q).copy(),
            "attachment": actual_attachment,
            "held": actual_held,
            "source_pinch": np.asarray(source_pinch).copy(),
            "measured_grip_pct": measured_grip_pct,
        }
        return PrimitivePlan(
            step_index=step_index,
            step=actual_step,
            waypoints=(JointWaypoint("primitive_start", tuple(start_q)),),
            target_body="toaster_bread_left",
            target_position_m=(0.0, 0.0, 0.0),
            motion_axis=(0.0, 0.0, -1.0),
            diagnostics={},
        )

    monkeypatch.setattr(
        planning,
        "_plan_bread_transport_suffix_from_attachment",
        fake_core,
    )
    monkeypatch.setattr(
        planning,
        "_validate_live_bread_transport_edges",
        lambda *_args, **_kwargs: calls.setdefault("validated", True),
    )

    plan = planning.plan_bread_transport_suffix(
        env,
        step,
        1,
        measured_q,
        held_grip_rad=live_grip_ctrl,
    )

    assert calls["contact_q"] == pytest.approx(measured_q)
    assert calls["allowed"] == frozenset({(1, 2)})
    assert calls["contact_stage"] == "grasp_close"
    assert calls["active_bread_target"] == "left"
    assert calls["measure"][0] == "toaster_bread_left"
    assert calls["measure"][1] == pytest.approx(measured_q)
    assert calls["core"]["start_q"] == pytest.approx(measured_q)
    assert calls["core"]["attachment"] is attachment
    assert calls["core"]["held"] is held
    assert calls["core"]["measured_grip_pct"] == pytest.approx(7.0)
    assert calls["validated"] is True
    assert plan.diagnostics["held_grip_command_rad"] == pytest.approx(live_grip_ctrl)
    assert plan.diagnostics["planning_metrics"]["live_attachment_propagated"] is True


def test_predicted_insertion_orientation_is_a_static_three_axis_hard_gate():
    target = np.eye(3)
    accepted = planning._require_insertion_orientation(
        _axis_angle([0.0, 0.0, 1.0], math.radians(9.0)),
        target,
        stage="insertion_1",
    )

    assert accepted["orientation_constrained"] is True
    with pytest.raises(planning.PlanningError) as raised:
        planning._require_insertion_orientation(
            _axis_angle([0.0, 0.0, 1.0], math.radians(11.0)),
            target,
            stage="insertion_1",
        )
    assert raised.value.reason == ("predicted_bread_insertion_orientation_failed")
    assert raised.value.details["stage"] == "insertion_1"
    assert raised.value.details["maximum_axis_error_deg"] == pytest.approx(11.0)

    guided = planning._require_insertion_orientation(
        _axis_angle([1.0, 0.0, 0.0], math.radians(9.0)),
        target,
        stage="insertion_1",
        max_axis_error_deg=planning.GUIDED_INSERTION_AXIS_ERROR_DEG,
    )
    assert guided["orientation_constrained"] is True
    assert guided["axis_error_limit_deg"] == pytest.approx(10.0)


def test_equivalent_target_rotation_selects_the_nearest_box_axis_signs():
    canonical = _axis_angle([0.0, 0.0, 1.0], 0.4)
    attachment = planning._freeze_bread_attachment(
        bread_position_m=np.array([0.1, 0.2, 0.3]),
        bread_rotation=np.eye(3),
        site_gripper_position_m=np.array([0.0, 0.0, 0.0]),
        site_gripper_rotation=np.eye(3),
        fixed_pad_position_m=np.array([0.0, 0.0, 0.0]),
        pad_axis_world=np.array([0.0, 1.0, 0.0]),
        approach_axis_world=np.array([0.0, 0.0, 1.0]),
    )
    desired_signs = np.diag([-1.0, -1.0, 1.0])
    reference_site_rotation = (
        canonical @ desired_signs @ attachment.rotation_gripper_bread.T
    )

    selected, diagnostics = planning._select_equivalent_target_bread_rotation(
        attachment,
        canonical,
        reference_site_rotation,
    )
    assert selected == pytest.approx(canonical @ desired_signs)
    assert diagnostics["selected_axis_signs"] == [-1, -1, 1]
    assert diagnostics["selected_site_rotation_distance_rad"] == pytest.approx(0.0)
    assert np.linalg.det(selected) == pytest.approx(1.0)
    metrics = planning.insertion_orientation_metrics(selected, canonical)
    assert metrics["maximum_axis_error_deg"] == pytest.approx(0.0)
    assert metrics["orientation_constrained"] is True


def test_container_transport_preserves_live_source_rotation():
    source = _axis_angle([1.0, 0.0, 0.0], math.radians(20.0))
    attachment = planning._freeze_bread_attachment(
        bread_position_m=np.zeros(3),
        bread_rotation=source,
        site_gripper_position_m=np.zeros(3),
        site_gripper_rotation=np.eye(3),
        fixed_pad_position_m=np.zeros(3),
        pad_axis_world=np.array([0.0, 1.0, 0.0]),
        approach_axis_world=np.array([0.0, 0.0, -1.0]),
    )

    selected, diagnostics = planning._select_transport_target_bread_rotation(
        attachment,
        np.eye(3),
        source,
        np.eye(3),
        "rear_container",
    )

    assert selected == pytest.approx(source)
    assert diagnostics == {"policy": "preserve_source_rotation_for_container"}


def test_predicted_insertion_translation_is_downward_bounded_and_lateral():
    previous = np.array([0.1, 0.2, 0.04])
    expected = np.array([0.1, 0.2, 0.036])

    accepted = planning._require_insertion_translation(
        previous,
        expected,
        expected,
        stage="insertion_1",
    )

    assert accepted["step_distance_m"] == pytest.approx(0.004)
    assert accepted["vertical_step_m"] == pytest.approx(-0.004)
    assert accepted["lateral_step_m"] == pytest.approx(0.0)

    invalid = {
        "upward": np.array([0.1, 0.2, 0.041]),
        "too_far": np.array([0.1, 0.2, 0.035]),
        "lateral": np.array([0.1011, 0.2, 0.036]),
    }
    for actual in invalid.values():
        with pytest.raises(planning.PlanningError) as raised:
            planning._require_insertion_translation(
                previous,
                actual,
                expected,
                stage="insertion_1",
            )
        assert raised.value.reason == ("predicted_bread_insertion_translation_failed")
