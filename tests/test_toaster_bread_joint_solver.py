from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.toaster.expert import planning


def _axis_angle_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    unit = np.asarray(axis, dtype=float).copy()
    unit /= np.linalg.norm(unit)
    cross = planning._skew_symmetric(unit)
    return (
        np.eye(3)
        + math.sin(angle_rad) * cross
        + (1.0 - math.cos(angle_rad)) * (cross @ cross)
    )


def _held_attachment(
    bread_from_fixed_pad_m: np.ndarray | None = None,
) -> planning._BreadAttachment:
    delta = (
        np.zeros(3)
        if bread_from_fixed_pad_m is None
        else np.asarray(bread_from_fixed_pad_m, dtype=float)
    )
    fixed_pad = np.array([0.01, -0.02, 0.005])
    return planning._BreadAttachment(
        rotation_gripper_bread=np.eye(3),
        bread_from_site_gripper_m=fixed_pad + delta,
        fixed_pad_from_site_gripper_m=fixed_pad,
        pad_axis_gripper=np.array([0.0, 1.0, 0.0]),
        approach_axis_gripper=np.array([0.0, 0.0, -1.0]),
    )


def test_so3_log_linearization_matches_world_rotation_finite_difference() -> None:
    current = _axis_angle_rotation(np.array([0.3, -0.4, 0.8]), 0.7)
    target = _axis_angle_rotation(np.array([-0.2, 0.9, 0.1]), 0.5)
    angular_jacobian = np.array(
        [
            [0.3, -0.2, 0.1, 0.0, 0.4],
            [0.0, 0.5, -0.1, 0.2, -0.3],
            [-0.4, 0.1, 0.2, 0.3, 0.0],
        ]
    )
    residual, analytic = planning._so3_target_residual_and_jacobian(
        current,
        target,
        angular_jacobian,
    )
    epsilon = 1e-7
    numeric = np.empty((3, 5))
    for joint in range(5):
        delta = angular_jacobian[:, joint] * epsilon
        plus = _axis_angle_rotation(delta, np.linalg.norm(delta)) @ current
        minus = _axis_angle_rotation(-delta, np.linalg.norm(delta)) @ current
        numeric[:, joint] = (
            planning._so3_log_vector(target @ plus.T)
            - planning._so3_log_vector(target @ minus.T)
        ) / (2.0 * epsilon)

    assert np.all(np.isfinite(residual))
    np.testing.assert_allclose(analytic, numeric, atol=2e-7, rtol=2e-6)


def test_opposite_edge_right_endpoint_picks_farther_slot_width_corner() -> None:
    held = planning._HeldPose(
        bread_position_m=np.array([-0.107, 0.290, 0.186]),
        bread_rotation=np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.6, -0.8],
                [0.0, 0.8, 0.6],
            ]
        ),
        site_gripper_position_m=np.zeros(3),
        site_gripper_rotation=np.eye(3),
        fixed_reference_position_m=np.zeros(3),
        pinch_axis=np.array([0.0, 1.0, 0.0]),
        approach_axis=np.array([0.0, 0.0, -1.0]),
    )
    # Orthonormalize the constructed tilt so the helper accepts it.
    held = planning._HeldPose(
        bread_position_m=held.bread_position_m,
        bread_rotation=planning._proper_rotation(
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(math.radians(51.0)), -math.sin(math.radians(51.0))],
                    [0.0, math.sin(math.radians(51.0)), math.cos(math.radians(51.0))],
                ]
            ),
            "test_rotation",
        ),
        site_gripper_position_m=held.site_gripper_position_m,
        site_gripper_rotation=held.site_gripper_rotation,
        fixed_reference_position_m=held.fixed_reference_position_m,
        pinch_axis=held.pinch_axis,
        approach_axis=held.approach_axis,
    )
    selected = planning._select_opposite_edge_right_endpoint(
        held,
        np.eye(3),
        np.array([-0.107, 0.290, 0.131]),
    )
    assert len(selected["pair"]) == 2
    world = np.asarray(selected["selected"]["world_xyz_m"])
    assert world[0] > held.bread_position_m[0]
    offsets = [abs(item["slot_width_offset_m"]) for item in selected["pair"]]
    assert abs(selected["selected"]["slot_width_offset_m"]) == max(offsets)


def test_long_axis_solver_optimizes_thickness_until_faces_align() -> None:
    source = inspect.getsource(planning._solve_held_long_axis_pose)
    assert "thickness_residual_and_error" in source
    assert "held_thickness_axis_pose_failed" in source
    assert "face_aligned" in source
    assert "target_thickness_axis" in source


def test_two_axes_within_two_degrees_do_not_bypass_full_so3_gate() -> None:
    rotation = _axis_angle_rotation(np.array([1.0, 1.0, 0.0]), math.radians(2.8))
    x_error = math.degrees(math.acos(np.clip(rotation[0, 0], -1.0, 1.0)))
    y_error = math.degrees(math.acos(np.clip(rotation[1, 1], -1.0, 1.0)))
    full_error = math.degrees(np.linalg.norm(planning._so3_log_vector(rotation)))

    assert x_error < planning.PRESERVED_ORIENTATION_TOLERANCE_DEG
    assert y_error < planning.PRESERVED_ORIENTATION_TOLERANCE_DEG
    assert full_error == pytest.approx(2.8)
    assert planning._held_pose_failure_constraints(
        {
            "bread_center_residual_m": 0.0,
            "site_rotation_error_deg": full_error,
        }
    ) == ["site_rotation"]


def test_held_bread_center_jacobian_matches_finite_difference() -> None:
    attachment = _held_attachment(np.array([0.03, -0.01, 0.04]))
    fixed_position = np.array([0.2, -0.1, 0.3])
    fixed_jacobian = np.array(
        [
            [0.1, -0.2, 0.3, 0.0, 0.1],
            [-0.3, 0.2, 0.0, 0.4, -0.1],
            [0.2, 0.1, -0.2, 0.3, 0.0],
        ]
    )
    rotation = _axis_angle_rotation(np.array([0.2, -0.5, 0.7]), 0.6)
    angular_jacobian = np.array(
        [
            [0.2, -0.1, 0.3, 0.1, -0.4],
            [-0.3, 0.4, 0.1, -0.2, 0.2],
            [0.1, 0.2, -0.2, 0.3, 0.1],
        ]
    )
    _, analytic = planning._held_bread_center_position_and_jacobian(
        fixed_position,
        fixed_jacobian,
        rotation,
        angular_jacobian,
        attachment,
    )
    epsilon = 1e-7
    numeric = np.empty((3, 5))
    for joint in range(5):
        angular_delta = angular_jacobian[:, joint] * epsilon
        angle = float(np.linalg.norm(angular_delta))
        plus_rotation = _axis_angle_rotation(angular_delta, angle) @ rotation
        minus_rotation = _axis_angle_rotation(-angular_delta, angle) @ rotation
        plus, _ = planning._held_bread_center_position_and_jacobian(
            fixed_position + epsilon * fixed_jacobian[:, joint],
            fixed_jacobian,
            plus_rotation,
            angular_jacobian,
            attachment,
        )
        minus, _ = planning._held_bread_center_position_and_jacobian(
            fixed_position - epsilon * fixed_jacobian[:, joint],
            fixed_jacobian,
            minus_rotation,
            angular_jacobian,
            attachment,
        )
        numeric[:, joint] = (plus - minus) / (2.0 * epsilon)

    np.testing.assert_allclose(analytic, numeric, atol=2e-9, rtol=2e-7)


def test_held_pose_hard_gate_uses_bread_center_not_fixed_reference() -> None:
    assert planning._held_pose_failure_constraints(
        {
            "bread_center_residual_m": 0.001001,
            "fixed_reference_residual_m": 0.0005,
            "site_rotation_error_deg": 0.0,
        }
    ) == ["bread_center_position"]
    assert (
        planning._held_pose_failure_constraints(
            {
                "bread_center_residual_m": 0.0009,
                "fixed_reference_residual_m": 0.0015,
                "site_rotation_error_deg": 1.9,
            }
        )
        == []
    )


def test_held_solver_dual_margin_preserves_exact_public_gates(monkeypatch) -> None:
    assert planning.HELD_SOLVER_INTERNAL_MARGIN_RATIO == pytest.approx(1e-6)
    assert planning.HELD_SOLVER_WORKING_MARGIN_RATIO == pytest.approx(2e-6)
    assert planning._held_solver_internal_violations(
        planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M,
        planning.HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD,
    ) == (0.0, 0.0)
    assert planning._held_solver_working_violations(
        planning.HELD_SOLVER_WORKING_CENTER_LIMIT_M,
        planning.HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD,
    ) == (0.0, 0.0)
    assert planning._held_solver_internal_violations(
        planning.HELD_SOLVER_WORKING_CENTER_LIMIT_M,
        planning.HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD,
    ) == (0.0, 0.0)

    position_residual, _, _ = planning._held_pose_objective_terms(
        np.array([planning.MAX_INSERTION_LATERAL_STEP_M, 0.0, 0.0]),
        np.zeros((3, 5)),
        np.eye(3),
        np.eye(3),
        np.zeros((3, 5)),
    )
    rotation_residual, _, _ = planning._held_pose_objective_terms(
        np.zeros(3),
        np.zeros((3, 5)),
        _axis_angle_rotation(
            np.array([0.0, 0.0, 1.0]),
            math.radians(planning.PRESERVED_ORIENTATION_TOLERANCE_DEG),
        ),
        np.eye(3),
        np.zeros((3, 5)),
    )
    assert position_residual[0] > 0.0
    assert rotation_residual[1] > 0.0

    public_boundary = {
        "bread_center_residual_m": planning.MAX_INSERTION_LATERAL_STEP_M,
        "site_rotation_error_deg": planning.PRESERVED_ORIENTATION_TOLERANCE_DEG,
    }
    assert planning._held_pose_failure_constraints(public_boundary) == []
    assert planning._held_pose_failure_constraints(
        {
            **public_boundary,
            "bread_center_residual_m": np.nextafter(
                planning.MAX_INSERTION_LATERAL_STEP_M,
                math.inf,
            ),
        }
    ) == ["bread_center_position"]
    assert planning._held_pose_failure_constraints(
        {
            **public_boundary,
            "site_rotation_error_deg": np.nextafter(
                planning.PRESERVED_ORIENTATION_TOLERANCE_DEG,
                math.inf,
            ),
        }
    ) == ["site_rotation"]

    center_margin = (
        planning.MAX_INSERTION_LATERAL_STEP_M
        - planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M
    )
    rotation_margin_deg = planning.PRESERVED_ORIENTATION_TOLERANCE_DEG - math.degrees(
        planning.HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD
    )
    assert center_margin == pytest.approx(1e-9)
    assert rotation_margin_deg == pytest.approx(2e-6)
    assert planning.HELD_SOLVER_WORKING_CENTER_LIMIT_M + 9.76e-15 < (
        planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M
    )
    assert math.degrees(
        planning.HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD
    ) + 7.06e-12 < math.degrees(planning.HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD)
    observed_rotation_deg = 1.9999980000000057
    certificate_rotation_deg = math.degrees(
        planning.HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD
    )
    observed_recompute_delta_deg = observed_rotation_deg - certificate_rotation_deg
    assert observed_recompute_delta_deg > 0.0
    assert (
        planning._held_solver_internal_violations(
            0.0,
            math.radians(observed_rotation_deg),
        )[1]
        > 0.0
    )
    assert (
        math.degrees(planning.HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD)
        + observed_recompute_delta_deg
        < certificate_rotation_deg
    )

    monkeypatch.setattr(
        planning,
        "_so3_target_residual_and_jacobian",
        lambda *_args: (
            np.array([planning.HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD, 0.0, 0.0]),
            np.zeros((3, 5)),
        ),
    )
    working_boundary, _, _ = planning._held_pose_objective_terms(
        np.array([planning.HELD_SOLVER_WORKING_CENTER_LIMIT_M, 0.0, 0.0]),
        np.zeros((3, 5)),
        np.eye(3),
        np.eye(3),
        np.zeros((3, 5)),
    )
    np.testing.assert_array_equal(working_boundary, np.zeros(2))

    monkeypatch.setattr(
        planning,
        "_so3_target_residual_and_jacobian",
        lambda *_args: (
            np.array([planning.HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD, 0.0, 0.0]),
            np.zeros((3, 5)),
        ),
    )
    certificate_boundary, _, _ = planning._held_pose_objective_terms(
        np.array([planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M, 0.0, 0.0]),
        np.zeros((3, 5)),
        np.eye(3),
        np.eye(3),
        np.zeros((3, 5)),
    )
    assert np.all(certificate_boundary > 0.0)


def test_held_solver_internal_candidate_beats_nearer_public_shell() -> None:
    shell_position = 0.5 * (
        planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M
        + planning.MAX_INSERTION_LATERAL_STEP_M
    )
    public_shell = planning._held_solver_candidate_rank(
        {
            "bread_center_residual_m": shell_position,
            "site_rotation_error_deg": 0.0,
            "solver_internal_feasible": False,
            "solver_internal_violation_count": 1.0,
            "solver_internal_maximum_violation": 1e-7,
            "solver_working_feasible": False,
            "solver_working_violation_count": 1.0,
            "solver_working_maximum_violation": 2e-7,
        },
        joint_distance=0.0,
        branch_reference_distance=0.0,
    )
    internal = planning._held_solver_candidate_rank(
        {
            "bread_center_residual_m": (
                planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M * (1.0 - 1e-12)
            ),
            "site_rotation_error_deg": 0.0,
            "solver_internal_feasible": True,
            "solver_internal_violation_count": 0.0,
            "solver_internal_maximum_violation": 0.0,
            "solver_working_feasible": False,
            "solver_working_violation_count": 1.0,
            "solver_working_maximum_violation": 1e-7,
        },
        joint_distance=10.0,
        branch_reference_distance=10.0,
    )

    assert internal < public_shell

    public_invalid = planning._held_solver_candidate_rank(
        {
            "bread_center_residual_m": (planning.MAX_INSERTION_LATERAL_STEP_M * 2.0),
            "site_rotation_error_deg": 0.0,
            "solver_internal_feasible": False,
            "solver_internal_violation_count": 1.0,
            "solver_internal_maximum_violation": 1.0,
            "solver_working_feasible": False,
            "solver_working_violation_count": 1.0,
            "solver_working_maximum_violation": 1.0,
        },
        joint_distance=0.0,
        branch_reference_distance=0.0,
    )
    two_violation_public_shell = planning._held_solver_candidate_rank(
        {
            "bread_center_residual_m": shell_position,
            "site_rotation_error_deg": 0.5
            * (
                math.degrees(planning.HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD)
                + planning.PRESERVED_ORIENTATION_TOLERANCE_DEG
            ),
            "solver_internal_feasible": False,
            "solver_internal_violation_count": 2.0,
            "solver_internal_maximum_violation": 1e-7,
            "solver_working_feasible": False,
            "solver_working_violation_count": 2.0,
            "solver_working_maximum_violation": 2e-7,
        },
        joint_distance=10.0,
        branch_reference_distance=10.0,
    )
    assert two_violation_public_shell < public_invalid

    working = planning._held_solver_candidate_rank(
        {
            "bread_center_residual_m": (
                planning.HELD_SOLVER_WORKING_CENTER_LIMIT_M * (1.0 - 1e-12)
            ),
            "site_rotation_error_deg": 0.0,
            "solver_internal_feasible": True,
            "solver_internal_violation_count": 0.0,
            "solver_internal_maximum_violation": 0.0,
            "solver_working_feasible": True,
            "solver_working_violation_count": 0.0,
            "solver_working_maximum_violation": 0.0,
        },
        joint_distance=100.0,
        branch_reference_distance=100.0,
    )
    assert working < internal


def test_held_solver_line_search_accepts_certificate_crossing() -> None:
    assert planning._held_solver_trial_is_acceptable(
        current_certificate_feasible=False,
        trial_certificate_feasible=True,
        trial_working_feasible=False,
        current_cost=1.0,
        trial_cost=2.0,
    )
    assert planning._held_solver_trial_is_acceptable(
        current_certificate_feasible=True,
        trial_certificate_feasible=True,
        trial_working_feasible=True,
        current_cost=1.0,
        trial_cost=2.0,
    )
    assert not planning._held_solver_trial_is_acceptable(
        current_certificate_feasible=True,
        trial_certificate_feasible=True,
        trial_working_feasible=False,
        current_cost=1.0,
        trial_cost=2.0,
    )
    assert planning._held_solver_trial_is_acceptable(
        current_certificate_feasible=True,
        trial_certificate_feasible=True,
        trial_working_feasible=False,
        current_cost=2.0,
        trial_cost=1.0,
    )
    assert not planning._held_solver_trial_is_acceptable(
        current_certificate_feasible=True,
        trial_certificate_feasible=False,
        trial_working_feasible=False,
        current_cost=2.0,
        trial_cost=1.0,
    )
    assert planning._held_solver_trial_is_acceptable(
        current_certificate_feasible=False,
        trial_certificate_feasible=False,
        trial_working_feasible=False,
        current_cost=2.0,
        trial_cost=1.0,
    )


def test_held_objective_is_zero_inside_both_hard_tolerance_sets() -> None:
    current = _axis_angle_rotation(np.array([0.0, 0.0, 1.0]), math.radians(1.0))
    angular_jacobian = np.zeros((3, 5))
    angular_jacobian[2, 0] = 1.0
    residual, jacobian, rotation_error = planning._held_pose_objective_terms(
        np.array([0.0005, 0.0, 0.0]),
        np.zeros((3, 5)),
        current,
        np.eye(3),
        angular_jacobian,
    )
    assert rotation_error == pytest.approx(math.radians(1.0))
    assert residual.shape == (2,)
    assert jacobian.shape == (2, 5)
    np.testing.assert_array_equal(residual, np.zeros(2))
    np.testing.assert_array_equal(jacobian, np.zeros((2, 5)))


def test_held_position_hinge_jacobian_matches_finite_difference() -> None:
    position = np.array([0.0015, -0.0004, 0.0003])
    position_jacobian = np.array(
        [
            [0.1, -0.2, 0.3, 0.0, 0.1],
            [-0.3, 0.2, 0.0, 0.4, -0.1],
            [0.2, 0.1, -0.2, 0.3, 0.0],
        ]
    )
    residual, analytic, _ = planning._held_pose_objective_terms(
        position,
        position_jacobian,
        np.eye(3),
        np.eye(3),
        np.zeros((3, 5)),
    )
    epsilon = 1e-7
    numeric = np.empty(5)
    for joint in range(5):
        plus, _, _ = planning._held_pose_objective_terms(
            position - epsilon * position_jacobian[:, joint],
            position_jacobian,
            np.eye(3),
            np.eye(3),
            np.zeros((3, 5)),
        )
        minus, _, _ = planning._held_pose_objective_terms(
            position + epsilon * position_jacobian[:, joint],
            position_jacobian,
            np.eye(3),
            np.eye(3),
            np.zeros((3, 5)),
        )
        numeric[joint] = (plus[0] - minus[0]) / (2.0 * epsilon)

    assert residual[0] > 0.0
    np.testing.assert_allclose(analytic[0], numeric, atol=2e-7, rtol=2e-6)


def test_held_rotation_hinge_jacobian_matches_finite_difference() -> None:
    current = _axis_angle_rotation(np.array([0.2, -0.5, 0.7]), math.radians(5.0))
    target = _axis_angle_rotation(np.array([-0.3, 0.1, 0.8]), math.radians(1.0))
    angular_jacobian = np.array(
        [
            [0.2, -0.1, 0.3, 0.1, -0.4],
            [-0.3, 0.4, 0.1, -0.2, 0.2],
            [0.1, 0.2, -0.2, 0.3, 0.1],
        ]
    )
    residual, analytic, rotation_error = planning._held_pose_objective_terms(
        np.zeros(3),
        np.zeros((3, 5)),
        current,
        target,
        angular_jacobian,
    )
    epsilon = 1e-7
    numeric = np.empty(5)
    for joint in range(5):
        delta = angular_jacobian[:, joint] * epsilon
        angle = float(np.linalg.norm(delta))
        plus = _axis_angle_rotation(delta, angle) @ current
        minus = _axis_angle_rotation(-delta, angle) @ current
        plus_residual, _, _ = planning._held_pose_objective_terms(
            np.zeros(3),
            np.zeros((3, 5)),
            plus,
            target,
            angular_jacobian,
        )
        minus_residual, _, _ = planning._held_pose_objective_terms(
            np.zeros(3),
            np.zeros((3, 5)),
            minus,
            target,
            angular_jacobian,
        )
        numeric[joint] = (plus_residual[1] - minus_residual[1]) / (2.0 * epsilon)

    assert rotation_error > math.radians(planning.PRESERVED_ORIENTATION_TOLERANCE_DEG)
    assert residual[1] > 0.0
    np.testing.assert_allclose(analytic[1], numeric, atol=2e-7, rtol=2e-6)


def test_held_candidate_rank_is_feasible_first_then_branch_continuous() -> None:
    feasible_near_branch = planning._held_candidate_rank(
        {"bread_center_residual_m": 0.0009, "site_rotation_error_deg": 1.9},
        joint_distance=1.0,
        branch_reference_distance=0.01,
    )
    feasible_far_branch = planning._held_candidate_rank(
        {"bread_center_residual_m": 0.0001, "site_rotation_error_deg": 0.1},
        joint_distance=0.1,
        branch_reference_distance=0.2,
    )
    infeasible_at_branch = planning._held_candidate_rank(
        {"bread_center_residual_m": 0.001001, "site_rotation_error_deg": 0.0},
        joint_distance=0.0,
        branch_reference_distance=0.0,
    )

    assert feasible_near_branch < feasible_far_branch < infeasible_at_branch


def test_held_solver_takes_step_locks_q5_and_restores_state(monkeypatch) -> None:
    data = SimpleNamespace(
        qpos=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.7]),
        qvel=np.arange(6, dtype=float) + 10.0,
        ctrl=np.arange(6, dtype=float) + 20.0,
    )
    arm = SimpleNamespace(
        m=SimpleNamespace(nv=6),
        d=data,
        qadr=np.arange(6),
        dadr=np.arange(6),
        lo=np.full(6, -2.0),
        hi=np.full(6, 2.0),
        grip_rad=lambda percentage: percentage / 100.0,
    )
    before = tuple(value.copy() for value in (data.qpos, data.qvel, data.ctrl))
    attachment = _held_attachment(np.array([0.02, -0.01, 0.03]))

    def measurements(mock_arm, _reference_ids, measured_attachment):
        assert measured_attachment is attachment
        q = mock_arm.d.qpos[:5]
        rotation = _axis_angle_rotation(np.array([1.0, 0.0, 0.0]), q[3])
        position_jacobian = np.zeros((3, 5))
        position_jacobian[:, :3] = np.eye(3)
        angular_jacobian = np.zeros((3, 5))
        angular_jacobian[0, 3] = 1.0
        bread_center, bread_jacobian = (
            planning._held_bread_center_position_and_jacobian(
                q[:3],
                position_jacobian,
                rotation,
                angular_jacobian,
                measured_attachment,
            )
        )
        return (
            bread_center,
            bread_jacobian,
            q[:3].copy(),
            position_jacobian,
            rotation,
            angular_jacobian,
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, -1.0]),
        )

    monkeypatch.setattr(planning, "_jaw_reference_ids", lambda _model: (0, 1))
    monkeypatch.setattr(planning, "_held_reference_pose_measurements", measurements)
    monkeypatch.setattr(planning.mujoco, "mj_forward", lambda *_args: None)

    qpos, diagnostics = planning._solve_held_reference_pose(
        arm,
        planning._held_attachment_bread_offset(attachment)
        + np.array([0.002, 0.0, 0.0]),
        np.eye(3),
        attachment=attachment,
        grip_pct=33.0,
        start_q=before[0],
        stats=planning._PlanningStats(),
        branch_reference_q=before[0],
    )

    assert qpos[5] == pytest.approx(0.33)
    assert np.linalg.norm(qpos[:5] - before[0][:5]) > 0.0
    assert diagnostics["accepted_line_search_steps"] >= 1.0
    assert diagnostics["gripper_qpos_rad"] == pytest.approx(0.33)
    assert diagnostics["bread_center_residual_m"] <= (
        planning.HELD_SOLVER_WORKING_CENTER_LIMIT_M
    )
    assert diagnostics["solver_internal_feasible"] is True
    assert diagnostics["solver_working_feasible"] is True
    assert diagnostics["solver_working_center_clearance_m"] >= 0.0
    assert diagnostics["solver_certificate_center_clearance_m"] >= 0.0
    assert diagnostics["solver_working_center_limit_m"] == pytest.approx(
        planning.HELD_SOLVER_WORKING_CENTER_LIMIT_M
    )
    assert diagnostics["solver_certificate_center_limit_m"] == pytest.approx(
        planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M
    )
    assert diagnostics["solver_working_rotation_limit_deg"] == pytest.approx(
        math.degrees(planning.HELD_SOLVER_WORKING_ROTATION_LIMIT_RAD)
    )
    assert diagnostics["solver_certificate_rotation_limit_deg"] == pytest.approx(
        math.degrees(planning.HELD_SOLVER_INTERNAL_ROTATION_LIMIT_RAD)
    )
    assert diagnostics["fixed_reference_derived_bound_m"] == pytest.approx(
        planning.MAX_INSERTION_LATERAL_STEP_M
        + 2.0
        * np.linalg.norm(planning._held_attachment_bread_offset(attachment))
        * math.sin(math.radians(planning.PRESERVED_ORIENTATION_TOLERANCE_DEG) / 2.0)
    )
    for actual, expected in zip((data.qpos, data.qvel, data.ctrl), before):
        assert np.array_equal(actual, expected)


def test_held_solver_stops_at_coupled_hard_feasible_intersection(
    monkeypatch,
) -> None:
    data = SimpleNamespace(
        qpos=np.zeros(6),
        qvel=np.arange(6, dtype=float) + 10.0,
        ctrl=np.arange(6, dtype=float) + 20.0,
    )
    arm = SimpleNamespace(
        m=SimpleNamespace(nv=6),
        d=data,
        qadr=np.arange(6),
        dadr=np.arange(6),
        lo=np.array([-2.0, 0.0, 0.0, 0.0, 0.0, -2.0]),
        hi=np.array([2.0, 0.0, 0.0, 0.0, 0.0, 2.0]),
        grip_rad=lambda percentage: percentage / 100.0,
    )
    before = tuple(value.copy() for value in (data.qpos, data.qvel, data.ctrl))
    attachment = _held_attachment()
    position_limit = planning.MAX_INSERTION_LATERAL_STEP_M
    rotation_limit = math.radians(planning.PRESERVED_ORIENTATION_TOLERANCE_DEG)

    def measurements(mock_arm, _reference_ids, measured_attachment):
        assert measured_attachment is attachment
        q = float(mock_arm.d.qpos[0])
        rotation_angle = rotation_limit * (2.8 - 2.0 * q)
        rotation = _axis_angle_rotation(
            np.array([0.0, 0.0, 1.0]),
            rotation_angle,
        )
        position_jacobian = np.zeros((3, 5))
        position_jacobian[0, 0] = position_limit
        angular_jacobian = np.zeros((3, 5))
        angular_jacobian[2, 0] = -2.0 * rotation_limit
        position = np.array([position_limit * q, 0.0, 0.0])
        return (
            position,
            position_jacobian,
            position.copy(),
            position_jacobian,
            rotation,
            angular_jacobian,
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, -1.0]),
        )

    monkeypatch.setattr(planning, "REST", np.zeros(6))
    monkeypatch.setattr(planning, "_jaw_reference_ids", lambda _model: (0, 1))
    monkeypatch.setattr(planning, "_held_reference_pose_measurements", measurements)
    monkeypatch.setattr(planning.mujoco, "mj_forward", lambda *_args: None)

    qpos, diagnostics = planning._solve_held_reference_pose(
        arm,
        np.zeros(3),
        np.eye(3),
        attachment=attachment,
        grip_pct=0.0,
        start_q=np.zeros(6),
        stats=planning._PlanningStats(),
    )

    normalized_position = abs(float(qpos[0]))
    normalized_rotation = abs(2.8 - 2.0 * float(qpos[0]))
    assert normalized_position <= 1.0
    assert normalized_rotation <= 1.0
    assert diagnostics["solver_internal_feasible"] is True
    assert diagnostics["solver_working_feasible"] is True
    assert diagnostics["final_objective_cost"] == pytest.approx(0.0)
    assert diagnostics["accepted_line_search_steps"] >= 1.0
    old_l2_optimum = (2.0 * 2.8) / (1.0 + 2.0**2)
    assert old_l2_optimum == pytest.approx(1.12)
    assert old_l2_optimum > 1.0
    for actual, expected in zip((data.qpos, data.qvel, data.ctrl), before):
        assert np.array_equal(actual, expected)


def test_held_solver_fails_closed_when_only_public_shell_is_available(
    monkeypatch,
) -> None:
    data = SimpleNamespace(
        qpos=np.zeros(6),
        qvel=np.arange(6, dtype=float) + 10.0,
        ctrl=np.arange(6, dtype=float) + 20.0,
    )
    arm = SimpleNamespace(
        m=SimpleNamespace(nv=6),
        d=data,
        qadr=np.arange(6),
        dadr=np.arange(6),
        lo=np.array([0.0, 0.0, 0.0, 0.0, 0.0, -2.0]),
        hi=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0]),
        grip_rad=lambda percentage: percentage / 100.0,
    )
    before = tuple(value.copy() for value in (data.qpos, data.qvel, data.ctrl))
    attachment = _held_attachment()
    center_margin = (
        planning.MAX_INSERTION_LATERAL_STEP_M
        - planning.HELD_SOLVER_INTERNAL_CENTER_LIMIT_M
    )
    public_shell_position = planning.MAX_INSERTION_LATERAL_STEP_M - 0.25 * center_margin

    def measurements(mock_arm, _reference_ids, measured_attachment):
        assert measured_attachment is attachment
        position = np.array([public_shell_position, 0.0, 0.0])
        return (
            position,
            np.zeros((3, 5)),
            position.copy(),
            np.zeros((3, 5)),
            np.eye(3),
            np.zeros((3, 5)),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, -1.0]),
        )

    monkeypatch.setattr(planning, "REST", np.zeros(6))
    monkeypatch.setattr(planning, "BREAD_LM_MAX_ITERATIONS", 0)
    monkeypatch.setattr(planning, "_jaw_reference_ids", lambda _model: (0, 1))
    monkeypatch.setattr(planning, "_held_reference_pose_measurements", measurements)
    monkeypatch.setattr(planning.mujoco, "mj_forward", lambda *_args: None)

    with pytest.raises(planning.PlanningError) as raised:
        planning._solve_held_reference_pose(
            arm,
            np.zeros(3),
            np.eye(3),
            attachment=attachment,
            grip_pct=0.0,
            start_q=np.zeros(6),
            stats=planning._PlanningStats(),
        )

    assert raised.value.reason == "held_reference_pose_numerical_margin_not_met"
    assert raised.value.details["solver_internal_feasible"] is False
    assert raised.value.details["solver_working_feasible"] is False
    assert raised.value.details["bread_center_residual_m"] < (
        planning.MAX_INSERTION_LATERAL_STEP_M
    )
    assert raised.value.details["solver_internal_center_clearance_m"] < 0.0
    for actual, expected in zip((data.qpos, data.qvel, data.ctrl), before):
        assert np.array_equal(actual, expected)


def test_normalized_vector_jacobian_matches_finite_difference() -> None:
    vector = np.array([0.4, -0.7, 1.2], dtype=float)
    vector_jacobian = np.array(
        [
            [0.2, -0.1, 0.0, 0.3, -0.2],
            [0.0, 0.4, -0.3, 0.1, 0.2],
            [-0.2, 0.0, 0.5, -0.1, 0.1],
        ],
        dtype=float,
    )
    analytic = planning._normalized_vector_jacobian(vector, vector_jacobian)
    epsilon = 1e-7
    numeric = np.empty((3, 5), dtype=float)
    for joint in range(5):
        plus = vector + epsilon * vector_jacobian[:, joint]
        minus = vector - epsilon * vector_jacobian[:, joint]
        numeric[:, joint] = (
            plus / np.linalg.norm(plus) - minus / np.linalg.norm(minus)
        ) / (2.0 * epsilon)

    np.testing.assert_allclose(analytic, numeric, atol=1e-8, rtol=1e-6)
    assert np.all(np.isfinite(analytic))


def test_bread_objective_applies_approach_only_outside_cone() -> None:
    position_error = np.array([0.01, -0.02, 0.005])
    reference_jacobian = np.eye(3, 5)
    pad_axis = np.array([0.0, 1.0, 0.0])
    pad_axis_jacobian = np.zeros((3, 5))
    pinch_axis = pad_axis.copy()
    approach_axis_jacobian = np.zeros((3, 5))

    inside = planning._bread_pose_objective_terms(
        position_error,
        reference_jacobian,
        pad_axis,
        pad_axis_jacobian,
        pinch_axis,
        np.array([0.0, 0.0, -1.0]),
        approach_axis_jacobian,
        np.array([0.0, 0.0, -1.0]),
    )
    outside = planning._bread_pose_objective_terms(
        position_error,
        reference_jacobian,
        pad_axis,
        pad_axis_jacobian,
        pinch_axis,
        np.array([0.0, 0.0, 1.0]),
        approach_axis_jacobian,
        np.array([0.0, 0.0, -1.0]),
    )

    assert inside[0].shape == (4,)
    assert inside[1].shape == (4, 5)
    assert outside[0].shape == (5,)
    assert outside[1].shape == (5, 5)
    assert inside[2] == pytest.approx(1.0)
    assert inside[3] == pytest.approx(0.0)
    assert outside[3] == pytest.approx(math.pi)
    assert outside[0][-1] > 0.0


def test_bread_objective_preserves_signed_pinch_direction() -> None:
    terms = planning._bread_pose_objective_terms(
        np.zeros(3),
        np.zeros((3, 5)),
        np.array([0.0, -1.0, 0.0]),
        np.zeros((3, 5)),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.zeros((3, 5)),
        np.array([0.0, 0.0, -1.0]),
    )

    assert terms[2] == pytest.approx(-1.0)
    assert terms[0][3] == pytest.approx(2.0 * planning.BREAD_LM_AXIS_WEIGHT)


def test_bread_objective_uses_explicit_transit_approach_cone() -> None:
    angle = math.radians(80.0)
    current_approach = np.array([math.sin(angle), 0.0, -math.cos(angle)])
    args = (
        np.zeros(3),
        np.zeros((3, 5)),
        np.array([0.0, 1.0, 0.0]),
        np.zeros((3, 5)),
        np.array([0.0, 1.0, 0.0]),
        current_approach,
        np.zeros((3, 5)),
        np.array([0.0, 0.0, -1.0]),
    )

    production = planning._bread_pose_objective_terms(*args)
    transit = planning._bread_pose_objective_terms(
        *args,
        pinch_axis_score_min=planning.BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
        approach_limit_rad=planning.BREAD_TRANSIT_APPROACH_LIMIT_RAD,
    )

    assert production[0].shape == (5,)
    assert transit[0].shape == (4,)


def test_bread_lm_step_is_finite_bounded_and_reduces_linear_cost() -> None:
    jacobian = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.5],
        ]
    )
    residual = np.array([0.3, -0.2, 0.1, 0.4])

    step = planning._bread_pose_lm_step(residual, jacobian)

    assert np.all(np.isfinite(step))
    assert np.max(np.abs(step)) <= planning.BREAD_LM_MAX_JOINT_STEP_RAD
    assert np.linalg.norm(residual + jacobian @ step) < np.linalg.norm(residual)


def test_bread_solver_hard_pinch_threshold_is_production_value() -> None:
    assert planning.BREAD_PINCH_AXIS_SCORE_MIN == pytest.approx(0.9)


def test_bread_candidate_rank_is_feasible_first() -> None:
    feasible = planning._bread_candidate_rank(
        {
            "reference_residual_m": planning.IK_POSITION_LIMIT_M,
            "pinch_axis_score": planning.BREAD_PINCH_AXIS_SCORE_MIN,
            "approach_error_rad": planning.BREAD_APPROACH_LIMIT_RAD,
        },
        joint_distance=5.0,
    )
    infeasible_but_otherwise_better = planning._bread_candidate_rank(
        {
            "reference_residual_m": 0.0,
            "pinch_axis_score": planning.BREAD_PINCH_AXIS_SCORE_MIN - 1e-6,
            "approach_error_rad": 0.0,
        },
        joint_distance=0.0,
    )

    assert feasible < infeasible_but_otherwise_better


def test_feasible_branch_reference_precedes_residual_and_pinch_micro_ranking() -> None:
    closer_branch = planning._bread_candidate_rank(
        {
            "reference_residual_m": 0.002,
            "pinch_axis_score": 0.95,
            "approach_error_rad": 0.4,
        },
        joint_distance=0.5,
        branch_reference_distance=0.01,
    )
    better_residual_farther_branch = planning._bread_candidate_rank(
        {
            "reference_residual_m": 0.001,
            "pinch_axis_score": 0.99,
            "approach_error_rad": 0.2,
        },
        joint_distance=0.1,
        branch_reference_distance=0.2,
    )
    infeasible_at_anchor = planning._bread_candidate_rank(
        {
            "reference_residual_m": planning.IK_POSITION_LIMIT_M + 1e-4,
            "pinch_axis_score": 1.0,
            "approach_error_rad": 0.0,
        },
        joint_distance=0.0,
        branch_reference_distance=0.0,
    )

    assert closer_branch < better_residual_farther_branch
    assert better_residual_farther_branch < infeasible_at_anchor


def test_bread_solver_defaults_remain_production_limits() -> None:
    signature = inspect.signature(planning._solve_bread_reference_pose)

    assert signature.parameters["pinch_axis_score_min"].default == pytest.approx(
        planning.BREAD_PINCH_AXIS_SCORE_MIN
    )
    assert signature.parameters["approach_limit_rad"].default == pytest.approx(
        planning.BREAD_APPROACH_LIMIT_RAD
    )
    assert planning.BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN == pytest.approx(0.75)
    assert planning.BREAD_TRANSIT_APPROACH_LIMIT_RAD == pytest.approx(
        math.radians(100.0)
    )


def test_transit_threshold_rank_accepts_explicit_acquisition_relaxation() -> None:
    diagnostics = {
        "reference_residual_m": 0.001142,
        "pinch_axis_score": 0.87994,
        "approach_error_rad": 0.860,
    }

    production = planning._bread_candidate_rank(diagnostics, joint_distance=0.0)
    transit = planning._bread_candidate_rank(
        diagnostics,
        joint_distance=0.0,
        pinch_axis_score_min=planning.BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
        approach_limit_rad=planning.BREAD_TRANSIT_APPROACH_LIMIT_RAD,
    )

    assert production[0] == 1.0
    assert transit[0] == 0.0


@pytest.mark.parametrize(
    ("relaxed_constraints", "expected_pinch", "expected_approach"),
    (
        (
            True,
            planning.BREAD_TRANSIT_PINCH_AXIS_SCORE_MIN,
            planning.BREAD_TRANSIT_APPROACH_LIMIT_RAD,
        ),
        (
            False,
            planning.BREAD_PINCH_AXIS_SCORE_MIN,
            planning.BREAD_APPROACH_LIMIT_RAD,
        ),
    ),
)
def test_acquisition_target_flag_dispatches_solver_thresholds(
    monkeypatch,
    relaxed_constraints,
    expected_pinch,
    expected_approach,
) -> None:
    captured: dict[str, object] = {}

    def fake_solve(*args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        return np.zeros(6), {}

    monkeypatch.setattr(planning, "_solve_bread_reference_pose", fake_solve)
    target = planning._BreadAcquisitionTarget(
        stage="test_acquisition_target",
        reference_m=np.array([0.1, 0.2, 0.3]),
        approach_axis=np.array([0.0, 0.0, -1.0]),
        motion_axis=np.array([0.0, 0.0, -1.0]),
        relaxed_constraints=relaxed_constraints,
    )

    planning._solve_bread_acquisition_target(
        object(),
        target,
        np.array([0.0, 1.0, 0.0]),
        np.zeros(6),
        planning._PlanningStats(),
    )

    assert captured["pinch_axis_score_min"] == pytest.approx(expected_pinch)
    assert captured["approach_limit_rad"] == pytest.approx(expected_approach)


def test_strict_suffix_resolves_endpoint_then_reverse_continues_anchor_branch(
    monkeypatch,
) -> None:
    relaxed = planning._BreadAcquisitionTarget(
        stage="acquisition_standoff_descend_1",
        reference_m=np.zeros(3),
        approach_axis=np.array([0.0, 0.0, -1.0]),
        motion_axis=np.array([0.0, 0.0, -1.0]),
        relaxed_constraints=True,
    )
    strict_stages = (
        "acquisition_strict_onset",
        "acquisition_face_advance_1",
        "grasp_entry_1",
        "grasp_entry_2",
        "grasp_entry",
    )
    strict = tuple(
        planning._BreadAcquisitionTarget(
            stage=stage,
            reference_m=np.full(3, index, dtype=float),
            approach_axis=np.array([1.0, 0.0, 0.0]),
            motion_axis=np.array([1.0, 0.0, 0.0]),
        )
        for index, stage in enumerate(strict_stages, start=1)
    )
    anchor = np.full(6, 10.0)
    calls: list[tuple[str, np.ndarray, np.ndarray]] = []

    def fake_solve(
        _arm,
        target,
        _source_pinch,
        start_q,
        _stats,
        *,
        grip_pct=None,
        branch_reference_q=None,
    ):
        assert grip_pct == pytest.approx(planning.OPEN_GRIPPER_PCT)
        calls.append(
            (
                target.stage,
                np.asarray(start_q, dtype=float).copy(),
                np.asarray(branch_reference_q, dtype=float).copy(),
            )
        )
        resolved = np.full(6, float(len(calls)))
        return resolved, {"branch_reference_distance_rad": float(len(calls))}

    monkeypatch.setattr(planning, "_solve_bread_acquisition_target", fake_solve)

    result = planning._solve_bread_strict_suffix_branch(
        object(),
        (relaxed, *strict),
        np.array([0.0, 1.0, 0.0]),
        anchor,
        planning._PlanningStats(),
    )

    assert [stage for stage, _start, _reference in calls] == list(
        reversed(strict_stages)
    )
    assert calls[0][1] == pytest.approx(anchor)
    assert calls[0][2] == pytest.approx(anchor)
    for index, (_stage, start, reference) in enumerate(calls[1:], start=1):
        assert start == pytest.approx(np.full(6, float(index)))
        assert reference == pytest.approx(start)
    assert [target.stage for target, _q, _diag in result] == list(strict_stages)
    assert result[-1][1] == pytest.approx(np.ones(6))
    assert all(not np.array_equal(qpos, anchor) for _target, qpos, _diag in result)


def test_full_path_reverse_continues_endpoint_branch_through_relaxed_prefix(
    monkeypatch,
) -> None:
    stages = (
        ("acquisition_high_world_down", True),
        ("acquisition_frame_transition_1", True),
        ("acquisition_standoff_descend_1", True),
        ("acquisition_strict_onset", False),
        ("grasp_entry", False),
    )
    targets = tuple(
        planning._BreadAcquisitionTarget(
            stage=stage,
            reference_m=np.full(3, index, dtype=float),
            approach_axis=np.array([0.0, 0.0, -1.0]),
            motion_axis=np.array([0.0, 0.0, -1.0]),
            relaxed_constraints=relaxed,
        )
        for index, (stage, relaxed) in enumerate(stages)
    )
    anchor = np.full(6, 10.0)
    calls: list[tuple[str, bool, np.ndarray, np.ndarray]] = []

    def fake_solve(
        _arm,
        target,
        _source_pinch,
        start_q,
        _stats,
        *,
        grip_pct=None,
        branch_reference_q=None,
    ):
        assert grip_pct == pytest.approx(planning.OPEN_GRIPPER_PCT)
        calls.append(
            (
                target.stage,
                target.relaxed_constraints,
                np.asarray(start_q, dtype=float).copy(),
                np.asarray(branch_reference_q, dtype=float).copy(),
            )
        )
        return np.full(6, float(len(calls))), {}

    monkeypatch.setattr(planning, "_solve_bread_acquisition_target", fake_solve)

    result = planning._solve_bread_strict_suffix_branch(
        object(),
        targets,
        np.array([0.0, 1.0, 0.0]),
        anchor,
        planning._PlanningStats(),
        include_relaxed_prefix=True,
    )

    assert [(stage, relaxed) for stage, relaxed, _start, _reference in calls] == list(
        reversed(stages)
    )
    assert calls[0][2] == pytest.approx(anchor)
    assert calls[0][3] == pytest.approx(anchor)
    for index, (_stage, _relaxed, start, reference) in enumerate(calls[1:], start=1):
        assert start == pytest.approx(np.full(6, float(index)))
        assert reference == pytest.approx(start)
    assert [target.stage for target, _q, _diag in result] == [
        stage for stage, _relaxed in stages
    ]
