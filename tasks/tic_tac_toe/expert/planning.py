"""Deterministic expert candidate planning for the canonical scene."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from tasks.tic_tac_toe.environment import make_env
from tasks.tic_tac_toe.expert.probe import (
    STYLED_GEOMETRY_LEVELS,
    ExpertCandidate,
    S2Recorder,
    TicTacToePickPlaceProbe,
    execute_pick_place,
    grasp_precheck_axis_degrees,
    pick_pad_offset_m,
)
from tasks.tic_tac_toe.expert.quality import MAXIMUM_GRIPPER_PENETRATION_M
from tasks.tic_tac_toe.layout import (
    MAX_ACTIVE_SAMPLING_ATTEMPTS,
    TicTacToeInstance,
    instantiate_state,
    state_by_id,
)


@dataclass(frozen=True)
class ResolvedExpertPlan:
    instance: TicTacToeInstance
    candidates: tuple[ExpertCandidate, ...]
    planning_report: dict[str, Any]


def _qualify_candidates(
    instance: TicTacToeInstance,
    candidates: tuple[ExpertCandidate, ...],
    geometry_levels: tuple[str, ...] = STYLED_GEOMETRY_LEVELS,
) -> tuple[tuple[ExpertCandidate, ...], list[dict[str, Any]]]:
    """First candidate whose full execution succeeds, trying each geometry level in turn.

    A level degrades only the sampled style geometry (tilt, heights, opening), so a
    hard sample does not move the active piece to another position.
    """
    qualification = []
    for candidate in (
        replace(static, geometry_level=level)
        for level in geometry_levels
        for static in candidates
    ):
        env = make_env(instance)
        try:
            result = execute_pick_place(env, candidate=candidate)
        finally:
            env.close()
        diagnostics = result.get("diagnostics", {})
        hard_failures = []
        if diagnostics.get("unexpected_contacts"):
            hard_failures.append("unexpected_robot_contact")
        if float(diagnostics.get("maximum_penetration_m", 0.0)) > (
            MAXIMUM_GRIPPER_PENETRATION_M
        ):
            hard_failures.append("excessive_penetration")
        if diagnostics.get("pre_release_loss"):
            hard_failures.append("pre_release_loss")
        if "error" in result:
            hard_failures.append("execution_exception")
        success = bool(result.get("success") and not hard_failures)
        qualification.append(
            {
                "candidate": candidate.to_dict(),
                "success": success,
                "hard_failures": hard_failures,
                "failure_reason": result.get("final_evaluation", {}).get(
                    "failure_reason"
                ),
                "acquisition_failure": result.get("acquisition_failure"),
                "error": result.get("error"),
            }
        )
        if success:
            return (candidate,), qualification
    return (), qualification


def plan_instance(
    instance: TicTacToeInstance,
    *,
    max_candidates: int = 6,
    geometry_levels: tuple[str, ...] = STYLED_GEOMETRY_LEVELS,
) -> tuple[tuple[ExpertCandidate, ...], dict[str, Any]]:
    initial_env = make_env(instance)
    initial_recorder = S2Recorder(initial_env, None)
    initial_probe = TicTacToePickPlaceProbe(initial_env, initial_recorder)
    try:
        initial_robot_contact = initial_probe.has_initial_robot_contact()
    finally:
        initial_env.close()
    if initial_robot_contact:
        return (), {
            "accepted": False,
            "reason": "initial_robot_contact",
            "initial_robot_contact": True,
            "grasp_validation": [],
            "selected_candidates": [],
        }

    grasp_validation = []
    valid_grasp_angles: set[float] = set()
    grasp_closed_pct_by_angle: dict[float, float] = {}
    precheck_angles = grasp_precheck_axis_degrees(instance.active_yaw_rad)
    for angle_deg in precheck_angles:
        candidate = ExpertCandidate(
            name=f"grasp_precheck_{angle_deg:06.2f}",
            grasp_angle_deg=angle_deg,
            place_angle_deg=0.0,
            pick_pad_offset_m=pick_pad_offset_m(angle_deg),
        )
        validation_env = make_env(instance)
        validation_recorder = S2Recorder(validation_env, None)
        validation_probe = TicTacToePickPlaceProbe(validation_env, validation_recorder)
        try:
            validation_probe.initialize()
            result = validation_probe.validate_grasp_candidate(candidate)
        except Exception as error:
            result = {
                "success": False,
                "failure_reason": f"{type(error).__name__}: {error}",
                "error_stage": validation_recorder.stage,
            }
        finally:
            validation_env.close()
        grasp_validation.append({"candidate": candidate.to_dict(), "result": result})
        if result.get("success"):
            valid_grasp_angles.add(angle_deg)
            grasp_closed_pct_by_angle[angle_deg] = float(result["closed_gripper_pct"])
    if not valid_grasp_angles:
        return (), {
            "accepted": False,
            "reason": "no_dynamically_valid_grasp_candidate",
            "grasp_angle_grid_deg": list(precheck_angles),
            "grasp_validation": grasp_validation,
            "selected_candidates": [],
        }

    env = make_env(instance)
    recorder = S2Recorder(env, None)
    probe = TicTacToePickPlaceProbe(env, recorder)
    try:
        probe.initialize()
        if recorder.unexpected_contacts:
            return (), {
                "accepted": False,
                "reason": "initial_robot_contact",
                "initial_robot_contacts": list(recorder.unexpected_contacts),
                "grasp_validation": grasp_validation,
                "selected_candidates": [],
            }
        candidates, report = probe.plan_candidates(
            max_candidates=max_candidates,
            allowed_grasp_angles=valid_grasp_angles,
            grasp_closed_pct_by_angle=grasp_closed_pct_by_angle,
        )
    finally:
        env.close()
    static_candidates = tuple(candidates)
    qualified_candidates, qualification = _qualify_candidates(
        instance,
        static_candidates,
        geometry_levels,
    )
    candidates = list(qualified_candidates)
    report["grasp_validation"] = grasp_validation
    report["dynamically_valid_grasp_angles_deg"] = sorted(valid_grasp_angles)
    report["static_selected_candidates"] = [
        candidate.to_dict() for candidate in static_candidates
    ]
    report["candidate_qualification"] = qualification
    report["selected_candidates"] = [candidate.to_dict() for candidate in candidates]
    report["accepted"] = bool(candidates)
    report["reason"] = (
        None if candidates else "no_dynamically_successful_expert_candidate"
    )
    return tuple(candidates), report


def resolve_expert_plan(
    state_id: str,
    layout_seed: int,
    *,
    max_candidates: int = 6,
    geometry_levels: tuple[str, ...] = STYLED_GEOMETRY_LEVELS,
) -> ResolvedExpertPlan:
    state = state_by_id(state_id)
    rejected_attempts = []
    for sampling_attempt in range(MAX_ACTIVE_SAMPLING_ATTEMPTS):
        instance = instantiate_state(
            state,
            layout_seed,
            sampling_attempt=sampling_attempt,
        )
        candidates, report = plan_instance(
            instance,
            max_candidates=max_candidates,
            geometry_levels=geometry_levels,
        )
        if candidates:
            report = {
                **report,
                "sampling_attempt": sampling_attempt,
                "rejected_sampling_attempts": rejected_attempts,
            }
            return ResolvedExpertPlan(instance, candidates, report)
        rejected_attempts.append(
            {
                "sampling_attempt": sampling_attempt,
                "active_zone": instance.active_zone,
                "active_yaw_rad": instance.active_yaw_rad,
                "active_center_m": list(instance.active_piece.center_m),
                "reason": report.get("reason"),
                "candidate_qualification": report.get(
                    "candidate_qualification",
                    [],
                ),
            }
        )
    raise RuntimeError(
        f"no reachable active-piece sample after {MAX_ACTIVE_SAMPLING_ATTEMPTS} "
        f"attempts for {state_id} seed={layout_seed}"
    )


__all__ = ["ResolvedExpertPlan", "plan_instance", "resolve_expert_plan"]
