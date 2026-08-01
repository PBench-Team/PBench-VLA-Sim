"""Load calibrated desk01 grasp reliability and score candidate points."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from tasks.desk01.grasp_quality import MAXIMUM_GRIPPER_PENETRATION_M
from tasks.desk01.layout import TABLE_X_BOUNDS_M, TABLE_Y_BOUNDS_M

CALIBRATION_PATH = Path(__file__).with_name("grasp_reliability.json")
BETA_PRIOR_ALPHA = 1.0
BETA_PRIOR_BETA = 1.0
CELL_PRIOR_STRENGTH = 4.0
RADIAL_PRIOR_STRENGTH = 4.0
RADIAL_ALIGNMENT_BIN_NAMES = (
    "0.00_0.25",
    "0.25_0.50",
    "0.50_0.75",
    "0.75_1.00",
)


@dataclass(frozen=True)
class ReliabilityEstimate:
    probability: float
    attempts: int
    source: str


def workspace_cell(world_center_m: tuple[float, float, float]) -> str:
    """Map a block center to the same coarse 3 x 3 regions as the sweep."""
    labels = (("left", "center", "right"), ("near", "middle", "far"))
    indices = []
    for value, bounds in zip(
        world_center_m[:2],
        (TABLE_X_BOUNDS_M, TABLE_Y_BOUNDS_M),
    ):
        normalized = (float(value) - bounds[0]) / (bounds[1] - bounds[0])
        indices.append(min(2, max(0, int(normalized * 3.0))))
    return f"{labels[0][indices[0]]}_{labels[1][indices[1]]}"


def radial_alignment_bin(
    world_center_m: tuple[float, ...],
    world_pinch_axis: tuple[float, ...],
) -> str | None:
    """Bin how closely the horizontal pinch axis points toward the arm base."""
    center_xy = np.asarray(world_center_m[:2], dtype=float)
    axis_xy = np.asarray(world_pinch_axis[:2], dtype=float)
    center_norm = float(np.linalg.norm(center_xy))
    axis_norm = float(np.linalg.norm(axis_xy))
    if center_norm <= 1e-9 or axis_norm <= 1e-9:
        return None
    alignment = abs(
        float(np.dot(center_xy / center_norm, axis_xy / axis_norm))
    )
    index = min(int(alignment * len(RADIAL_ALIGNMENT_BIN_NAMES)), 3)
    return RADIAL_ALIGNMENT_BIN_NAMES[index]


@lru_cache(maxsize=1)
def _load_calibration() -> dict:
    if not CALIBRATION_PATH.exists():
        return {}
    payload = json.loads(CALIBRATION_PATH.read_text())
    if payload.get("schema") != "desk01_grasp_reliability_v1":
        raise ValueError(
            f"unsupported grasp reliability schema in {CALIBRATION_PATH}"
        )
    source = payload.get("source", {})
    calibrated_penetration = source.get("thresholds", {}).get(
        "maximum_gripper_penetration_m"
    )
    # A stricter historical penetration ceiling remains conservative here.
    if (
        not source.get("evaluate_all_candidates")
        or calibrated_penetration is None
        or calibrated_penetration > MAXIMUM_GRIPPER_PENETRATION_M
    ):
        raise ValueError(
            f"stale or selection-biased grasp reliability in {CALIBRATION_PATH}"
        )
    return payload


def _posterior(successes: int, attempts: int) -> float:
    return (
        successes + BETA_PRIOR_ALPHA
    ) / (
        attempts + BETA_PRIOR_ALPHA + BETA_PRIOR_BETA
    )


def estimate_grasp_reliability(
    shape: str,
    candidate_id: str,
    world_center_m: tuple[float, float, float],
    world_pinch_axis: tuple[float, float, float],
) -> ReliabilityEstimate:
    """Estimate dynamic grasp success; path feasibility is handled separately."""
    calibration = _load_calibration()
    shape_data = calibration.get("by_shape", {}).get(shape)
    if not shape_data:
        return ReliabilityEstimate(0.5, 0, "uniform_prior")

    global_result = shape_data.get("candidate_reliability", {}).get(candidate_id)
    if global_result is None:
        return ReliabilityEstimate(0.5, 0, "uniform_prior")

    global_attempts = int(global_result["attempts"])
    global_successes = int(global_result["grasp_successes"])
    global_probability = _posterior(global_successes, global_attempts)
    probability = global_probability
    source = "shape_candidate"
    attempts = global_attempts

    alignment_bin = radial_alignment_bin(
        world_center_m,
        world_pinch_axis,
    )
    radial_result = (
        shape_data.get("radial_alignment_reliability", {}).get(alignment_bin)
        if alignment_bin is not None
        else None
    )
    if radial_result is not None:
        radial_attempts = int(radial_result["attempts"])
        radial_successes = int(radial_result["grasp_successes"])
        probability = (
            radial_successes
            + RADIAL_PRIOR_STRENGTH * global_probability
        ) / (radial_attempts + RADIAL_PRIOR_STRENGTH)
        attempts = radial_attempts
        source = "shape_candidate_radial"

    cell = workspace_cell(world_center_m)
    cell_result = (
        shape_data.get("candidate_reliability_by_cell", {})
        .get(cell, {})
        .get(candidate_id)
    )
    if cell_result is None:
        return ReliabilityEstimate(
            probability,
            attempts,
            source,
        )

    cell_attempts = int(cell_result["attempts"])
    cell_successes = int(cell_result["grasp_successes"])
    probability = (
        cell_successes + CELL_PRIOR_STRENGTH * probability
    ) / (cell_attempts + CELL_PRIOR_STRENGTH)
    return ReliabilityEstimate(
        probability,
        cell_attempts,
        f"{source}_cell",
    )


__all__ = [
    "ReliabilityEstimate",
    "estimate_grasp_reliability",
    "radial_alignment_bin",
    "workspace_cell",
]
