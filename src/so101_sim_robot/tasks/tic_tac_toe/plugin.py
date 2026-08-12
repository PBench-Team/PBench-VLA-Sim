"""Tic-Tac-Toe task-plugin assembly and task-specific validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from so101_sim_robot.simulation.control import (
    INITIAL_SETTLE_PHYSICS_STEPS,
    PHYSICS_STEPS_PER_ACTION,
)
from so101_sim_robot.tasks.api import (
    EpisodeOutcome,
    EpisodeRequest,
    PlanDraft,
    PlanRequest,
    TaskDescriptor,
)
from so101_sim_robot.tasks.plan_support import file_sha256

from .episode import run_episode
from .metrics import build_metrics
from .outcome import TERMINAL_STABLE_FRAMES
from .plan import build_plan

MAX_POLICY_STEPS = 500
MAX_FINAL_SETTLE_STEPS = 25
CONTROL_DEFAULTS = {
    "execute_horizon": 16,
    "action_ema_alpha": 1.0,
    "max_policy_steps": MAX_POLICY_STEPS,
    "final_settle_steps": MAX_FINAL_SETTLE_STEPS,
    "inference_seed": 42,
}


class TicTacToePlugin:
    descriptor = TaskDescriptor(
        id="tic_tac_toe",
        label="Tic-Tac-Toe",
        control_defaults=CONTROL_DEFAULTS,
        primary_success_key="task_success",
        success_metric_labels={
            "placement_success": "放置成功",
            "task_success": "任务成功",
        },
        benchmark_requires_training_data=True,
        control_semantics={
            "initial_settle_physics_steps": INITIAL_SETTLE_PHYSICS_STEPS,
            "physics_steps_per_action": PHYSICS_STEPS_PER_ACTION,
            "terminal_stable_frames": TERMINAL_STABLE_FRAMES,
            "terminal_arming_event": "active_piece_direct_board_contact",
            "max_policy_steps": MAX_POLICY_STEPS,
            "max_final_settle_steps": MAX_FINAL_SETTLE_STEPS,
        },
    )

    def build_plan(self, request: PlanRequest) -> PlanDraft:
        return build_plan(
            request,
            control_defaults=dict(self.descriptor.control_defaults),
        )

    def compile_benchmark(
        self,
        suite: dict[str, Any],
        *,
        source_path: Path,
    ) -> PlanDraft:
        from tasks.tic_tac_toe.layout import SAMPLING_MODE

        if suite.get("sampling_mode") != SAMPLING_MODE:
            raise ValueError(
                f"Tic-Tac-Toe benchmark sampling_mode must be {SAMPLING_MODE}"
            )
        expected = {
            "episode_id",
            "state_id",
            "layout_seed",
            "symmetry_orbit_id",
            "side_to_move",
            "bucket_id",
            "occupied_count",
            "tactic",
            "optimal_cell",
        }
        episodes = []
        seen_layouts: set[tuple[str, int]] = set()
        for raw in suite["episodes"]:
            if not isinstance(raw, dict) or set(raw) != expected:
                raise ValueError(f"invalid Tic-Tac-Toe benchmark episode: {raw!r}")
            if not isinstance(raw["state_id"], str) or not raw["state_id"]:
                raise ValueError("tic-tac-toe state_id must be non-empty")
            if raw["side_to_move"] not in {"black", "white"}:
                raise ValueError("tic-tac-toe side_to_move is invalid")
            optimal = raw["optimal_cell"]
            if (
                not isinstance(optimal, int)
                or isinstance(optimal, bool)
                or not 0 <= optimal < 9
            ):
                raise ValueError("tic-tac-toe optimal_cell is invalid")
            layout_seed = raw["layout_seed"]
            if not isinstance(layout_seed, int) or layout_seed < 0:
                raise ValueError(f"invalid layout_seed: {layout_seed}")
            layout = (str(raw["state_id"]), layout_seed)
            if layout in seen_layouts:
                raise ValueError(f"duplicate benchmark layout: {layout}")
            seen_layouts.add(layout)
            episodes.append({**raw, "sampling_mode": SAMPLING_MODE})
        return PlanDraft(
            mode="benchmark",
            task=self.descriptor.id,
            source={
                "kind": "benchmark_suite",
                "id": suite["suite_id"],
                "sha256": file_sha256(source_path),
            },
            selection={
                "strategy": "fixed_suite",
                "parameters": dict(suite["generation"]),
            },
            datasets=[],
            control_defaults=dict(suite["control_profile"]),
            episodes=episodes,
        )

    def validate_control(self, control: dict[str, Any]) -> None:
        for name in ("execute_horizon", "max_policy_steps", "final_settle_steps"):
            if int(control[name]) <= 0:
                raise ValueError(f"{name} must be positive")
        limits = {
            "max_policy_steps": MAX_POLICY_STEPS,
            "final_settle_steps": MAX_FINAL_SETTLE_STEPS,
        }
        for name, limit in limits.items():
            value = int(control[name])
            if value > limit:
                raise ValueError(
                    f"tic-tac-toe {name} must be in [1, {limit}], got {value}"
                )
        alpha = float(control["action_ema_alpha"])
        if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("action_ema_alpha must be finite and in (0, 1]")
        if int(control["inference_seed"]) < 0:
            raise ValueError("inference_seed must be non-negative")

    def run_episode(self, request: EpisodeRequest) -> EpisodeOutcome:
        return run_episode(request)

    def build_metrics(self, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return build_metrics(rows)


PLUGIN = TicTacToePlugin()

__all__ = [
    "CONTROL_DEFAULTS",
    "MAX_FINAL_SETTLE_STEPS",
    "MAX_POLICY_STEPS",
    "PLUGIN",
    "TicTacToePlugin",
]
