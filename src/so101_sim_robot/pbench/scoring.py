"""PBench process tracking, terminal scoring, and the plain joint withdrawal."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from so101_sim_robot.simulation.control import (
    advance_physics,
    frames_for_25hz_duration,
    physics_steps_per_action,
)

DEBOUNCE_FRAMES = 3
HOME_HOLD_FRAMES = 25
AUTO_HOME_MAX_DELTA_RAD = 0.02
AUTO_HOME_FOLLOW_FRAMES = 250
FOREIGN_BREAD_CONTACT_HOLD_FRAMES = 25
FOREIGN_BREAD_UNSEATED_FRAMES = DEBOUNCE_FRAMES


@dataclass
class _NodeState:
    node: dict[str, Any]
    prompt_id: str
    consecutive_frames: int = 0
    first_frame: int | None = None
    diagnostic: dict[str, Any] | None = None
    grasp_baseline_z_m: float | None = None
    preconditioned: bool = False
    terminal_satisfied: bool | None = None
    penalties: dict[str, float] = field(default_factory=dict)

    @property
    def latched(self) -> bool:
        if self.node["kind"] == "grasp":
            return self.first_frame is not None
        if self.node.get("terminal_only"):
            return self.terminal_satisfied is True
        return self.first_frame is not None and self.terminal_satisfied is True

    @property
    def multiplier(self) -> float:
        return float(math.prod(self.penalties.values()))

    def evaluation_node(self) -> dict[str, Any]:
        result = dict(self.node)
        if self.grasp_baseline_z_m is not None:
            result["grasp_baseline_z_m"] = self.grasp_baseline_z_m
        return result


class MilestoneTracker:
    """Track process events and score persistent nodes at prompt termination."""

    def __init__(
        self, prompts: Sequence[Mapping[str, Any]], *, control_hz: int = 25
    ) -> None:
        self.debounce_frames = frames_for_25hz_duration(
            DEBOUNCE_FRAMES, control_hz
        )
        self._states = {
            node["id"]: _NodeState(dict(node), str(prompt["id"]))
            for prompt in prompts
            for node in prompt["nodes"]
        }

    def is_latched(self, node_id: str) -> bool:
        return self._states[node_id].latched

    def bind_target(self, node_ids: Sequence[str], target: str) -> None:
        for node_id in node_ids:
            self._states[node_id].node["target"] = target

    def _active(self, state: _NodeState, prompt_id: str) -> bool:
        return bool(
            state.prompt_id == prompt_id or state.node.get("scoring_window") == "trial"
        )

    def start_trial(self, object_height: Callable[[str], float]) -> None:
        for state in self._states.values():
            if (
                state.node["kind"] == "grasp"
                and state.node.get("scoring_window") == "trial"
            ):
                state.grasp_baseline_z_m = float(object_height(state.node["target"]))

    def start_prompt(
        self,
        prompt_id: str,
        evaluate: Callable[[Mapping[str, Any]], tuple[bool, dict[str, Any]]],
        object_height: Callable[[str], float],
    ) -> None:
        for state in self._states.values():
            if not self._active(state, prompt_id) or state.latched:
                continue
            state.consecutive_frames = 0
            if (
                state.prompt_id == prompt_id
                and state.node["kind"] == "grasp"
                and state.grasp_baseline_z_m is None
            ):
                state.grasp_baseline_z_m = float(object_height(state.node["target"]))
            if state.prompt_id == prompt_id and state.node["kind"] == "mechanism":
                success, diagnostic = evaluate(state.evaluation_node())
                if success:
                    state.preconditioned = True
                    state.diagnostic = {
                        **diagnostic,
                        "reason": "target_satisfied_at_prompt_start",
                    }

    def observe(
        self,
        prompt_id: str,
        frame: int,
        evaluate: Callable[[Mapping[str, Any]], tuple[bool, dict[str, Any]]],
    ) -> None:
        for state in self._states.values():
            node = state.node
            if (
                not self._active(state, prompt_id)
                or state.preconditioned
                or node.get("terminal_only")
                or (node["kind"] == "grasp" and state.latched)
            ):
                continue
            if not all(self._states[item].latched for item in node["depends_on"]):
                state.consecutive_frames = 0
                continue
            success, diagnostic = evaluate(state.evaluation_node())
            state.diagnostic = diagnostic
            state.consecutive_frames = state.consecutive_frames + 1 if success else 0
            if (
                state.first_frame is None
                and state.consecutive_frames >= self.debounce_frames
            ):
                state.first_frame = frame - self.debounce_frames + 1

    def finish_prompt(
        self,
        prompt_id: str,
        frame: int,
        evaluate: Callable[[Mapping[str, Any]], tuple[bool, dict[str, Any]]],
    ) -> None:
        for state in self._states.values():
            node = state.node
            if state.prompt_id != prompt_id or state.preconditioned:
                continue
            if node["kind"] == "grasp":
                continue
            if not all(self._states[item].latched for item in node["depends_on"]):
                state.terminal_satisfied = False
                continue
            success, diagnostic = evaluate(state.evaluation_node())
            state.diagnostic = diagnostic
            if node["kind"] == "remain_on_desk":
                # 1-3 的 0.4 分只由 policy-home / 触碰惩罚决定；桌面物理状态仅作诊断。
                success = True
            state.terminal_satisfied = success
            if success and node.get("terminal_only") and state.first_frame is None:
                state.first_frame = frame

    def node_ids(self, prompt_id: str, kinds: set[str] | None = None) -> list[str]:
        return [
            node_id
            for node_id, state in self._states.items()
            if state.prompt_id == prompt_id
            and (kinds is None or state.node["kind"] in kinds)
        ]

    def targets(self, prompt_id: str, kinds: set[str] | None = None) -> set[str]:
        return {
            str(self._states[node_id].node["target"])
            for node_id in self.node_ids(prompt_id, kinds)
            if "target" in self._states[node_id].node
        }

    def apply_penalty(
        self,
        node_ids: Sequence[str],
        penalty_id: str,
        factor: float,
    ) -> None:
        for node_id in node_ids:
            self._states[node_id].penalties.setdefault(penalty_id, factor)

    def apply_order_penalty(self, prompt_id: str) -> dict[str, Any] | None:
        ordered = [
            state
            for state in self._states.values()
            if state.prompt_id == prompt_id and "order_index" in state.node
        ]
        if not ordered:
            return None
        latched = [state for state in ordered if state.latched]
        actual = sorted(
            latched,
            key=lambda state: (state.first_frame, state.node["order_index"]),
        )
        canonical = sorted(latched, key=lambda state: state.node["order_index"])
        first_mismatch = next(
            (
                index
                for index, (actual_state, canonical_state) in enumerate(
                    zip(actual, canonical, strict=True)
                )
                if actual_state.node["id"] != canonical_state.node["id"]
            ),
            None,
        )
        penalized: list[str] = []
        if first_mismatch is not None:
            penalized = [state.node["id"] for state in canonical[first_mismatch:]]
            self.apply_penalty(penalized, "toaster_order", 0.5)
        return {
            "actual": [state.node["id"] for state in actual],
            "canonical": [state.node["id"] for state in canonical],
            "first_mismatch_index": first_mismatch,
            "penalized_nodes": penalized,
        }

    @property
    def score(self) -> float:
        return float(
            sum(
                float(state.node["weight"]) * state.multiplier
                for state in self._states.values()
                if state.latched
            )
        )

    def result(self) -> list[dict[str, Any]]:
        return [
            {
                "id": state.node["id"],
                "kind": state.node["kind"],
                "weight": float(state.node["weight"]),
                "depends_on": list(state.node["depends_on"]),
                "latched": state.latched,
                "first_frame": state.first_frame,
                "diagnostic": state.diagnostic,
                "penalties": list(state.penalties),
                "multiplier": state.multiplier,
                "awarded": (
                    float(state.node["weight"]) * state.multiplier
                    if state.latched
                    else 0.0
                ),
                "order_index": state.node.get("order_index"),
                "grasp_baseline_z_m": state.grasp_baseline_z_m,
                "preconditioned": state.preconditioned,
                "terminal_satisfied": state.terminal_satisfied,
            }
            for state in self._states.values()
        ]


class PenaltyTracker:
    """Track PBench touch latches, 1-3 home-return, and prompt-local order penalties."""

    def __init__(
        self,
        task_id: str,
        prompts: Sequence[Mapping[str, Any]],
        milestones: MilestoneTracker,
        *,
        control_hz: int = 25,
    ) -> None:
        self.task_id = task_id
        self._first_prompt_id = str(prompts[0]["id"])
        self._milestones = milestones
        self._foreign_bread_contact_hold_frames = frames_for_25hz_duration(
            FOREIGN_BREAD_CONTACT_HOLD_FRAMES, control_hz
        )
        self._foreign_bread_unseated_frames = frames_for_25hz_duration(
            FOREIGN_BREAD_UNSEATED_FRAMES, control_hz
        )
        self._states = {
            str(prompt["id"]): {
                "touch_latches": {},
                "toaster_order": None,
                "toaster_foreign_bread": None,
                "blue_cube_touched": None,
                "not_policy_home": None,
                "microwave_early_tiramisu": None,
            }
            for prompt in prompts
        }
        self._foreign_breads: dict[str, set[str]] = {}

    @staticmethod
    def _touch_result(frame: int, diagnostic: Mapping[str, Any]) -> dict[str, Any]:
        return {"first_frame": frame, "diagnostic": dict(diagnostic)}

    def _penalize_foreign_bread(
        self,
        prompt_id: str,
        bread: str,
        frame: int,
        diagnostic: Mapping[str, Any],
        reason: str,
    ) -> None:
        state = self._states[prompt_id]
        foreign_state = state["toaster_foreign_bread"]
        record = foreign_state["breads"][bread]
        if reason not in record["reasons"]:
            record["reasons"].append(reason)
        if bread in foreign_state["penalized_breads"]:
            return
        foreign_state["penalized_breads"].append(bread)
        value = self._touch_result(frame, diagnostic)
        foreign_state["touched_breads"][bread] = value
        state["touch_latches"][f"toaster_foreign_bread:{bread}"] = value
        self._milestones.apply_penalty(
            self._milestones.node_ids(prompt_id, {"grasp", "place"}),
            "toaster_foreign_bread",
            0.5,
        )

    def begin_prompt(self, prompt_id: str, scene: Any) -> None:
        if not self.task_id.startswith("2-"):
            return
        targets = self._milestones.targets(prompt_id, {"grasp", "place"})
        self._foreign_breads[prompt_id] = set(scene.bread_ids()) - targets
        breads = {}
        for bread in self._foreign_breads[prompt_id]:
            position = np.asarray(scene.object_position(bread), dtype=float).tolist()
            occupied = list(scene.bread_occupied_seats(bread))
            start_seat = occupied[0] if occupied else None
            breads[bread] = {
                "start_position_m": position,
                "position_m": list(position),
                "displacement_m": 0.0,
                "start_seat": start_seat,
                "seat": start_seat,
                "occupied_seats": occupied,
                "consecutive_contact_frames": 0,
                "max_consecutive_contact_frames": 0,
                "consecutive_unseated_frames": 0,
                "first_contact_frame": None,
                "contact_hold_frame": None,
                "left_seat_frame": None,
                "reasons": [],
                "last_contact_diagnostic": None,
            }
        self._states[prompt_id]["toaster_foreign_bread"] = {
            "targets": sorted(targets),
            "foreign_breads": sorted(self._foreign_breads[prompt_id]),
            "contact_hold_frames": self._foreign_bread_contact_hold_frames,
            "unseated_frames": self._foreign_bread_unseated_frames,
            "breads": breads,
            "penalized_breads": [],
            "touched_breads": {},
        }

    def observe(self, prompt_id: str, frame: int, scene: Any) -> None:
        state = self._states[prompt_id]
        if self.task_id == "1-3" and state["blue_cube_touched"] is None:
            touched, diagnostic = scene.touched("blue_cube")
            if touched:
                value = self._touch_result(frame, diagnostic)
                state["blue_cube_touched"] = value
                state["touch_latches"]["blue_cube_touched"] = value
                self._milestones.apply_penalty(
                    ("blue_cube_remains",), "blue_cube_touched", 0.0
                )

        if self.task_id.startswith("2-"):
            foreign_state = state["toaster_foreign_bread"]
            for bread in self._foreign_breads.get(prompt_id, ()):
                record = foreign_state["breads"][bread]
                position = np.asarray(scene.object_position(bread), dtype=float)
                start = np.asarray(record["start_position_m"], dtype=float)
                displacement = float(np.linalg.norm(position - start))
                record["position_m"] = position.tolist()
                record["displacement_m"] = displacement
                touched, diagnostic = scene.touched(bread)
                if touched:
                    record["consecutive_contact_frames"] += 1
                    record["last_contact_diagnostic"] = dict(diagnostic)
                    if record["first_contact_frame"] is None:
                        record["first_contact_frame"] = frame
                    record["max_consecutive_contact_frames"] = max(
                        int(record["max_consecutive_contact_frames"]),
                        int(record["consecutive_contact_frames"]),
                    )
                else:
                    record["consecutive_contact_frames"] = 0
                if (
                    record["consecutive_contact_frames"]
                    >= self._foreign_bread_contact_hold_frames
                ):
                    record["contact_hold_frame"] = frame
                    self._penalize_foreign_bread(
                        prompt_id, bread, frame, diagnostic, "sustained_contact"
                    )
                start_seat = record["start_seat"]
                occupied = list(scene.bread_occupied_seats(bread))
                record["occupied_seats"] = occupied
                record["seat"] = occupied[0] if occupied else None
                left_start_seat = False
                if start_seat is None or start_seat in occupied:
                    record["consecutive_unseated_frames"] = 0
                elif occupied:
                    record["consecutive_unseated_frames"] = 0
                    left_start_seat = True
                else:
                    record["consecutive_unseated_frames"] += 1
                    left_start_seat = (
                        record["consecutive_unseated_frames"]
                        >= self._foreign_bread_unseated_frames
                    )
                if left_start_seat:
                    record["left_seat_frame"] = frame
                    self._penalize_foreign_bread(
                        prompt_id,
                        bread,
                        frame,
                        record["last_contact_diagnostic"] or {"target": bread},
                        "left_start_seat",
                    )

        if (
            self.task_id.startswith("3-")
            and prompt_id == self._first_prompt_id
            and state["microwave_early_tiramisu"] is None
        ):
            touched, diagnostic = scene.touched("tiramisu")
            if touched:
                value = self._touch_result(frame, diagnostic)
                state["microwave_early_tiramisu"] = value
                state["touch_latches"]["microwave_early_tiramisu"] = value
                self._milestones.apply_penalty(
                    ("tiramisu_grasp", "tiramisu_place"),
                    "microwave_early_tiramisu",
                    0.5,
                )

    def finish_prompt(
        self, prompt_id: str, *, termination: str | None = None
    ) -> None:
        state = self._states[prompt_id]
        state["toaster_order"] = self._milestones.apply_order_penalty(prompt_id)
        if self.task_id != "1-3":
            return
        if termination == "policy_returned_home":
            return
        state["not_policy_home"] = {
            "termination": termination,
            "required": "policy_returned_home",
        }
        self._milestones.apply_penalty(
            ("blue_cube_remains",), "not_policy_home", 0.0
        )

    def result(self, prompt_id: str) -> dict[str, Any]:
        return deepcopy(self._states[prompt_id])


@dataclass
class HomeTracker:
    tolerances_rad: np.ndarray
    hold_frames: int = HOME_HOLD_FRAMES
    left_home: bool = False
    consecutive_home_frames: int = 0
    max_error_rad: np.ndarray = field(
        default_factory=lambda: np.zeros(6, dtype=np.float64)
    )

    def __post_init__(self) -> None:
        self.tolerances_rad = np.asarray(self.tolerances_rad, dtype=np.float64).reshape(
            6
        )
        if np.any(~np.isfinite(self.tolerances_rad)) or np.any(
            self.tolerances_rad <= 0
        ):
            raise ValueError("home tolerances must be six finite positive radians")
        if self.hold_frames < 1:
            raise ValueError("home hold frames must be positive")

    def observe(self, qpos: Sequence[float], home: Sequence[float]) -> bool:
        error = np.abs(
            np.asarray(qpos, dtype=np.float64) - np.asarray(home, dtype=np.float64)
        )
        self.max_error_rad = np.maximum(self.max_error_rad, error)
        inside = bool(np.all(error <= self.tolerances_rad))
        if not inside:
            self.left_home = True
        if self.left_home and inside:
            self.consecutive_home_frames += 1
        else:
            self.consecutive_home_frames = 0
        return self.consecutive_home_frames >= self.hold_frames

    def diagnostic(self) -> dict[str, Any]:
        return {
            "left_home": self.left_home,
            "consecutive_home_frames": self.consecutive_home_frames,
            "required_hold_frames": self.hold_frames,
            "tolerances_rad": self.tolerances_rad.tolist(),
            "max_error_rad": self.max_error_rad.tolist(),
        }


def smoothstep_commands(
    start: Sequence[float],
    target: Sequence[float],
    max_delta_rad: float = AUTO_HOME_MAX_DELTA_RAD,
) -> tuple[np.ndarray, ...]:
    start_array = np.asarray(start, dtype=np.float64).reshape(6)
    target_array = np.asarray(target, dtype=np.float64).reshape(6)
    if not math.isfinite(max_delta_rad) or max_delta_rad <= 0:
        raise ValueError("max_delta_rad must be finite and positive")
    distance = float(np.max(np.abs(target_array - start_array)))
    steps = max(1, math.ceil(1.5 * distance / max_delta_rad))
    while True:
        values = []
        for index in range(1, steps + 1):
            t = index / steps
            blend = t * t * (3.0 - 2.0 * t)
            values.append(start_array + blend * (target_array - start_array))
        previous = start_array
        largest = 0.0
        for value in values:
            largest = max(largest, float(np.max(np.abs(value - previous))))
            previous = value
        if largest <= max_delta_rad + 1e-12:
            return tuple(values)
        steps += 1


# The home pose the contact-release probes were calibrated on (ROBOT_INITIAL_QPOS_RAD before
# 2026-11-03), frozen so later home changes do not move the regression baselines.
WITHDRAWAL_PROBE_TARGET_RAD = np.array([0.0, -1.7453292519943224, 1.59, 1.05, 0.0, -0.1745])


def joint_withdrawal(
    scene: Any,
    home: Sequence[float],
    tolerances_rad: Sequence[float],
    *,
    control_hz: int = 25,
    start_tick: int = 0,
    capture: Callable[[], None] | None = None,
    on_command: Callable[[np.ndarray], None] | None = None,
    step: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Plain smoothstep joint move to ``home``, then follow until held.

    This was the runner auto-home up to result schema v3.  It ignores contacts, which makes it the
    probe for contact-release regressions (toward ``WITHDRAWAL_PROBE_TARGET_RAD``); the runner now
    uses ``home_return.auto_home``.
    """
    home_array = np.asarray(home, dtype=np.float64).reshape(6)
    hold_frames = frames_for_25hz_duration(HOME_HOLD_FRAMES, control_hz)
    follow_limit = frames_for_25hz_duration(AUTO_HOME_FOLLOW_FRAMES, control_hz)
    max_delta_rad = AUTO_HOME_MAX_DELTA_RAD * 25.0 / control_hz
    tracker = HomeTracker(np.asarray(tolerances_rad), hold_frames=hold_frames)
    tracker.left_home = True
    interpolation_frames = 0
    follow_frames = 0
    for command in smoothstep_commands(
        scene.arm.qpos(), home_array, max_delta_rad=max_delta_rad
    ):
        scene.data.ctrl[scene.arm.aids] = np.clip(command, scene.arm.lo, scene.arm.hi)
        if on_command is not None:
            on_command(command.copy())
        physics_steps = physics_steps_per_action(
            control_hz, start_tick + interpolation_frames
        )
        if step is None:
            advance_physics(scene.model, scene.data, physics_steps)
        else:
            step(physics_steps)
        interpolation_frames += 1
        if capture is not None:
            capture()
        tracker.observe(scene.arm.qpos(), home_array)
    while (
        tracker.consecutive_home_frames < hold_frames
        and follow_frames < follow_limit
    ):
        scene.data.ctrl[scene.arm.aids] = np.clip(
            home_array, scene.arm.lo, scene.arm.hi
        )
        if on_command is not None:
            on_command(home_array.copy())
        physics_steps = physics_steps_per_action(
            control_hz, start_tick + interpolation_frames + follow_frames
        )
        if step is None:
            advance_physics(scene.model, scene.data, physics_steps)
        else:
            step(physics_steps)
        follow_frames += 1
        if capture is not None:
            capture()
        tracker.observe(scene.arm.qpos(), home_array)
    return {
        "success": tracker.consecutive_home_frames >= hold_frames,
        "interpolation_frames": interpolation_frames,
        "follow_frames": follow_frames,
        "max_command_delta_rad": max_delta_rad,
        "control_hz": control_hz,
        "home": tracker.diagnostic(),
    }


__all__ = [
    "AUTO_HOME_MAX_DELTA_RAD",
    "DEBOUNCE_FRAMES",
    "FOREIGN_BREAD_CONTACT_HOLD_FRAMES",
    "FOREIGN_BREAD_UNSEATED_FRAMES",
    "HOME_HOLD_FRAMES",
    "WITHDRAWAL_PROBE_TARGET_RAD",
    "HomeTracker",
    "MilestoneTracker",
    "PenaltyTracker",
    "joint_withdrawal",
    "smoothstep_commands",
]
