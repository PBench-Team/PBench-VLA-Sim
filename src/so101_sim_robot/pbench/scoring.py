"""PBench milestone latching and home-return control."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from so101_sim_robot.simulation.control import PHYSICS_STEPS_PER_ACTION, advance_physics

DEBOUNCE_FRAMES = 3
HOME_HOLD_FRAMES = 25
AUTO_HOME_MAX_DELTA_RAD = 0.02
AUTO_HOME_FOLLOW_FRAMES = 250


@dataclass
class _NodeState:
    node: dict[str, Any]
    consecutive_frames: int = 0
    first_frame: int | None = None
    diagnostic: dict[str, Any] | None = None

    @property
    def latched(self) -> bool:
        return self.first_frame is not None


class MilestoneTracker:
    """Latch score nodes once their dependency graph and debounce pass."""

    def __init__(self, prompts: Sequence[Mapping[str, Any]]) -> None:
        nodes = [dict(node) for prompt in prompts for node in prompt["nodes"]]
        self._states = {node["id"]: _NodeState(node) for node in nodes}

    def observe(
        self,
        nodes: Sequence[Mapping[str, Any]],
        frame: int,
        evaluate: Callable[[Mapping[str, Any]], tuple[bool, dict[str, Any]]],
    ) -> None:
        for node in nodes:
            state = self._states[node["id"]]
            if state.latched or node.get("terminal_only"):
                continue
            if not all(self._states[item].latched for item in node["depends_on"]):
                state.consecutive_frames = 0
                continue
            success, diagnostic = evaluate(node)
            state.diagnostic = diagnostic
            state.consecutive_frames = state.consecutive_frames + 1 if success else 0
            if state.consecutive_frames >= DEBOUNCE_FRAMES:
                state.first_frame = frame - DEBOUNCE_FRAMES + 1

    def finish_prompt(
        self,
        nodes: Sequence[Mapping[str, Any]],
        frame: int,
        evaluate: Callable[[Mapping[str, Any]], tuple[bool, dict[str, Any]]],
    ) -> None:
        for node in nodes:
            state = self._states[node["id"]]
            if state.latched or not node.get("terminal_only"):
                continue
            if not all(self._states[item].latched for item in node["depends_on"]):
                continue
            success, diagnostic = evaluate(node)
            state.diagnostic = diagnostic
            if success:
                state.first_frame = frame

    @property
    def score(self) -> float:
        return float(
            sum(
                float(state.node["weight"])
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
            }
            for state in self._states.values()
        ]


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


def auto_home(
    scene: Any,
    home: Sequence[float],
    tolerances_rad: Sequence[float],
    *,
    capture: Callable[[], None] | None = None,
    on_command: Callable[[np.ndarray], None] | None = None,
) -> dict[str, Any]:
    home_array = np.asarray(home, dtype=np.float64).reshape(6)
    tracker = HomeTracker(np.asarray(tolerances_rad), hold_frames=HOME_HOLD_FRAMES)
    tracker.left_home = True
    interpolation_frames = 0
    follow_frames = 0
    for command in smoothstep_commands(scene.arm.qpos(), home_array):
        scene.data.ctrl[scene.arm.aids] = np.clip(command, scene.arm.lo, scene.arm.hi)
        if on_command is not None:
            on_command(command.copy())
        advance_physics(scene.model, scene.data, PHYSICS_STEPS_PER_ACTION)
        interpolation_frames += 1
        if capture is not None:
            capture()
        tracker.observe(scene.arm.qpos(), home_array)
    while (
        tracker.consecutive_home_frames < HOME_HOLD_FRAMES
        and follow_frames < AUTO_HOME_FOLLOW_FRAMES
    ):
        scene.data.ctrl[scene.arm.aids] = np.clip(
            home_array, scene.arm.lo, scene.arm.hi
        )
        if on_command is not None:
            on_command(home_array.copy())
        advance_physics(scene.model, scene.data, PHYSICS_STEPS_PER_ACTION)
        follow_frames += 1
        if capture is not None:
            capture()
        tracker.observe(scene.arm.qpos(), home_array)
    return {
        "success": tracker.consecutive_home_frames >= HOME_HOLD_FRAMES,
        "interpolation_frames": interpolation_frames,
        "follow_frames": follow_frames,
        "max_command_delta_rad": AUTO_HOME_MAX_DELTA_RAD,
        "home": tracker.diagnostic(),
    }


__all__ = [
    "AUTO_HOME_MAX_DELTA_RAD",
    "DEBOUNCE_FRAMES",
    "HOME_HOLD_FRAMES",
    "HomeTracker",
    "MilestoneTracker",
    "auto_home",
    "smoothstep_commands",
]
