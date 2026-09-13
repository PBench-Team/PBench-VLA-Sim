"""Task-independent SO101 control and MuJoCo stepping primitives."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from so101_sim_robot.protocol.contracts import validate_actions
from so101_sim_robot.protocol.telemetry import timing_summary, utc_now

PHYSICS_STEPS_PER_ACTION = 40  # 25 Hz actions at the required 1 ms timestep.
INITIAL_SETTLE_PHYSICS_STEPS = 250


def derive_inference_seed(root_seed: int, episode_id: str, chunk_index: int) -> int:
    payload = f"{int(root_seed)}\0{episode_id}\0{int(chunk_index)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def apply_action_ema(
    action: np.ndarray,
    previous: np.ndarray,
    alpha: float,
) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64).reshape(6)
    previous = np.asarray(previous, dtype=np.float64).reshape(6)
    if not np.isfinite(action).all() or not np.isfinite(previous).all():
        raise ValueError("EMA inputs must contain only finite values")
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("action_ema_alpha must be finite and in (0, 1]")
    result = action.copy()
    result[:5] = alpha * action[:5] + (1.0 - alpha) * previous[:5]
    return result


def advance_physics(model: Any, data: Any, steps: int) -> None:
    import mujoco

    for _ in range(steps):
        mujoco.mj_step(model, data)


__all__ = [
    "INITIAL_SETTLE_PHYSICS_STEPS",
    "PHYSICS_STEPS_PER_ACTION",
    "advance_physics",
    "apply_action_ema",
    "derive_inference_seed",
    "timing_summary",
    "utc_now",
    "validate_actions",
]
