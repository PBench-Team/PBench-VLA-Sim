"""Execute a retargeted real clip in the simulator and score it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from tasks.common.arm import JOINTS, SUBSTEPS
from tasks.toaster.catalog import TaskSpec, get_task
from tasks.toaster.replay.clips import RealClip, clip_for
from tasks.toaster.replay.retarget import retarget_clip
from tasks.toaster.success import capture_task_state, evaluate_task

if TYPE_CHECKING:
    from tasks.toaster.environment import ToasterEnv

SETTLE_FRAMES = 25
FINAL_SETTLE_FRAMES = 60
MAX_JOINT_DELTA_PER_FRAME_RAD = 0.02


@dataclass
class ReplayResult:
    success: bool
    task_id: str
    layout_id: int
    episode: int
    failure_reason: str | None
    control_frames: int
    diagnostics: dict[str, float]
    evaluation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "task_id": self.task_id,
            "layout_id": self.layout_id,
            "episode": self.episode,
            "failure_reason": self.failure_reason,
            "control_frames": self.control_frames,
            "diagnostics": self.diagnostics,
            "evaluation": self.evaluation,
        }


def _ramp(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Smooth joint-space bridge, paced by the slowest joint."""

    span = float(np.max(np.abs(end - start)))
    frames = max(int(np.ceil(span / MAX_JOINT_DELTA_PER_FRAME_RAD)), 1)
    blend = np.linspace(0.0, 1.0, frames + 1)[1:]
    blend = blend * blend * (3.0 - 2.0 * blend)
    return start + blend[:, None] * (end - start)


def build_targets(clip: RealClip, env: "ToasterEnv") -> tuple[np.ndarray, dict[str, float]]:
    """Home -> real clip -> home, at the simulator's control rate."""

    targets, diagnostics = retarget_clip(clip, env.scene, env.model, env.data)
    home = np.asarray(env.initial_qpos(), dtype=float)
    return (
        np.vstack([_ramp(home, targets[0]), targets, _ramp(targets[-1], home)]),
        diagnostics,
    )


def replay_task(
    env: "ToasterEnv",
    spec: TaskSpec | str,
    *,
    clip: RealClip | None = None,
    recorder: Any | None = None,
) -> ReplayResult:
    """Replay the reference real trajectory for one task and evaluate the result."""

    spec = get_task(spec) if isinstance(spec, str) else spec
    from tasks.toaster.layout import layout_id_for_scene

    layout_id = layout_id_for_scene(env.scene)
    clip = clip or clip_for(layout_id, spec.task_id)

    model, data = env.model, env.data
    actuators = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS]
    )
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    qpos_adr = np.array([model.jnt_qposadr[j] for j in joints])
    control_range = model.actuator_ctrlrange[actuators]

    targets, diagnostics = build_targets(clip, env)
    targets = np.clip(targets, control_range[:, 0], control_range[:, 1])

    env.reset()
    data.qpos[qpos_adr] = env.initial_qpos()
    data.qvel[:] = 0.0
    data.ctrl[actuators] = env.initial_qpos()
    mujoco.mj_forward(model, data)
    initial_state = capture_task_state(env)

    def advance() -> None:
        if recorder is not None and hasattr(recorder, "before_step"):
            recorder.before_step(data)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
        if recorder is not None:
            recorder.capture(data)

    if recorder is not None and hasattr(recorder, "set_stage"):
        recorder.set_stage("replay", target=None, step_index=None)
    for _ in range(SETTLE_FRAMES):
        advance()
    for target in targets:
        data.ctrl[actuators] = target
        advance()
    for _ in range(FINAL_SETTLE_FRAMES):
        advance()

    evaluation = evaluate_task(
        env,
        spec,
        initial_state=initial_state,
        completed_steps=spec.steps,
        robot_home_qpos_rad=env.initial_qpos(),
    )
    return ReplayResult(
        success=bool(evaluation["success"]),
        task_id=spec.task_id,
        layout_id=layout_id,
        episode=clip.episode,
        failure_reason=evaluation["failure_reason"],
        control_frames=int(len(targets)),
        diagnostics={k: round(v, 3) for k, v in diagnostics.items()},
        evaluation=evaluation,
    )


__all__ = ["ReplayResult", "build_targets", "replay_task"]
