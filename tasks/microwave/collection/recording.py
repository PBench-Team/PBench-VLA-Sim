"""Causal Microwave state snapshots and successful-attempt rendering."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import mujoco
import numpy as np

from tasks.common.cadence import (
    CONTROL_TICKS_PER_SAMPLE,
    DATASET_FPS,
)
from tasks.common.eef_pose import EefPoseHelper, unwrap_rpy
from tasks.common.recorder import StepRecord
from tasks.microwave.catalog import MicrowaveTaskSpec
from tasks.microwave.probe import ProbeRecorder
from tasks.microwave.success import JOINT_BY_TASK, evaluate_task, joint_position

RECORDING_MODE = "causal_pre_step_state_snapshot_offline_render"
OBSERVATION_ACTION_ALIGNMENT = "pre_step_observation_with_pending_control"
EEF_ROTATION_CONTINUITY = "episode_unwrapped_euler_rpy"
RENDER_STATE_FIELDS = (
    "geom_xpos",
    "geom_xmat",
    "site_xpos",
    "site_xmat",
    "cam_xpos",
    "cam_xmat",
    "light_xpos",
    "light_xdir",
)


@dataclass(frozen=True)
class StepSnapshot:
    """One lightweight sample from the sole dynamic execution."""

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    time: float
    observation_state: np.ndarray
    action: np.ndarray
    eef_state: np.ndarray
    eef_action: np.ndarray
    stage: str
    tcp_pos: list[float]
    target_pos: list[float]
    env_success: bool
    effective_success: bool
    metrics: dict[str, float]
    render_state: dict[str, np.ndarray] = field(default_factory=dict)


class DatasetSnapshotRecorder(ProbeRecorder):
    """Run the frozen S2 diagnostics while capturing 25 Hz dataset samples."""

    def __init__(
        self,
        env: Any,
        spec: MicrowaveTaskSpec,
        *,
        every: int = CONTROL_TICKS_PER_SAMPLE,
    ) -> None:
        if every <= 0:
            raise ValueError("snapshot interval must be positive")
        super().__init__(env.model, None, save_individual_views=False)
        self.env = env
        self.spec = spec
        self.every = every
        self.records: list[StepSnapshot] = []
        self.arm: Any | None = None
        self.eef_pose: EefPoseHelper | None = None
        self.previous_eef_state_rpy: np.ndarray | None = None
        self.previous_eef_action_rpy: np.ndarray | None = None
        self.initial_position = (
            joint_position(env, JOINT_BY_TASK[spec.task_id])
            if not spec.is_long_horizon and spec.task_id in JOINT_BY_TASK
            else None
        )

    def bind_arm(self, arm: Any) -> None:
        self.arm = arm
        self.eef_pose = EefPoseHelper(self.env.model, arm)

    def _instantaneous_success(self) -> bool:
        if self.spec.is_long_horizon:
            return False
        try:
            return bool(
                evaluate_task(
                    self.env,
                    self.spec,
                    initial_position=self.initial_position,
                )["success"]
            )
        except (KeyError, ValueError):
            return False

    def before_step(self, data: mujoco.MjData) -> None:
        """Pair the current observation with the control about to be applied."""
        if self.control_frames % self.every:
            return
        if self.arm is None or self.eef_pose is None:
            raise RuntimeError("snapshot recorder must be bound to the expert arm")
        observation = data.qpos[self.arm.qadr].astype(np.float32).copy()
        action = data.ctrl[self.arm.aids].astype(np.float32).copy()
        eef_state = self.eef_pose.pose_from_joints(data, observation)
        eef_action = self.eef_pose.pose_from_joints(data, action)
        if self.previous_eef_state_rpy is not None:
            eef_state[3:6] = unwrap_rpy(eef_state[3:6], self.previous_eef_state_rpy)
        if self.previous_eef_action_rpy is not None:
            eef_action[3:6] = unwrap_rpy(eef_action[3:6], self.previous_eef_action_rpy)
        self.previous_eef_state_rpy = eef_state[3:6].copy()
        self.previous_eef_action_rpy = eef_action[3:6].copy()
        success = self._instantaneous_success()
        self.records.append(
            StepSnapshot(
                qpos=data.qpos.copy(),
                qvel=data.qvel.copy(),
                ctrl=data.ctrl.copy(),
                time=float(data.time),
                observation_state=observation,
                action=action,
                eef_state=eef_state,
                eef_action=eef_action,
                stage=self.stage,
                tcp_pos=[float(value) for value in data.site_xpos[self.arm.tcp]],
                target_pos=[0.0, 0.0, 0.0],
                env_success=success,
                effective_success=success,
                metrics={
                    "reward": float(success),
                    "door_angle_rad": joint_position(
                        self.env, "microwave_right_door_joint"
                    ),
                    "drawer_extension_m": joint_position(
                        self.env, "microwave_drawer_joint"
                    ),
                    "lever_angle_rad": joint_position(
                        self.env, "microwave_lever_joint"
                    ),
                },
                render_state={
                    name: getattr(data, name).copy() for name in RENDER_STATE_FIELDS
                },
            )
        )

    def capture(self, data: mujoco.MjData) -> None:
        """Keep the S2 post-step diagnostics on every 50 Hz control tick."""
        super().capture(data)

    def finalize(self, *, success: bool) -> None:
        """Attach the authoritative expert outcome to the terminal sample."""
        if not self.records:
            return
        final = self.records[-1]
        metrics = dict(final.metrics)
        metrics["reward"] = float(success)
        self.records[-1] = replace(
            final,
            env_success=success,
            effective_success=success,
            metrics=metrics,
        )


def materialize_step_records(
    env: Any,
    snapshots: tuple[StepSnapshot, ...] | list[StepSnapshot],
) -> list[StepRecord]:
    """Render accepted snapshots without replaying controls or physics."""
    saved = (
        env.data.qpos.copy(),
        env.data.qvel.copy(),
        env.data.ctrl.copy(),
        float(env.data.time),
    )
    records: list[StepRecord] = []
    try:
        for snapshot in snapshots:
            env.data.qpos[:] = snapshot.qpos
            env.data.qvel[:] = snapshot.qvel
            env.data.ctrl[:] = snapshot.ctrl
            env.data.time = snapshot.time
            mujoco.mj_forward(env.model, env.data)
            for name, value in snapshot.render_state.items():
                getattr(env.data, name)[:] = value
            images = env.render_cameras()
            records.append(
                StepRecord(
                    observation_state=snapshot.observation_state.copy(),
                    action=snapshot.action.copy(),
                    eef_state=snapshot.eef_state.copy(),
                    eef_action=snapshot.eef_action.copy(),
                    wrist_image=images["wrist_camera"],
                    left_rear_image=images["overhead_left_camera"],
                    right_rear_image=images["overhead_right_camera"],
                    stage=snapshot.stage,
                    tcp_pos=list(snapshot.tcp_pos),
                    target_pos=list(snapshot.target_pos),
                    env_success=snapshot.env_success,
                    effective_success=snapshot.effective_success,
                    metrics=dict(snapshot.metrics),
                )
            )
        return records
    finally:
        env.data.qpos[:], env.data.qvel[:], env.data.ctrl[:] = saved[:3]
        env.data.time = saved[3]
        mujoco.mj_forward(env.model, env.data)


__all__ = [
    "CONTROL_TICKS_PER_SAMPLE",
    "DATASET_FPS",
    "EEF_ROTATION_CONTINUITY",
    "OBSERVATION_ACTION_ALIGNMENT",
    "RECORDING_MODE",
    "DatasetSnapshotRecorder",
    "StepSnapshot",
    "materialize_step_records",
]
