"""Causal 30 Hz state snapshots and offline three-camera rendering."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from tasks.common.cadence import (
    ACTION_HOLD_CONTROL_TICKS,
    CONTROL_TICKS_PER_SAMPLE,
    DATASET_FPS,
)
from tasks.common.eef_pose import EefPoseHelper, unwrap_rpy
from tasks.common.recorder import StepRecord
from tasks.tic_tac_toe.expert.probe import S2Recorder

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


class DatasetSnapshotRecorder(S2Recorder):
    """Record dataset samples while retaining the task-local S2 hard gates."""

    def __init__(self, env, *, every: int = CONTROL_TICKS_PER_SAMPLE) -> None:
        super().__init__(env, output_path=None, every=every)
        self.records: list[StepSnapshot] = []
        self.target = np.zeros(3, dtype=float)
        self.arm = None
        self.eef_pose: EefPoseHelper | None = None
        self.previous_eef_state_rpy: np.ndarray | None = None
        self.previous_eef_action_rpy: np.ndarray | None = None

    def bind_arm(self, arm) -> None:
        self.arm = arm
        self.eef_pose = EefPoseHelper(self.model, arm)

    def set_stage(
        self,
        stage: str,
        *,
        target: np.ndarray | None = None,
        **kwargs,
    ) -> None:
        super().set_stage(stage, **kwargs)
        if target is not None:
            self.target = np.asarray(target, dtype=float).copy()

    def _is_grasped(self, data: mujoco.MjData) -> float:
        assert self.arm is not None
        active_geoms = self.arm.body_geoms(self.env.instance.active_piece.name)
        static_contact = False
        moving_contact = False
        for contact in data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if not pair & active_geoms:
                continue
            static_contact |= bool(pair & set(self.arm.pads["static"]))
            moving_contact |= bool(pair & set(self.arm.pads["moving"]))
        return float(static_contact and moving_contact)

    def before_step(self, data: mujoco.MjData) -> None:
        if self.index % self.every:
            return
        assert self.arm is not None
        assert self.eef_pose is not None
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
        evaluation = self.env.evaluate()
        placed_cell = evaluation["placed_cell"]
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
                target_pos=[float(value) for value in self.target],
                env_success=bool(evaluation["task_success"]),
                effective_success=bool(evaluation["task_success"]),
                metrics={
                    "reward": float(evaluation["task_success"]),
                    "placement_success": float(evaluation["placement_success"]),
                    "task_success": float(evaluation["task_success"]),
                    "placed_cell": float(-1 if placed_cell is None else placed_cell),
                    "optimal_cell": float(evaluation["optimal_cell"]),
                    "board_state_preserved": float(
                        evaluation["board_state_preserved"]
                    ),
                    "is_grasped": self._is_grasped(data),
                    "maximum_penetration_m": float(self.maximum_penetration_m),
                    "unexpected_contact_count": float(len(self.unexpected_contacts)),
                    "pre_release_loss": float(self.pre_release_loss),
                    "contact_gap_frames": float(self.contact_gap_frames),
                },
                render_state={
                    name: getattr(data, name).copy() for name in RENDER_STATE_FIELDS
                },
            )
        )


def materialize_step_records(
    env,
    snapshots: tuple[StepSnapshot, ...] | list[StepSnapshot],
) -> list[StepRecord]:
    """Render a successful rollout without replaying its controls or physics."""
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
    "ACTION_HOLD_CONTROL_TICKS",
    "CONTROL_TICKS_PER_SAMPLE",
    "DATASET_FPS",
    "DatasetSnapshotRecorder",
    "EEF_ROTATION_CONTINUITY",
    "OBSERVATION_ACTION_ALIGNMENT",
    "RECORDING_MODE",
    "StepSnapshot",
    "materialize_step_records",
]
