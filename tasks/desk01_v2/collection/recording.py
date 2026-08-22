"""Three-camera LeRobot step recording for the DESK01 v2 scripted expert."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from tasks.common.eef_pose import EefPoseHelper, unwrap_rpy
from tasks.common.recorder import StepRecord
from tasks.desk01_v2.expert.execution import ACTION_HOLD_CONTROL_TICKS
from tasks.desk01_v2.expert.quality import PreReleaseContactTracker

DATASET_FPS = 25
CONTROL_TICKS_PER_SAMPLE = ACTION_HOLD_CONTROL_TICKS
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
    """One lightweight sample from the only dynamic execution."""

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


class DatasetSnapshotRecorder:
    """Capture causal state/action pairs without rendering camera images."""

    def __init__(
        self,
        env,
        targets: dict[str, str | None],
        *,
        every: int = CONTROL_TICKS_PER_SAMPLE,
    ) -> None:
        self.env = env
        self.targets = targets
        self.every = every
        self.records: list[StepSnapshot] = []
        self.tick = 0
        self.stage = "initial"
        self.target = np.zeros(3)
        self.body_name: str | None = None
        self.arm = None
        self.eef_pose: EefPoseHelper | None = None
        self.previous_eef_state_rpy: np.ndarray | None = None
        self.previous_eef_action_rpy: np.ndarray | None = None
        self.robot_geoms: set[int] = set()
        self.retention_body: str | None = None
        self.retention_tracker: PreReleaseContactTracker | None = None
        self.initial_z = {
            block.name: float(
                env.data.xpos[
                    mujoco.mj_name2id(
                        env.model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        block.name,
                    )
                ][2]
            )
            for block in env.blocks
        }

    def bind_arm(self, arm) -> None:
        self.arm = arm
        self.eef_pose = EefPoseHelper(self.env.model, arm)
        base = mujoco.mj_name2id(
            self.env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "base",
        )
        robot_bodies: set[int] = set()
        for body in range(self.env.model.nbody):
            cursor = body
            while cursor > 0:
                if cursor == base:
                    robot_bodies.add(body)
                    break
                cursor = int(self.env.model.body_parentid[cursor])
        self.robot_geoms = {
            geom
            for geom in range(self.env.model.ngeom)
            if int(self.env.model.geom_bodyid[geom]) in robot_bodies
        }

    def begin_retention(self, body_name: str) -> None:
        self.retention_body = body_name
        self.retention_tracker = PreReleaseContactTracker()

    def end_retention(self) -> None:
        self.retention_body = None

    def set_stage(
        self,
        stage: str,
        *,
        target: np.ndarray | None = None,
        body_name: str | None = None,
    ) -> None:
        self.stage = stage
        if target is not None:
            self.target = np.asarray(target, dtype=float).copy()
        if body_name is not None:
            self.body_name = body_name

    def _is_grasped(self) -> float:
        if self.arm is None or self.body_name is None:
            return 0.0
        target_geoms = self.arm.body_geoms(self.body_name)
        static = moving = False
        for contact in self.env.data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if not pair & target_geoms:
                continue
            static |= bool(pair & set(self.arm.pads["static"]))
            moving |= bool(pair & set(self.arm.pads["moving"]))
        return float(static and moving)

    def _lift_height(self) -> float:
        if self.body_name is None:
            return 0.0
        body = mujoco.mj_name2id(
            self.env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            self.body_name,
        )
        return float(
            max(
                0.0,
                self.env.data.xpos[body][2] - self.initial_z[self.body_name],
            )
        )

    def _has_robot_contact(self) -> bool:
        if self.arm is None or self.retention_body is None:
            return False
        target_geoms = self.arm.body_geoms(self.retention_body)
        return any(
            bool(
                {int(contact.geom1), int(contact.geom2)} & target_geoms
                and {int(contact.geom1), int(contact.geom2)} & self.robot_geoms
            )
            for contact in self.env.data.contact
        )

    def before_step(self, data: mujoco.MjData) -> None:
        """Pair the current observation with the control about to be executed."""
        has_robot_contact = self._has_robot_contact()
        if self.retention_body is not None:
            assert self.retention_tracker is not None
            self.retention_tracker.observe(
                has_robot_contact=has_robot_contact,
                stage=self.stage,
            )
        if self.tick % self.every:
            self.tick += 1
            return
        self.tick += 1
        assert self.arm is not None
        assert self.eef_pose is not None
        observation = data.qpos[self.arm.qadr].astype(np.float32).copy()
        action = data.ctrl[self.arm.aids].astype(np.float32).copy()
        eef_state = self.eef_pose.pose_from_joints(data, observation)
        eef_action = self.eef_pose.pose_from_joints(data, action)
        if self.previous_eef_state_rpy is not None:
            eef_state[3:6] = unwrap_rpy(
                eef_state[3:6],
                self.previous_eef_state_rpy,
            )
        if self.previous_eef_action_rpy is not None:
            eef_action[3:6] = unwrap_rpy(
                eef_action[3:6],
                self.previous_eef_action_rpy,
            )
        self.previous_eef_state_rpy = eef_state[3:6].copy()
        self.previous_eef_action_rpy = eef_action[3:6].copy()
        evaluation = self.env.evaluate(self.targets)
        reward = float(evaluation["num_correct"] / evaluation["num_blocks"])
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
                env_success=bool(evaluation["success"]),
                effective_success=bool(evaluation["success"]),
                metrics={
                    "reward": reward,
                    "num_correct": float(evaluation["num_correct"]),
                    "is_grasped": self._is_grasped(),
                    "has_robot_contact": float(has_robot_contact),
                    "pre_release_loss": float(
                        self.retention_tracker is not None
                        and self.retention_tracker.pre_release_loss
                    ),
                    "contact_gap_frames": float(
                        0
                        if self.retention_tracker is None
                        else self.retention_tracker.maximum_gap_frames
                    ),
                    "lift_height_m": self._lift_height(),
                },
                render_state={
                    name: getattr(data, name).copy() for name in RENDER_STATE_FIELDS
                },
            )
        )

    def capture(self, data: mujoco.MjData) -> None:
        """Keep the post-step recorder contract; dataset samples are pre-step."""


def materialize_step_records(
    env,
    snapshots: tuple[StepSnapshot, ...] | list[StepSnapshot],
) -> list[StepRecord]:
    """Render successful snapshots without replaying controls or dynamics."""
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
    "RENDER_STATE_FIELDS",
    "DatasetSnapshotRecorder",
    "StepSnapshot",
    "materialize_step_records",
]
