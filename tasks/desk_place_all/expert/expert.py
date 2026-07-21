"""S3 scripted expert built directly from the validated desk pick/place probe."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from tasks.assets.desk.model import BLOCK_SPECS, box_opening_m
from tasks.common.desk_pick_place_probe import (
    PARK,
    DeskPickPlaceProbe,
    DirectPickPlaceMotion,
)
from tasks.common.eef_pose import EefPoseHelper
from tasks.common.expert_lib import Arm
from tasks.common.recorder import StepRecord
from tasks.desk_place_all.scene import (
    DeskPlaceAllEnv,
    SceneSpec,
    make_env,
    sample_scene,
    scene_instruction,
    target_centers,
)

DATASET_FPS = 25
CONTROL_TICKS_PER_SAMPLE = 2
TARGET_EDGE_MARGIN_M = 0.010
TARGET_CLEARANCE_M = 0.008
INITIAL_TCP_MIN_Z_M = 0.045
INITIAL_SETTLE_TICKS = 5
INITIAL_OBJECT_DRIFT_MAX_M = 0.002
INITIAL_QPOS_NOISE_RAD = np.array([0.015, 0.010, 0.010, 0.010, 0.020, 0.0])


@dataclass
class DeskTrialSpec:
    """Episode-level scene, motion, outcome, and unit metadata."""

    seed: int
    scene: SceneSpec
    initial_qpos_rad: tuple[float, ...] | None = None
    placement_targets_m: dict[str, list[float]] = field(default_factory=dict)
    motions: dict[str, dict[str, float]] = field(default_factory=dict)
    expert_results: list[dict[str, Any]] = field(default_factory=list)
    final_info: dict[str, Any] = field(default_factory=dict)
    task_description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON-serializable trial record."""
        return {
            "seed": self.seed,
            "scene": self.scene.to_dict(),
            "initial_qpos_rad": (
                None if self.initial_qpos_rad is None else list(self.initial_qpos_rad)
            ),
            "placement_targets_m": self.placement_targets_m,
            "motions": self.motions,
            "expert_results": self.expert_results,
            "final_info": self.final_info,
            "task_description": self.task_description,
            "joint_unit": "radian",
            "path_family": "direct_high_carry",
        }


@dataclass
class AttemptResult:
    """One expert attempt and its optional successful frame records."""

    success: bool
    records: list[StepRecord]
    trial: DeskTrialSpec
    reject_reason: str | None = None


class DatasetStepRecorder:
    """Capture synchronized radian controls, EEF pose, and fixed camera views."""

    def __init__(
        self,
        env: DeskPlaceAllEnv,
        every: int = CONTROL_TICKS_PER_SAMPLE,
    ) -> None:
        self.env = env
        self.every = every
        self.records: list[StepRecord] = []
        self._tick = 0
        self._stage = "initial"
        self._target = np.zeros(3)
        self._body_name: str | None = None
        self._arm: Arm | None = None
        self._eef_pose: EefPoseHelper | None = None
        self._initial_z = {
            block.name: float(env.data.xpos[
                mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, block.name)
            ][2])
            for block in env.blocks
        }

    def bind_arm(self, arm: Arm) -> None:
        """Bind the arm after the probe constructs its kinematic helpers."""
        self._arm = arm
        self._eef_pose = EefPoseHelper(self.env.model, arm)

    def set_stage(
        self,
        stage: str,
        target: np.ndarray | None = None,
        body_name: str | None = None,
    ) -> None:
        """Update diagnostic labels attached to subsequent dataset frames."""
        self._stage = stage
        if target is not None:
            self._target = np.asarray(target, dtype=float).copy()
        if body_name is not None:
            self._body_name = body_name

    def _is_grasped(self) -> float:
        if self._arm is None or self._body_name is None:
            return 0.0
        target_geoms = self._arm.body_geoms(self._body_name)
        fixed = moving = False
        for contact in self.env.data.contact:
            pair = {contact.geom1, contact.geom2}
            if not pair & target_geoms:
                continue
            fixed |= bool(pair & set(self._arm.pads["static"]))
            moving |= bool(pair & set(self._arm.pads["moving"]))
        return float(fixed and moving)

    def _lift_height(self) -> float:
        if self._body_name is None:
            return 0.0
        body = mujoco.mj_name2id(
            self.env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            self._body_name,
        )
        return float(max(0.0, self.env.data.xpos[body][2] - self._initial_z[self._body_name]))

    def _eef_action(self, data: mujoco.MjData) -> np.ndarray:
        """Return the base-frame absolute EEF target implied by the current ctrl."""
        assert self._arm is not None
        assert self._eef_pose is not None
        ctrl = data.ctrl[self._arm.aids]
        return self._eef_pose.pose_from_joints(data, ctrl)

    def capture(self, data: mujoco.MjData) -> None:
        """Capture one dataset sample every two 50 Hz control ticks."""
        if self._tick % self.every:
            self._tick += 1
            return
        self._tick += 1
        assert self._arm is not None
        images = self.env.render_cameras()
        tcp_pos = data.site_xpos[self._arm.tcp].copy()
        observation_state = data.qpos[self._arm.qadr].astype(np.float32).copy()
        assert self._eef_pose is not None
        eef_state = self._eef_pose.pose_from_joints(data, observation_state)
        info = self.env.get_info()
        self.records.append(
            StepRecord(
                observation_state=observation_state,
                action=data.ctrl[self._arm.aids].astype(np.float32).copy(),
                eef_state=eef_state,
                eef_action=self._eef_action(data),
                wrist_image=images["wrist_camera"],
                left_rear_image=images["overhead_left_camera"],
                right_rear_image=images["overhead_right_camera"],
                stage=self._stage,
                tcp_pos=[float(value) for value in tcp_pos],
                target_pos=[float(value) for value in self._target],
                is_grasped=self._is_grasped(),
                lift_height=self._lift_height(),
                env_success=bool(info["success"]),
                effective_success=bool(info["success"]),
                assisted_grasp=False,
            )
        )


class MotionOnlyRecorder:
    """No-op recorder used by the repeatability probe before data capture."""

    records: list[StepRecord] = []

    def bind_arm(self, arm: Arm) -> None:
        """Accept the recorder interface without retaining the arm."""
        del arm

    def set_stage(
        self,
        stage: str,
        target: np.ndarray | None = None,
        body_name: str | None = None,
    ) -> None:
        """Discard stage labels during motion-only probing."""
        del stage, target, body_name

    def capture(self, data: mujoco.MjData) -> None:
        """Discard frames during motion-only probing."""
        del data


def sample_initial_qpos(
    rng: np.random.Generator,
    *,
    noise_scale: float = 0.0,
) -> np.ndarray:
    """Return the validated park pose, with perturbation disabled by default."""
    if noise_scale == 0.0:
        return PARK.copy()
    noise = rng.uniform(-INITIAL_QPOS_NOISE_RAD, INITIAL_QPOS_NOISE_RAD)
    return PARK + noise_scale * noise


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    body_ids = set()
    for body in range(model.nbody):
        parent = body
        while parent > 0:
            if parent == base:
                body_ids.add(body)
                break
            parent = int(model.body_parentid[parent])
    return body_ids


def _robot_environment_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> list[tuple[str | None, str | None]]:
    robot_bodies = _robot_body_ids(model)
    contacts = []
    for contact in data.contact:
        body_a = int(model.geom_bodyid[contact.geom1])
        body_b = int(model.geom_bodyid[contact.geom2])
        if (body_a in robot_bodies) == (body_b in robot_bodies):
            continue
        contacts.append(
            (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1),
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2),
            )
        )
    return contacts


def prepare_initial_state(env: DeskPlaceAllEnv, qpos: np.ndarray) -> str | None:
    env.reset()
    arm = Arm(env.model, env.data)
    arm.init_rest(settle=0, pose=qpos)
    if arm.tcp_pos()[2] < INITIAL_TCP_MIN_Z_M:
        return "initial_tcp_too_low"
    if _robot_environment_contacts(env.model, env.data):
        return "initial_robot_environment_contact"
    before = np.array([
        env.data.xpos[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, block.name)
        ].copy()
        for block in env.blocks
    ])
    arm.step_frames(INITIAL_SETTLE_TICKS)
    after = np.array([
        env.data.xpos[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, block.name)
        ].copy()
        for block in env.blocks
    ])
    if np.max(np.linalg.norm(after - before, axis=1)) > INITIAL_OBJECT_DRIFT_MAX_M:
        return "initial_object_disturbed"
    if _robot_environment_contacts(env.model, env.data):
        return "initial_robot_environment_contact_after_settle"
    return None


def sample_and_prepare_initial_state(
    env: DeskPlaceAllEnv,
    rng: np.random.Generator,
    *,
    max_attempts: int = 20,
    noise_scale: float = 0.0,
) -> tuple[np.ndarray | None, str | None]:
    """Sample the collection initial-pose distribution and settle the environment."""
    reject_reason = "initial_pose_sampling_exhausted"
    for _ in range(max_attempts):
        qpos = sample_initial_qpos(rng, noise_scale=noise_scale)
        reject_reason = prepare_initial_state(env, qpos)
        if reject_reason is None:
            return qpos, None
    return None, reject_reason


def _targets_are_safe(
    scene: SceneSpec,
    targets: dict[str, np.ndarray],
) -> bool:
    half_opening = box_opening_m(scene.box_kind) / 2.0
    box_center = np.asarray(scene.box_center)
    for shape, target in targets.items():
        half = np.asarray(BLOCK_SPECS[shape]["extent_m"][:2]) / 2.0
        edge_margin = half_opening - np.abs(target[:2] - box_center) - half
        if np.any(edge_margin < TARGET_EDGE_MARGIN_M):
            return False
    items = list(targets.items())
    for i, (shape_a, target_a) in enumerate(items):
        half_a = np.asarray(BLOCK_SPECS[shape_a]["extent_m"][:2]) / 2.0
        for shape_b, target_b in items[i + 1 :]:
            half_b = np.asarray(BLOCK_SPECS[shape_b]["extent_m"][:2]) / 2.0
            separation = np.abs(target_a[:2] - target_b[:2])
            if np.all(separation < half_a + half_b + TARGET_CLEARANCE_M):
                return False
    return True


def sample_targets(
    rng: np.random.Generator,
    scene: SceneSpec,
) -> dict[str, np.ndarray]:
    """Sample non-overlapping placement targets with an explicit edge margin."""
    base = target_centers(scene.box_kind, scene.shapes, scene.box_center)
    for _ in range(100):
        targets = {
            shape: target + np.array([*rng.uniform(-0.003, 0.003, size=2), 0.0])
            for shape, target in base.items()
        }
        if _targets_are_safe(scene, targets):
            return targets
    raise RuntimeError("failed to sample safe placement targets")


def sample_motion(
    rng: np.random.Generator,
    shape: str,
) -> DirectPickPlaceMotion:
    """Sample only safe-height and timing variations of the direct path."""
    return DirectPickPlaceMotion(
        carry_height_m=float(rng.uniform(0.112, 0.120)),
        release_height_m=float(rng.uniform(0.028, 0.030)),
        retreat_height_m=float(rng.uniform(0.140, 0.150)),
        release_gripper_pct=52.0 if shape == "l_block" else 45.0,
        duration_scale=float(rng.uniform(1.00, 1.06)),
    )


def collect_one_attempt(seed: int, *, record_images: bool = True) -> AttemptResult:
    """Run one reproducible randomized scene and return its strict outcome."""
    scene = sample_scene(seed)
    env = make_env(scene_spec=scene)
    trial = DeskTrialSpec(
        seed=seed,
        scene=scene,
        task_description=scene_instruction(scene),
    )
    rng = np.random.default_rng(seed + 1_000_003)
    records: list[StepRecord] = []
    try:
        initial_qpos, initial_reject = sample_and_prepare_initial_state(env, rng)
        if initial_reject is not None:
            return AttemptResult(False, records, trial, initial_reject)
        assert initial_qpos is not None
        trial.initial_qpos_rad = tuple(float(value) for value in initial_qpos)

        targets = sample_targets(rng, scene)
        trial.placement_targets_m = {
            shape: [float(value) for value in target]
            for shape, target in targets.items()
        }
        motions = {
            block.name: sample_motion(rng, block.shape)
            for block in env.blocks
        }
        trial.motions = {
            name: {
                "carry_height_m": motion.carry_height_m,
                "release_height_m": motion.release_height_m,
                "retreat_height_m": motion.retreat_height_m,
                "release_gripper_pct": motion.release_gripper_pct,
                "duration_scale": motion.duration_scale,
            }
            for name, motion in motions.items()
        }

        recorder = DatasetStepRecorder(env) if record_images else MotionOnlyRecorder()
        probe = DeskPickPlaceProbe(env, recorder=recorder)
        recorder.bind_arm(probe.arm)
        if record_images:
            recorder.capture(env.data)
        motion_ok = True
        for index, block in enumerate(env.blocks):
            motion = motions[block.name]
            if index:
                probe.prepare_for_next(motion)
            result = probe.place(
                block.name,
                block.shape,
                targets[block.shape],
                motion,
            )
            motion_ok &= bool(result["placed"])
            if not motion_ok:
                break

        records = recorder.records
        trial.expert_results = probe.results
        trial.final_info = env.get_info()
        success = bool(motion_ok and trial.final_info["success"])
        return AttemptResult(
            success,
            records,
            trial,
            None if success else "expert_rollout_failed",
        )
    except Exception as exc:
        trial.final_info = {"exception": repr(exc)}
        return AttemptResult(
            False,
            records,
            trial,
            f"exception:{type(exc).__name__}",
        )
    finally:
        env.close()
