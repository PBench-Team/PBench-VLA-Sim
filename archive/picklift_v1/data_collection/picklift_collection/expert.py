"""Scripted PickLift expert and joint-unit conversion helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from picklift_collection.config import (
    GripperRange,
    JOINT_NAMES,
    MotionRule,
    ObjectPlacement,
    RobotTrialConfig,
    TrialSpec,
)

if TYPE_CHECKING:
    import gymnasium as gym


@lru_cache(maxsize=1)
def _normalization_helpers():
    from so101_nexus_core.lerobot_adapter.normalization import (
        normalize_ticks,
        sim_rad_to_motor_ticks,
    )

    return normalize_ticks, sim_rad_to_motor_ticks


def gripper_rad_to_percent(value: float, gripper_range: GripperRange) -> float:
    span = gripper_range.high_rad - gripper_range.low_rad
    if span <= 0:
        raise ValueError("gripper range must be increasing")
    return float(np.clip((value - gripper_range.low_rad) / span * 100.0, 0.0, 100.0))


def gripper_percent_to_rad(value: float, gripper_range: GripperRange) -> float:
    pct = float(np.clip(value, 0.0, 100.0))
    return gripper_range.low_rad + (pct / 100.0) * (
        gripper_range.high_rad - gripper_range.low_rad
    )


def qpos_rad_to_dataset_units(
    qpos: np.ndarray,
    *,
    motors: dict[str, Any],
    calibration: dict[str, Any],
    gripper_limits_rad: tuple[float, float],
) -> np.ndarray:
    normalize_ticks, sim_rad_to_motor_ticks = _normalization_helpers()
    ticks = sim_rad_to_motor_ticks(
        np.asarray(qpos, dtype=np.float64),
        calibration=calibration,
        gripper_limits_rad=gripper_limits_rad,
    )
    values = normalize_ticks(
        ticks,
        motors=motors,
        calibration=calibration,
    )
    return np.array([values[name] for name in JOINT_NAMES], dtype=np.float32)


@dataclass(frozen=True)
class PlannedStage:
    name: str
    start_action: np.ndarray
    action: np.ndarray
    duration: int
    target_grasp_center: tuple[float, float, float] | None

    def to_dict(
        self,
        *,
        motors: dict[str, Any],
        calibration: dict[str, Any],
        gripper_limits_rad: tuple[float, float],
    ) -> dict[str, Any]:
        return {
            "name": self.name,
            "duration": self.duration,
            "target_grasp_center": (
                None if self.target_grasp_center is None else list(self.target_grasp_center)
            ),
            "action_dataset_units": qpos_rad_to_dataset_units(
                self.action,
                motors=motors,
                calibration=calibration,
                gripper_limits_rad=gripper_limits_rad,
            ).tolist(),
        }


class PickLiftScriptedExpert:
    """Stage-based expert for the red-cube PickLift smoke task."""

    def __init__(
        self,
        *,
        max_steps: int,
        robot: RobotTrialConfig,
    ) -> None:
        self.max_steps = max_steps
        self.robot = robot
        self.assisted_grasp = robot.assisted_grasp
        self.wrist_roll_rad = robot.wrist_roll_rad
        self.open_gripper_percent = robot.open_gripper_percent
        self.closed_gripper_percent = robot.closed_gripper_percent
        self.motion_rules: tuple[MotionRule, ...] = ()
        self._stages: list[PlannedStage] = []
        self._object_placement: ObjectPlacement | None = None
        self._assist_tcp_to_obj: np.ndarray | None = None
        self._initial_obj_z = 0.0
        self._task_description = ""
        self._static_grasp_geom_id = -1
        self._moving_grasp_geom_id = -1
        self._gripper_range: GripperRange | None = None
        self._latched_gripper_rad: float | None = None

    def reset(self, env: gym.Env) -> None:
        unwrapped = env.unwrapped
        target_pos = unwrapped._get_target_reference_pos()
        self._task_description = getattr(unwrapped, "task_description", "")
        q0 = unwrapped._get_current_qpos()
        self._static_grasp_geom_id = mujoco.mj_name2id(
            unwrapped.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "fixed_jaw_box4",
        )
        self._moving_grasp_geom_id = mujoco.mj_name2id(
            unwrapped.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "moving_jaw_box2",
        )
        if self._static_grasp_geom_id < 0 or self._moving_grasp_geom_id < 0:
            raise RuntimeError(
                "expert grasp planning requires upstream fixed_jaw_box4 and "
                "moving_jaw_box2 geoms"
            )
        gripper_range = GripperRange(
            float(env.action_space.low[5]),
            float(env.action_space.high[5]),
        )
        self._gripper_range = gripper_range
        current_gripper_percent = gripper_rad_to_percent(float(q0[5]), gripper_range)
        self.robot = self.robot.with_initial_gripper_percent(current_gripper_percent)
        self.open_gripper_percent = self.robot.open_gripper_percent
        self.closed_gripper_percent = self.robot.closed_gripper_percent
        object_position = np.asarray(target_pos, dtype=np.float64)
        self.motion_rules = self.robot.motion_rules(self.max_steps)
        self._object_placement = ObjectPlacement.from_env(env)
        self._stages = self._plan_stages(
            env,
            object_position=object_position,
            start_qpos=q0,
            gripper_range=gripper_range,
        )
        self._assist_tcp_to_obj = None
        self._latched_gripper_rad = None
        self._initial_obj_z = float(target_pos[2])

    def action_for_step(self, step_index: int) -> tuple[str, np.ndarray]:
        cursor = 0
        for stage in self._stages:
            stage_start = cursor
            cursor += stage.duration
            if step_index < cursor:
                action = self._action_for_stage_step(stage, step_index - stage_start)
                return stage.name, action
        stage = self._stages[-1]
        return stage.name, self._apply_latched_gripper(stage.action.copy())

    def _action_for_stage_step(self, stage: PlannedStage, stage_step: int) -> np.ndarray:
        action = stage.action.copy()
        alpha = float(stage_step + 1) / float(max(stage.duration, 1))
        # Linearly interpolate joints across motion stages so every frame carries
        # non-trivial Delta(action). Without this each stage emits a constant target
        # and the BC policy learns to ignore current state.
        if stage.name in ("approach_above", "descend", "lift"):
            action[:5] = stage.start_action[:5] + alpha * (stage.action[:5] - stage.start_action[:5])
        if stage.name == "open_gripper":
            action[5] = stage.start_action[5] + alpha * (stage.action[5] - stage.start_action[5])
        if (
            stage.name == "close_gripper"
            and self.robot.contact_stop_enabled
            and self._latched_gripper_rad is None
        ):
            action[5] = stage.start_action[5] + alpha * (stage.action[5] - stage.start_action[5])
        return self._apply_latched_gripper(action)

    def _apply_latched_gripper(self, action: np.ndarray) -> np.ndarray:
        if self._latched_gripper_rad is not None and action[5] < self._latched_gripper_rad:
            action[5] = self._latched_gripper_rad
        return action

    def trial_spec(self, *, seed: int) -> TrialSpec:
        if self._object_placement is None:
            raise RuntimeError("expert must be reset before building a trial spec")
        return TrialSpec(
            seed=seed,
            object_placement=self._object_placement,
            robot=self.robot,
            motion_rules=self.motion_rules,
            task_description=self._task_description,
        )

    def planned_stages(
        self,
        *,
        motors: dict[str, Any],
        calibration: dict[str, Any],
        gripper_limits_rad: tuple[float, float],
    ) -> list[dict[str, Any]]:
        return [
            stage.to_dict(
                motors=motors,
                calibration=calibration,
                gripper_limits_rad=gripper_limits_rad,
            )
            for stage in self._stages
        ]

    def _plan_stages(
        self,
        env: gym.Env,
        *,
        object_position: np.ndarray,
        start_qpos: np.ndarray,
        gripper_range: GripperRange,
    ) -> list[PlannedStage]:
        stages: list[PlannedStage] = []
        current_qpos = np.asarray(start_qpos, dtype=np.float64).copy()
        for rule in self.motion_rules:
            gripper_rad = gripper_percent_to_rad(rule.gripper_percent, gripper_range)
            target = rule.target_grasp_center(object_position)
            if rule.solve_ik:
                action = self._solve_grasp_center_ik(env, target, current_qpos, gripper_rad)
                target_tuple: tuple[float, float, float] | None = tuple(float(x) for x in target)
            else:
                action = current_qpos.copy()
                action[5] = gripper_rad
                target_tuple = None
            action[5] = gripper_rad
            stages.append(
                PlannedStage(
                    name=rule.name,
                    start_action=current_qpos.copy(),
                    action=np.clip(action, env.action_space.low, env.action_space.high),
                    duration=rule.duration,
                    target_grasp_center=target_tuple,
                )
            )
            current_qpos = stages[-1].action.copy()
        return stages

    def update_contact_stop(self, env: gym.Env, stage: str) -> None:
        if (
            stage != "close_gripper"
            or not self.robot.contact_stop_enabled
            or self._latched_gripper_rad is not None
        ):
            return
        static_force, moving_force = self._finger_object_contact_forces(env)
        threshold = self.robot.contact_stop_force_threshold
        is_grasping = bool(env.unwrapped._is_grasping() > 0.5)
        if not is_grasping and (static_force < threshold or moving_force < threshold):
            return
        gripper_range = self._gripper_range
        if gripper_range is None:
            gripper_range = GripperRange(
                float(env.action_space.low[5]),
                float(env.action_space.high[5]),
            )
        final_closed_target_rad = self._close_gripper_target_rad()
        current_gripper_rad = float(env.unwrapped._get_current_qpos()[5])
        margin_rad = (
            (gripper_range.high_rad - gripper_range.low_rad)
            * self.robot.contact_stop_squeeze_percent
            / 100.0
        )
        self._latched_gripper_rad = max(final_closed_target_rad, current_gripper_rad - margin_rad)

    def _close_gripper_target_rad(self) -> float:
        for stage in self._stages:
            if stage.name == "close_gripper":
                return float(stage.action[5])
        return gripper_percent_to_rad(
            self.closed_gripper_percent,
            self._gripper_range if self._gripper_range is not None else GripperRange(0.0, 1.0),
        )

    def _finger_object_contact_forces(self, env: gym.Env) -> tuple[float, float]:
        unwrapped = env.unwrapped
        static_force = 0.0
        moving_force = 0.0
        force_buf = np.zeros(6)
        for i in range(unwrapped.data.ncon):
            contact = unwrapped.data.contact[i]
            g1, g2 = contact.geom1, contact.geom2
            if unwrapped._obj_geom_id not in (g1, g2):
                continue
            other = g2 if g1 == unwrapped._obj_geom_id else g1
            if (
                other not in unwrapped._gripper_geom_ids
                and other not in unwrapped._jaw_geom_ids
            ):
                continue
            mujoco.mj_contactForce(unwrapped.model, unwrapped.data, i, force_buf)
            normal_force = abs(float(force_buf[0]))
            if other in unwrapped._gripper_geom_ids:
                static_force = max(static_force, normal_force)
            if other in unwrapped._jaw_geom_ids:
                moving_force = max(moving_force, normal_force)
        return static_force, moving_force

    def apply_assist_if_needed(self, env: gym.Env, stage: str) -> bool:
        if not self.assisted_grasp or stage not in {"lift", "success_hold"}:
            return False

        unwrapped = env.unwrapped
        if self._assist_tcp_to_obj is None:
            self._assist_tcp_to_obj = np.array(self.robot.grasp_offset_xyz, dtype=np.float64)

        slot = unwrapped._slots[unwrapped._target_slot_idx]
        addr = slot.qpos_addr
        current_raw_pos = unwrapped.data.qpos[addr : addr + 3].copy()
        current_reference_pos = unwrapped._get_target_reference_pos()
        desired_reference_pos = self._get_grasp_center(env) - self._assist_tcp_to_obj
        desired_reference_pos[2] = max(desired_reference_pos[2], self._initial_obj_z)
        unwrapped.data.qpos[addr : addr + 3] = current_raw_pos + (
            desired_reference_pos - current_reference_pos
        )
        mujoco.mj_forward(unwrapped.model, unwrapped.data)
        return True

    def effective_success(self, env: gym.Env, info: dict[str, Any], assisted_active: bool) -> bool:
        if bool(info.get("success", False)):
            return True
        if not assisted_active:
            return False
        lift_height = float(env.unwrapped._get_target_reference_pos()[2] - self._initial_obj_z)
        return lift_height > float(env.unwrapped.config.lift_threshold)

    def _solve_grasp_center_ik(
        self,
        env: gym.Env,
        target_grasp_center: np.ndarray,
        start_qpos: np.ndarray,
        gripper_rad: float,
    ) -> np.ndarray:
        qpos = np.asarray(start_qpos, dtype=np.float64).copy()
        qpos[5] = gripper_rad
        for _ in range(4):
            tcp_to_center = self._tcp_to_grasp_center(env, qpos)
            qpos = self._solve_ik(env, target_grasp_center - tcp_to_center, qpos)
            qpos[5] = gripper_rad
        return qpos

    def _get_grasp_center(self, env: gym.Env) -> np.ndarray:
        unwrapped = env.unwrapped
        static_reference = unwrapped.data.geom_xpos[self._static_grasp_geom_id]
        moving_reference = unwrapped.data.geom_xpos[self._moving_grasp_geom_id]
        return 0.5 * (static_reference + moving_reference)

    def _tcp_to_grasp_center(self, env: gym.Env, qpos: np.ndarray) -> np.ndarray:
        unwrapped = env.unwrapped
        saved_qpos = unwrapped.data.qpos.copy()
        saved_qvel = unwrapped.data.qvel.copy()
        saved_ctrl = unwrapped.data.ctrl.copy()

        for idx, jid in enumerate(unwrapped._joint_ids):
            unwrapped.data.qpos[unwrapped.model.jnt_qposadr[jid]] = qpos[idx]
        mujoco.mj_forward(unwrapped.model, unwrapped.data)
        offset = self._get_grasp_center(env) - unwrapped._get_tcp_pose()[:3]

        unwrapped.data.qpos[:] = saved_qpos
        unwrapped.data.qvel[:] = saved_qvel
        unwrapped.data.ctrl[:] = saved_ctrl
        mujoco.mj_forward(unwrapped.model, unwrapped.data)
        return offset

    def _solve_ik(self, env: gym.Env, target_pos: np.ndarray, start_qpos: np.ndarray) -> np.ndarray:
        unwrapped = env.unwrapped
        saved_qpos = unwrapped.data.qpos.copy()
        saved_qvel = unwrapped.data.qvel.copy()
        saved_ctrl = unwrapped.data.ctrl.copy()

        arm_count = 5
        low = env.action_space.low[:arm_count]
        high = env.action_space.high[:arm_count]
        q_arm = np.clip(start_qpos[:arm_count], low, high).astype(np.float64)
        joint_qpos_addrs = [
            unwrapped.model.jnt_qposadr[jid] for jid in unwrapped._joint_ids[:arm_count]
        ]
        joint_dof_addrs = [
            unwrapped.model.jnt_dofadr[jid] for jid in unwrapped._joint_ids[:arm_count]
        ]
        jacp = np.zeros((3, unwrapped.model.nv), dtype=np.float64)
        jacr = np.zeros((3, unwrapped.model.nv), dtype=np.float64)
        damping = 0.08

        for _ in range(160):
            for idx, qpos_addr in enumerate(joint_qpos_addrs):
                unwrapped.data.qpos[qpos_addr] = q_arm[idx]
            mujoco.mj_forward(unwrapped.model, unwrapped.data)

            error = target_pos - unwrapped._get_tcp_pose()[:3]
            if np.linalg.norm(error) < 0.002:
                break

            mujoco.mj_jacSite(
                unwrapped.model,
                unwrapped.data,
                jacp,
                jacr,
                unwrapped._tcp_site_id,
            )
            arm_jac = jacp[:, joint_dof_addrs]
            lhs = arm_jac @ arm_jac.T + (damping**2) * np.eye(3)
            delta = arm_jac.T @ np.linalg.solve(lhs, error)
            q_arm = np.clip(q_arm + delta, low, high)
            q_arm[4] += 0.15 * (self.wrist_roll_rad - q_arm[4])
            q_arm = np.clip(q_arm, low, high)

        qpos = np.asarray(start_qpos, dtype=np.float64).copy()
        qpos[:arm_count] = q_arm

        unwrapped.data.qpos[:] = saved_qpos
        unwrapped.data.qvel[:] = saved_qvel
        unwrapped.data.ctrl[:] = saved_ctrl
        mujoco.mj_forward(unwrapped.model, unwrapped.data)
        return np.clip(qpos, env.action_space.low, env.action_space.high)
