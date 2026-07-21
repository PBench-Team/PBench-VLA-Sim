"""Shared data structures for PickLift dataset collection."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

import numpy as np

if TYPE_CHECKING:
    import gymnasium as gym

WRIST_KEY = "observation.images.wrist"
OVERHEAD_KEY = "observation.images.overhead"
MAX_STAGE_DURATION_EXTRA_FRAMES = 6
MAX_STAGE_DURATION_EXTRA_COUNT = 12
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
OpenGripperTiming = Literal["start", "before_descend"]
OPEN_GRIPPER_TIMINGS: tuple[OpenGripperTiming, ...] = ("start", "before_descend")
# SO101 rest pose (radians) -- all joints at safe defaults.
# shoulder_pan=0, shoulder_lift=-90°, elbow_flex=90°, wrist_flex≈37.8°, wrist_roll=0, gripper≈-63°
REST_QPOS_RAD: tuple[float, ...] = (
    0.0,
    -1.5707963267948966,
    1.5707963267948966,
    0.6600171756274538,
    0.0,
    -1.0999943090330919,
)


def sample_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    if high < low:
        raise ValueError(f"invalid range: high {high} < low {low}")
    if high == low:
        return float(low)
    return float(rng.uniform(low, high))


@dataclass(frozen=True)
class GripperRange:
    low_rad: float
    high_rad: float


@dataclass(frozen=True)
class ObjectPlacement:
    """Object pose sampled by the environment for one collection attempt."""

    pose: tuple[float, ...]

    @classmethod
    def from_env(cls, env: gym.Env) -> ObjectPlacement:
        pose = env.unwrapped._get_target_pose()
        return cls(pose=tuple(float(x) for x in pose))

    @property
    def position(self) -> np.ndarray:
        return np.array(self.pose[:3], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pose": list(self.pose),
            "position": list(self.pose[:3]),
        }


@dataclass(frozen=True)
class MotionRule:
    """Object-relative motion rule used to build a concrete joint-space plan."""

    name: str
    target_offset_xyz: tuple[float, float, float]
    gripper_percent: float
    duration: int
    solve_ik: bool = True
    min_target_z: float | None = None

    def target_grasp_center(self, object_position: np.ndarray) -> np.ndarray:
        target = object_position + np.array(self.target_offset_xyz, dtype=np.float64)
        if self.min_target_z is not None:
            target[2] = max(float(self.min_target_z), float(target[2]))
        return target

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target_offset_xyz": list(self.target_offset_xyz),
            "gripper_percent": self.gripper_percent,
            "duration": self.duration,
            "solve_ik": self.solve_ik,
            "min_target_z": self.min_target_z,
        }


@dataclass(frozen=True)
class GraspMode:
    """Named motion-rule factory for one scripted grasp strategy."""

    name: str
    build_rules: Callable[["RobotTrialConfig", int], tuple[MotionRule, ...]]


@dataclass(frozen=True)
class RobotTrialConfig:
    """Robot and grasp parameters for one scripted collection attempt."""

    grasp_mode: str = "top_down"
    duration_extra_frames: tuple[int, ...] = ()
    assisted_grasp: bool = True
    robot_init_qpos_noise: float = 0.0
    wrist_roll_rad: float = 2.14
    open_gripper_percent: float = 40.0
    closed_gripper_percent: float = 5.0
    open_gripper_timing: OpenGripperTiming = "start"
    open_gripper_percent_range: tuple[float, float] | None = None
    skip_open_gripper: bool = False
    contact_stop_enabled: bool = True
    contact_stop_force_threshold: float = 0.05
    contact_stop_squeeze_percent: float = 2.0
    grasp_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    approach_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.060)
    lift_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.115)

    @classmethod
    def sample(
        cls,
        rng: np.random.Generator,
        *,
        grasp_mode_names: Sequence[str] | None = None,
        assisted_grasp: bool,
        robot_init_qpos_noise: float,
        wrist_roll_rad_min: float,
        wrist_roll_rad_max: float,
        open_gripper_percent_min: float,
        open_gripper_percent_max: float,
        closed_gripper_percent_min: float,
        closed_gripper_percent_max: float,
        grasp_z_offset_min: float,
        grasp_z_offset_max: float,
        approach_z_offset_min: float,
        approach_z_offset_max: float,
        lift_z_offset_min: float,
        lift_z_offset_max: float,
        contact_stop_enabled: bool = True,
        contact_stop_force_threshold: float = 0.05,
        contact_stop_squeeze_percent: float = 2.0,
    ) -> RobotTrialConfig:
        wrist_roll_rad = sample_uniform(rng, wrist_roll_rad_min, wrist_roll_rad_max)
        open_gripper_percent = sample_uniform(
            rng,
            open_gripper_percent_min,
            open_gripper_percent_max,
        )
        closed_gripper_percent = sample_uniform(
            rng,
            closed_gripper_percent_min,
            closed_gripper_percent_max,
        )
        grasp_z_offset = sample_uniform(rng, grasp_z_offset_min, grasp_z_offset_max)
        approach_z_offset = sample_uniform(rng, approach_z_offset_min, approach_z_offset_max)
        lift_z_offset = sample_uniform(rng, lift_z_offset_min, lift_z_offset_max)
        duration_extra_frames = tuple(
            int(x)
            for x in rng.integers(
                0,
                MAX_STAGE_DURATION_EXTRA_FRAMES + 1,
                size=MAX_STAGE_DURATION_EXTRA_COUNT,
            )
        )
        open_gripper_timing = OPEN_GRIPPER_TIMINGS[
            int(rng.integers(0, len(OPEN_GRIPPER_TIMINGS)))
        ]
        return cls(
            grasp_mode=sample_grasp_mode_name(rng, grasp_mode_names),
            duration_extra_frames=duration_extra_frames,
            assisted_grasp=assisted_grasp,
            robot_init_qpos_noise=robot_init_qpos_noise,
            wrist_roll_rad=wrist_roll_rad,
            open_gripper_percent=open_gripper_percent,
            closed_gripper_percent=closed_gripper_percent,
            open_gripper_timing=open_gripper_timing,
            open_gripper_percent_range=(
                float(open_gripper_percent_min),
                float(open_gripper_percent_max),
            ),
            contact_stop_enabled=contact_stop_enabled,
            contact_stop_force_threshold=contact_stop_force_threshold,
            contact_stop_squeeze_percent=contact_stop_squeeze_percent,
            grasp_offset_xyz=(0.0, 0.0, grasp_z_offset),
            approach_offset_xyz=(0.0, 0.0, approach_z_offset),
            lift_offset_xyz=(0.0, 0.0, lift_z_offset),
        )

    @property
    def grasp_z_offset(self) -> float:
        return self.grasp_offset_xyz[2]

    def motion_rules(self, max_steps: int) -> tuple[MotionRule, ...]:
        return grasp_mode_by_name(self.grasp_mode).build_rules(self, max_steps)

    def with_initial_gripper_percent(self, current_percent: float) -> RobotTrialConfig:
        if self.open_gripper_percent_range is None:
            return self
        low, high = self.open_gripper_percent_range
        if low <= current_percent <= high:
            return replace(
                self,
                open_gripper_percent=float(current_percent),
                skip_open_gripper=True,
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "grasp_mode": self.grasp_mode,
            "duration_extra_frames": list(self.duration_extra_frames),
            "assisted_grasp": self.assisted_grasp,
            "robot_init_qpos_noise": self.robot_init_qpos_noise,
            "wrist_roll_rad": self.wrist_roll_rad,
            "open_gripper_percent": self.open_gripper_percent,
            "closed_gripper_percent": self.closed_gripper_percent,
            "open_gripper_timing": self.open_gripper_timing,
            "open_gripper_percent_range": (
                None
                if self.open_gripper_percent_range is None
                else list(self.open_gripper_percent_range)
            ),
            "skip_open_gripper": self.skip_open_gripper,
            "contact_stop_enabled": self.contact_stop_enabled,
            "contact_stop_force_threshold": self.contact_stop_force_threshold,
            "contact_stop_squeeze_percent": self.contact_stop_squeeze_percent,
            "grasp_offset_xyz": list(self.grasp_offset_xyz),
            "approach_offset_xyz": list(self.approach_offset_xyz),
            "lift_offset_xyz": list(self.lift_offset_xyz),
        }


def _stage_duration(robot: RobotTrialConfig, stage_index: int, base_duration: int) -> int:
    if stage_index >= len(robot.duration_extra_frames):
        return base_duration
    return base_duration + robot.duration_extra_frames[stage_index]


def _bounded_lift_duration(
    max_steps: int,
    non_lift_duration: int,
    requested_lift_duration: int,
) -> int:
    return max(1, min(requested_lift_duration, max_steps - non_lift_duration))


def _open_gripper_rule(robot: RobotTrialConfig, duration: int) -> MotionRule:
    return MotionRule(
        name="open_gripper",
        target_offset_xyz=(0.0, 0.0, 0.0),
        gripper_percent=robot.open_gripper_percent,
        duration=duration,
        solve_ik=False,
    )


def _build_top_down_rules(robot: RobotTrialConfig, max_steps: int) -> tuple[MotionRule, ...]:
    open_duration = _stage_duration(robot, 0, 12)
    approach_duration = _stage_duration(robot, 1, 35)
    descend_duration = _stage_duration(robot, 2, 30)
    close_duration = _stage_duration(robot, 3, 12)
    lift_duration = _stage_duration(robot, 4, 20)
    hold_duration = _stage_duration(robot, 5, 2)
    open_plan_duration = 0 if robot.skip_open_gripper else open_duration
    lift_duration = _bounded_lift_duration(
        max_steps,
        open_plan_duration
        + approach_duration
        + descend_duration
        + close_duration
        + hold_duration,
        lift_duration,
    )
    pre_descend_gripper = (
        robot.open_gripper_percent
        if robot.skip_open_gripper or robot.open_gripper_timing == "start"
        else robot.closed_gripper_percent
    )
    open_rule = _open_gripper_rule(robot, open_duration)
    approach_rule = MotionRule(
        name="approach_above",
        target_offset_xyz=robot.approach_offset_xyz,
        gripper_percent=pre_descend_gripper,
        duration=approach_duration,
        min_target_z=0.08,
    )
    descend_rule = MotionRule(
        name="descend",
        target_offset_xyz=robot.grasp_offset_xyz,
        gripper_percent=robot.open_gripper_percent,
        duration=descend_duration,
    )
    close_rule = MotionRule(
        name="close_gripper",
        target_offset_xyz=robot.grasp_offset_xyz,
        gripper_percent=robot.closed_gripper_percent,
        duration=close_duration,
        solve_ik=False,
    )
    lift_rule = MotionRule(
        name="lift",
        target_offset_xyz=robot.lift_offset_xyz,
        gripper_percent=robot.closed_gripper_percent,
        duration=lift_duration,
    )
    hold_rule = MotionRule(
        name="success_hold",
        target_offset_xyz=robot.lift_offset_xyz,
        gripper_percent=robot.closed_gripper_percent,
        duration=hold_duration,
        solve_ik=False,
    )
    if robot.skip_open_gripper:
        return (approach_rule, descend_rule, close_rule, lift_rule, hold_rule)
    if robot.open_gripper_timing == "before_descend":
        return (approach_rule, open_rule, descend_rule, close_rule, lift_rule, hold_rule)
    return (open_rule, approach_rule, descend_rule, close_rule, lift_rule, hold_rule)


GRASP_MODES: tuple[GraspMode, ...] = (
    GraspMode("top_down", _build_top_down_rules),
)
ENABLED_GRASP_MODE_NAMES: tuple[str, ...] = ("top_down",)


def grasp_mode_by_name(name: str) -> GraspMode:
    for mode in GRASP_MODES:
        if mode.name == name:
            return mode
    valid_names = ", ".join(mode.name for mode in GRASP_MODES)
    raise ValueError(f"unknown grasp mode {name!r}; expected one of: {valid_names}")


def sample_grasp_mode_name(
    rng: np.random.Generator,
    grasp_mode_names: Sequence[str] | None = None,
) -> str:
    names = ENABLED_GRASP_MODE_NAMES if grasp_mode_names is None else grasp_mode_names
    if not names:
        raise ValueError("at least one grasp mode must be enabled")
    for name in names:
        grasp_mode_by_name(name)
    return names[int(rng.integers(0, len(names)))]


@dataclass(frozen=True)
class TrialSpec:
    seed: int
    object_placement: ObjectPlacement
    robot: RobotTrialConfig
    motion_rules: tuple[MotionRule, ...]
    task_description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "object_placement": self.object_placement.to_dict(),
            "robot": self.robot.to_dict(),
            "motion_rules": [rule.to_dict() for rule in self.motion_rules],
            "task_description": self.task_description,
        }


@dataclass
class StepRecord:
    observation_state: np.ndarray
    action: np.ndarray
    eef_pose: np.ndarray  # absolute TCP pose [x, y, z, qw, qx, qy, qz] (meters + quaternion)
    wrist_image: np.ndarray
    overhead_image: np.ndarray
    stage: str
    tcp_pos: list[float]
    target_pos: list[float]
    is_grasped: float
    lift_height: float
    env_success: bool
    effective_success: bool
    assisted_grasp: bool
