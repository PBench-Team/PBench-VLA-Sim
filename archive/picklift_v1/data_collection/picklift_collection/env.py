"""Environment factory for PickLift dataset collection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym

import so101_nexus_mujoco  # noqa: F401 - registers MuJoCo env IDs
from so101_nexus_core import (
    CubeObject,
    JointPositions,
    OverheadCamera,
    PickConfig,
    RobotConfig,
    WristCamera,
    YCBObject,
)

if TYPE_CHECKING:
    from so101_nexus_core.objects import SceneObject


def make_env(
    *,
    live: bool,
    objects: list[SceneObject] | None = None,
    n_distractors: int = 0,
    spawn_min_radius: float = 0.08,
    spawn_max_radius: float = 0.18,
    spawn_angle_half_range_deg: float = 120.0,
    wrist_camera_fov_min_deg: float = 95.0,
    wrist_camera_fov_max_deg: float = 95.0,
    wrist_camera_pitch_min_deg: float = -20.0,
    wrist_camera_pitch_max_deg: float = -20.0,
    wrist_camera_pos_x_noise: float = 0.0,
    wrist_camera_pos_y_noise: float = 0.0,
    wrist_camera_pos_z_noise: float = 0.0,
    camera_view_mode: str = "front",
    robot_init_qpos_noise: float = 0.0,
) -> gym.Env:
    if objects is None:
        objects = [
            CubeObject(color="red"),
            # CubeObject(color="blue"),
            # CubeObject(color="green"),
            # YCBObject("011_banana"),
            # YCBObject("058_golf_ball"),
        ]
    camera_kwargs = {"width": 640, "height": 480}
    config = PickConfig(
        objects=objects,
        n_distractors=n_distractors,
        obs_mode="visual",
        observations=[
            JointPositions(),
            WristCamera(
                **camera_kwargs,
                fov_deg_range=(wrist_camera_fov_min_deg, wrist_camera_fov_max_deg),
                pitch_deg_range=(wrist_camera_pitch_min_deg, wrist_camera_pitch_max_deg),
                pos_x_noise=wrist_camera_pos_x_noise,
                pos_y_center=0.06,
                pos_y_noise=wrist_camera_pos_y_noise,
                pos_z_center=-0.025,
                pos_z_noise=wrist_camera_pos_z_noise,
            ),
            OverheadCamera(**camera_kwargs, view_mode=camera_view_mode),
        ],
        robot=RobotConfig(grasp_force_threshold=1.0),
        robot_init_qpos_noise=robot_init_qpos_noise,
        reset_settle_frames=2,
        spawn_min_radius=spawn_min_radius,
        spawn_max_radius=spawn_max_radius,
        spawn_angle_half_range_deg=spawn_angle_half_range_deg,
        lift_threshold=0.04,
    )
    return gym.make(
        "MuJoCoPickLift-v1",
        config=config,
        render_mode="human" if live else "rgb_array",
        control_mode="pd_joint_pos",
        robot_init_qpos_noise=robot_init_qpos_noise,
    )
