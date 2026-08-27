"""Reproducible scene and motion diversity for Microwave episodes."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np

from tasks.assets.microwave.model import (
    DRAWER_HANDLE_LOCAL_Y_M,
    DRAWER_OPENING_CENTER_LOCAL_M,
    DRAWER_OPENING_HALF_XY_M,
    MICROWAVE_ROOT_POSITION_M,
    TIRAMISU_HALF_SIZE_M,
    TIRAMISU_INITIAL_CENTER_M,
    MicrowavePose,
)
from tasks.microwave.catalog import get_task

EpisodeProfile = Literal["baseline", "collection", "robustness"]
PathTemplate = Literal["reference", "high_clearance", "wide_standoff"]
TempoProfile = Literal["p10", "p50", "p90"]

EPISODE_PROFILES: tuple[EpisodeProfile, ...] = (
    "baseline",
    "collection",
    "robustness",
)
PATH_TEMPLATES: tuple[PathTemplate, ...] = (
    "reference",
    "high_clearance",
    "wide_standoff",
)
TEMPO_PROFILES: tuple[TempoProfile, ...] = ("p10", "p50", "p90")

DOOR_COLLECTION_RANGE_RAD = tuple(np.deg2rad((95.0, 125.0)))
DOOR_ROBUSTNESS_RANGE_RAD = tuple(np.deg2rad((10.0, 150.0)))
_DOOR_ROBUSTNESS_NOMINAL_RANGE_RAD = tuple(np.deg2rad((100.0, 120.0)))
DRAWER_COLLECTION_RANGE_M = (0.095, 0.108)
DRAWER_ROBUSTNESS_RANGE_M = (0.015, 0.110)
KNOB_LEFT_COLLECTION_RANGE_RAD = tuple(np.deg2rad((-90.0, -80.0)))
KNOB_RIGHT_COLLECTION_RANGE_RAD = tuple(np.deg2rad((-10.0, 0.0)))
DOOR_HOOK_X_SCREEN_M = tuple(value / 1000.0 for value in (-10, -5, 0, 5, 10, 15, 20))
DOOR_HOOK_X_FROZEN_SCREEN_M = tuple(value / 1000.0 for value in (-10, -5, 0, 5))
DOOR_PULL_ANGLE_SCREEN_RAD = tuple(np.deg2rad((-5.0, 0.0, 5.0)))
DOOR_HOOK_TRANSITION_RANGE_RAD = tuple(np.deg2rad((20.0, 35.0)))
DRAWER_HOOK_X_COLLECTION_RANGE_M = (-0.005, 0.0)
TIRAMISU_RELEASE_MARGIN_M = 0.005
TIRAMISU_RELEASE_CENTER_EXCLUSION_M = 0.006
TIRAMISU_RIGHT_INITIAL_MAX_OBJECT_X_M = 0.160
TIRAMISU_RIGHT_INITIAL_Y_RANGE_M = (0.100, 0.150)
TIRAMISU_RIGHT_DRAWER_CLEARANCE_M = 0.010

# Ratios are P10/P50/P90 episode lengths from the two frozen human exports.
_TEMPO_SCALE_BY_TASK: Mapping[str, tuple[float, float, float]] = {
    "open_door": (0.914, 1.0, 1.122),
    "close_door": (0.916, 1.0, 1.227),
    "pull_drawer": (0.943, 1.0, 1.189),
    "push_drawer": (0.907, 1.0, 1.080),
    "place_tiramisu_in_drawer": (0.897, 1.0, 1.080),
    "open_door_then_pull_drawer": (0.899, 1.0, 1.192),
    "push_drawer_then_close_door": (0.839, 1.0, 1.107),
    "turn_knob_left_to_right": (0.821, 1.0, 1.164),
    "turn_knob_right_to_left": (0.864, 1.0, 1.191),
    "turn_knob_right_to_left_then_open_door_then_pull_drawer": (
        0.852,
        1.0,
        1.486,
    ),
    "place_tiramisu_in_drawer_then_push_drawer_then_close_door_then_"
    "turn_knob_left_to_right": (0.875, 1.0, 1.386),
}


@dataclass(frozen=True)
class TiramisuEpisodePose:
    initial_center_m: tuple[float, float, float]
    initial_yaw_rad: float
    release_center_xy_m: tuple[float, float]
    requested_side: Literal["left", "right"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_center_m": list(self.initial_center_m),
            "initial_yaw_rad": self.initial_yaw_rad,
            "release_center_xy_m": list(self.release_center_xy_m),
            "requested_side": self.requested_side,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TiramisuEpisodePose:
        return cls(
            initial_center_m=tuple(float(item) for item in value["initial_center_m"]),
            initial_yaw_rad=float(value["initial_yaw_rad"]),
            release_center_xy_m=tuple(
                float(item) for item in value["release_center_xy_m"]
            ),
            requested_side=str(value["requested_side"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class MicrowaveEpisodeConfig:
    schema_version: int
    task_id: str
    seed: int
    profile: EpisodeProfile
    initial_pose: MicrowavePose
    path_template: PathTemplate
    tempo_profile: TempoProfile
    tempo_scale: float
    door_hook_x_offset_m: float
    door_pull_direction_offset_rad: float
    door_hook_transition_rad: float
    door_final_angle_rad: float
    drawer_hook_x_offset_m: float
    drawer_final_extension_m: float
    knob_final_angle_rad: float
    tiramisu: TiramisuEpisodePose | None = None

    def __post_init__(self) -> None:
        canonical = get_task(self.task_id).task_id
        if canonical != self.task_id:
            raise ValueError("episode config task_id must be canonical")
        if self.schema_version != 1:
            raise ValueError("unsupported microwave episode config schema")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("episode seed must be an integer")
        if self.profile not in EPISODE_PROFILES:
            raise ValueError(f"unknown episode profile {self.profile!r}")
        if self.path_template not in PATH_TEMPLATES:
            raise ValueError(f"unknown path template {self.path_template!r}")
        if self.tempo_profile not in TEMPO_PROFILES:
            raise ValueError(f"unknown tempo profile {self.tempo_profile!r}")
        scalars = (
            self.tempo_scale,
            self.door_hook_x_offset_m,
            self.door_pull_direction_offset_rad,
            self.door_hook_transition_rad,
            self.door_final_angle_rad,
            self.drawer_hook_x_offset_m,
            self.drawer_final_extension_m,
            self.knob_final_angle_rad,
        )
        if not all(math.isfinite(value) for value in scalars):
            raise ValueError("episode config scalars must be finite")
        if self.tempo_scale <= 0.0:
            raise ValueError("tempo_scale must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "seed": self.seed,
            "profile": self.profile,
            "initial_pose": {
                "drawer_extension_m": self.initial_pose.drawer_extension_m,
                "door_angle_rad": self.initial_pose.door_angle_rad,
                "lever_angle_rad": self.initial_pose.lever_angle_rad,
            },
            "path_template": self.path_template,
            "tempo_profile": self.tempo_profile,
            "tempo_scale": self.tempo_scale,
            "door_hook_x_offset_m": self.door_hook_x_offset_m,
            "door_pull_direction_offset_rad": (self.door_pull_direction_offset_rad),
            "door_hook_transition_rad": self.door_hook_transition_rad,
            "door_final_angle_rad": self.door_final_angle_rad,
            "drawer_hook_x_offset_m": self.drawer_hook_x_offset_m,
            "drawer_final_extension_m": self.drawer_final_extension_m,
            "knob_final_angle_rad": self.knob_final_angle_rad,
            "tiramisu": None if self.tiramisu is None else self.tiramisu.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MicrowaveEpisodeConfig:
        pose = value["initial_pose"]
        tiramisu = value.get("tiramisu")
        return cls(
            schema_version=int(value["schema_version"]),
            task_id=str(value["task_id"]),
            seed=int(value["seed"]),
            profile=str(value["profile"]),  # type: ignore[arg-type]
            initial_pose=MicrowavePose(
                drawer_extension_m=float(pose["drawer_extension_m"]),
                door_angle_rad=float(pose["door_angle_rad"]),
                lever_angle_rad=float(pose["lever_angle_rad"]),
            ),
            path_template=str(value["path_template"]),  # type: ignore[arg-type]
            tempo_profile=str(value["tempo_profile"]),  # type: ignore[arg-type]
            tempo_scale=float(value["tempo_scale"]),
            door_hook_x_offset_m=float(value["door_hook_x_offset_m"]),
            door_pull_direction_offset_rad=float(
                value["door_pull_direction_offset_rad"]
            ),
            door_hook_transition_rad=float(value["door_hook_transition_rad"]),
            door_final_angle_rad=float(value["door_final_angle_rad"]),
            drawer_hook_x_offset_m=float(value["drawer_hook_x_offset_m"]),
            drawer_final_extension_m=float(value["drawer_final_extension_m"]),
            knob_final_angle_rad=float(value["knob_final_angle_rad"]),
            tiramisu=(
                None if tiramisu is None else TiramisuEpisodePose.from_dict(tiramisu)
            ),
        )


def _rng(task_id: str, seed: int, profile: str, stream: str) -> np.random.Generator:
    payload = f"microwave-v1\0{task_id}\0{seed}\0{profile}\0{stream}".encode()
    entropy = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return np.random.default_rng(entropy)


def _uniform(
    task_id: str,
    seed: int,
    profile: str,
    stream: str,
    bounds: tuple[float, float],
) -> float:
    return float(_rng(task_id, seed, profile, stream).uniform(*bounds))


def _choice(
    task_id: str,
    seed: int,
    profile: str,
    stream: str,
    values: tuple[Any, ...],
) -> Any:
    index = int(_rng(task_id, seed, profile, stream).integers(0, len(values)))
    return values[index]


def tiramisu_initial_xy_bounds(
    pose: MicrowavePose,
    yaw_rad: float,
    side: Literal["left", "right"],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the live geometric sampling bounds for a Tiramisu initial pose."""

    c, s = abs(math.cos(yaw_rad)), abs(math.sin(yaw_rad))
    projected_half_x = c * TIRAMISU_HALF_SIZE_M[0] + s * TIRAMISU_HALF_SIZE_M[1]
    projected_half_y = s * TIRAMISU_HALF_SIZE_M[0] + c * TIRAMISU_HALF_SIZE_M[1]
    if side == "left":
        return (-0.195, -0.070), (0.130, 0.230)
    drawer_front_y = (
        MICROWAVE_ROOT_POSITION_M[1] + DRAWER_HANDLE_LOCAL_Y_M - pose.drawer_extension_m
    )
    safe_y_max = min(
        TIRAMISU_RIGHT_INITIAL_Y_RANGE_M[1],
        drawer_front_y - projected_half_y - TIRAMISU_RIGHT_DRAWER_CLEARANCE_M,
    )
    if safe_y_max <= TIRAMISU_RIGHT_INITIAL_Y_RANGE_M[0]:
        raise ValueError("right Tiramisu region has no drawer-safe Y range")
    return (
        (0.075, TIRAMISU_RIGHT_INITIAL_MAX_OBJECT_X_M - projected_half_x),
        (TIRAMISU_RIGHT_INITIAL_Y_RANGE_M[0], safe_y_max),
    )


def _sample_tiramisu(
    task_id: str,
    seed: int,
    profile: EpisodeProfile,
    pose: MicrowavePose,
) -> TiramisuEpisodePose:
    if profile == "baseline":
        side: Literal["left", "right"] = "left"
        center = tuple(float(value) for value in TIRAMISU_INITIAL_CENTER_M)
        yaw = 0.0
    else:
        side = _choice(task_id, seed, profile, "tiramisu_side", ("left", "right"))
        yaw = _uniform(
            task_id,
            seed,
            profile,
            "tiramisu_initial_yaw",
            (-math.pi, math.pi),
        )
        x_bounds, y_bounds = tiramisu_initial_xy_bounds(pose, yaw, side)
        center = (
            _uniform(task_id, seed, profile, "tiramisu_initial_x", x_bounds),
            _uniform(task_id, seed, profile, "tiramisu_initial_y", y_bounds),
            float(TIRAMISU_HALF_SIZE_M[2] + 0.0005),
        )

    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    projected_half_x = c * TIRAMISU_HALF_SIZE_M[0] + s * TIRAMISU_HALF_SIZE_M[1]
    projected_half_y = s * TIRAMISU_HALF_SIZE_M[0] + c * TIRAMISU_HALF_SIZE_M[1]
    available_x = (
        DRAWER_OPENING_HALF_XY_M[0] - projected_half_x - TIRAMISU_RELEASE_MARGIN_M
    )
    available_y = (
        DRAWER_OPENING_HALF_XY_M[1] - projected_half_y - TIRAMISU_RELEASE_MARGIN_M
    )
    if available_x <= 0.0 or available_y <= 0.0:
        raise ValueError("tiramisu cannot fit in the drawer with the requested yaw")
    drawer_center = np.asarray(MICROWAVE_ROOT_POSITION_M[:2], dtype=float) + np.array(
        [
            DRAWER_OPENING_CENTER_LOCAL_M[0],
            DRAWER_OPENING_CENTER_LOCAL_M[1] - pose.drawer_extension_m,
        ]
    )
    if profile == "baseline":
        release_xy = (float(drawer_center[0] + 0.010), float(drawer_center[1] - 0.004))
    else:
        release_x_sign = _choice(
            task_id,
            seed,
            profile,
            "tiramisu_release_x_sign",
            (-1.0, 1.0),
        )
        release_x_magnitude = _uniform(
            task_id,
            seed,
            profile,
            "tiramisu_release_x",
            (TIRAMISU_RELEASE_CENTER_EXCLUSION_M, 0.35 * available_x),
        )
        release_xy = (
            float(drawer_center[0] + release_x_sign * release_x_magnitude),
            float(
                drawer_center[1]
                + _uniform(
                    task_id,
                    seed,
                    profile,
                    "tiramisu_release_y",
                    (-0.85 * available_y, -0.35 * available_y),
                )
            ),
        )
    return TiramisuEpisodePose(
        initial_center_m=center,
        initial_yaw_rad=yaw,
        release_center_xy_m=release_xy,
        requested_side=side,
    )


def sample_episode_config(
    task_id: str | int,
    seed: int,
    profile: EpisodeProfile = "baseline",
) -> MicrowaveEpisodeConfig:
    """Sample one deterministic Microwave scene and expert-parameter instance."""

    if profile not in EPISODE_PROFILES:
        raise ValueError(f"unknown episode profile {profile!r}")
    spec = get_task(task_id)
    canonical = spec.task_id
    base = spec.initial_pose
    has_initial_open_door = base.door_angle_rad > 0.0
    has_initial_open_drawer = base.drawer_extension_m > 0.0
    starts_right = spec.steps[0] == "turn_knob_right_to_left"
    has_left_turn = "turn_knob_left_to_right" in spec.steps

    if profile == "baseline":
        pose = base
        path_template: PathTemplate = "reference"
        tempo_profile: TempoProfile = "p50"
        door_hook_x = 0.0
        door_pull_angle = 0.0
        door_transition = float(np.deg2rad(22.0))
        door_final = float(np.deg2rad(110.0))
        drawer_hook_x = 0.0
        drawer_final = 0.100
        if starts_right:
            knob_final = KNOB_LEFT_COLLECTION_RANGE_RAD[0]
        elif has_left_turn:
            knob_final = KNOB_RIGHT_COLLECTION_RANGE_RAD[1]
        else:
            knob_final = pose.lever_angle_rad
    else:
        if starts_right:
            lever = _uniform(
                canonical,
                seed,
                profile,
                "initial_lever",
                KNOB_RIGHT_COLLECTION_RANGE_RAD,
            )
        elif has_left_turn:
            lever = _uniform(
                canonical,
                seed,
                profile,
                "initial_lever",
                KNOB_LEFT_COLLECTION_RANGE_RAD,
            )
        else:
            lever = float(np.deg2rad(-90.0))
        if has_initial_open_door:
            if profile == "robustness":
                door_bounds = (
                    DOOR_ROBUSTNESS_RANGE_RAD
                    if spec.steps[0] == "close_door"
                    else _DOOR_ROBUSTNESS_NOMINAL_RANGE_RAD
                )
            else:
                door_bounds = DOOR_COLLECTION_RANGE_RAD
            door = _uniform(canonical, seed, profile, "initial_door", door_bounds)
        else:
            door = base.door_angle_rad
        if has_initial_open_drawer:
            drawer_bounds = (
                DRAWER_ROBUSTNESS_RANGE_M
                if profile == "robustness" and spec.steps[0] == "push_drawer"
                else DRAWER_COLLECTION_RANGE_M
            )
            drawer = _uniform(canonical, seed, profile, "initial_drawer", drawer_bounds)
        else:
            drawer = base.drawer_extension_m
        pose = MicrowavePose(
            drawer_extension_m=drawer,
            door_angle_rad=door,
            lever_angle_rad=lever,
        )
        path_template = _choice(
            canonical, seed, profile, "path_template", PATH_TEMPLATES
        )
        tempo_profile = _choice(
            canonical, seed, profile, "tempo_profile", TEMPO_PROFILES
        )
        if profile == "robustness":
            door_hook_x = _choice(
                canonical, seed, profile, "door_hook_x", DOOR_HOOK_X_SCREEN_M
            )
            door_pull_angle = _choice(
                canonical,
                seed,
                profile,
                "door_pull_angle",
                DOOR_PULL_ANGLE_SCREEN_RAD,
            )
        else:
            door_hook_x = _uniform(
                canonical,
                seed,
                profile,
                "door_hook_x",
                (
                    DOOR_HOOK_X_FROZEN_SCREEN_M[0],
                    DOOR_HOOK_X_FROZEN_SCREEN_M[-1],
                ),
            )
            door_pull_angle = _uniform(
                canonical,
                seed,
                profile,
                "door_pull_angle",
                (float(np.deg2rad(-5.0)), float(np.deg2rad(5.0))),
            )
        door_transition = _uniform(
            canonical,
            seed,
            profile,
            "door_hook_transition",
            DOOR_HOOK_TRANSITION_RANGE_RAD,
        )
        door_final_bounds = (
            _DOOR_ROBUSTNESS_NOMINAL_RANGE_RAD
            if profile == "robustness"
            else DOOR_COLLECTION_RANGE_RAD
        )
        door_final = _uniform(canonical, seed, profile, "door_final", door_final_bounds)
        drawer_hook_x = _uniform(
            canonical,
            seed,
            profile,
            "drawer_hook_x",
            DRAWER_HOOK_X_COLLECTION_RANGE_M,
        )
        drawer_final = _uniform(
            canonical,
            seed,
            profile,
            "drawer_final",
            DRAWER_COLLECTION_RANGE_M,
        )
        if starts_right:
            knob_final = KNOB_LEFT_COLLECTION_RANGE_RAD[0]
        elif has_left_turn:
            knob_final = KNOB_RIGHT_COLLECTION_RANGE_RAD[1]
        else:
            knob_final = pose.lever_angle_rad

    tempo_index = TEMPO_PROFILES.index(tempo_profile)
    tempo_scale = _TEMPO_SCALE_BY_TASK[canonical][tempo_index]
    tiramisu = (
        _sample_tiramisu(canonical, seed, profile, pose)
        if "place_tiramisu_in_drawer" in spec.steps
        else None
    )
    return MicrowaveEpisodeConfig(
        schema_version=1,
        task_id=canonical,
        seed=seed,
        profile=profile,
        initial_pose=pose,
        path_template=path_template,
        tempo_profile=tempo_profile,
        tempo_scale=tempo_scale,
        door_hook_x_offset_m=door_hook_x,
        door_pull_direction_offset_rad=door_pull_angle,
        door_hook_transition_rad=door_transition,
        door_final_angle_rad=door_final,
        drawer_hook_x_offset_m=drawer_hook_x,
        drawer_final_extension_m=drawer_final,
        knob_final_angle_rad=knob_final,
        tiramisu=tiramisu,
    )


__all__ = [
    "DOOR_COLLECTION_RANGE_RAD",
    "DOOR_HOOK_TRANSITION_RANGE_RAD",
    "DOOR_HOOK_X_FROZEN_SCREEN_M",
    "DOOR_HOOK_X_SCREEN_M",
    "DOOR_PULL_ANGLE_SCREEN_RAD",
    "DOOR_ROBUSTNESS_RANGE_RAD",
    "DRAWER_COLLECTION_RANGE_M",
    "DRAWER_HOOK_X_COLLECTION_RANGE_M",
    "DRAWER_ROBUSTNESS_RANGE_M",
    "EPISODE_PROFILES",
    "EpisodeProfile",
    "MicrowaveEpisodeConfig",
    "PATH_TEMPLATES",
    "PathTemplate",
    "TEMPO_PROFILES",
    "TempoProfile",
    "TiramisuEpisodePose",
    "sample_episode_config",
    "tiramisu_initial_xy_bounds",
]
