"""Validation for the SO101 simulation policy handshake and actions."""

from __future__ import annotations

from typing import Any

import numpy as np

PROTOCOL_VERSION = "so101-sim-policy-v1"
EEF_PROTOCOL_VERSION = "so101-sim-policy-v2"
ROBOT_TYPE = "so101"
EEF_ROBOT_TYPE = "sim_so101"
SUPPORTED_CONTROL_HZ = (25, 30, 50)
CAMERA_ROLES = ("wrist", "left_rear", "right_rear")
GEOMETRIES = {"resize", "center_crop_resize", "letterbox"}
IMAGE_FORMATS = {"png", "jpeg"}
ACTION_REPRESENTATION = "joint_position"
ACTION_UNITS = "mujoco_radians"
ACTION_DIM = 6
EEF_ACTION_REPRESENTATION = "eef_pose"
EEF_ACTION_DIM = 7
EEF_ACTION_SPEC = {
    "representation": EEF_ACTION_REPRESENTATION,
    "kind": "absolute",
    "dim": EEF_ACTION_DIM,
    "coordinate_frame": "robot_base",
    "components": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
    "units": ["meter", "meter", "meter", "radian", "radian", "radian", "radian"],
    "rotation_representation": "euler_rpy",
    "rotation_convention": "extrinsic_xyz_Rz_yaw_Ry_pitch_Rx_roll",
    "rotation_continuity": "episode_unwrapped_nearest_2pi_branch",
}


def _validate_training_data(value: Any) -> dict:
    if not isinstance(value, dict) or set(value) != {"task", "data_mix", "datasets"}:
        raise ValueError("training_data must contain task, data_mix, and datasets")
    task = value.get("task")
    if not isinstance(task, str) or not task:
        raise ValueError("training_data.task must be non-empty")
    data_mix = value.get("data_mix")
    datasets = value.get("datasets")
    if not isinstance(data_mix, str) or not data_mix:
        raise ValueError("training_data.data_mix must be non-empty")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("training_data.datasets must be non-empty")
    normalized = []
    names: set[str] = set()
    for item in datasets:
        if not isinstance(item, dict) or set(item) != {"name", "weight", "robot_type"}:
            raise ValueError("training dataset must contain name, weight, and robot_type")
        name = item.get("name")
        robot_type = item.get("robot_type")
        try:
            weight = float(item.get("weight"))
        except (TypeError, ValueError) as error:
            raise ValueError("training dataset weight must be positive") from error
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or not isinstance(robot_type, str)
            or not robot_type
            or not np.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"invalid training dataset: {item}")
        names.add(name)
        normalized.append({"name": name, "weight": weight, "robot_type": robot_type})
    return {"task": task, "data_mix": data_mix, "datasets": normalized}


def _validate_image_spec(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("image spec must be an object")
    allowed = {"role", "target_size", "geometry", "color_space", "encoding"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"image spec contains unknown keys: {', '.join(unknown)}")
    role = value.get("role")
    if role not in CAMERA_ROLES:
        raise ValueError(f"unsupported camera role: {role!r}")
    target = value.get("target_size")
    if (
        not isinstance(target, list)
        or len(target) != 2
        or any(not isinstance(item, int) or not 1 <= item <= 2048 for item in target)
    ):
        raise ValueError("target_size must be [H, W] with values in [1, 2048]")
    geometry = value.get("geometry")
    if geometry not in GEOMETRIES:
        raise ValueError(f"unsupported image geometry: {geometry!r}")
    if value.get("color_space") != "RGB":
        raise ValueError("image color_space must be RGB")
    encoding = value.get("encoding")
    if not isinstance(encoding, dict) or encoding.get("format") not in IMAGE_FORMATS:
        raise ValueError("image encoding.format must be png or jpeg")
    encoding_unknown = sorted(set(encoding) - {"format", "quality"})
    if encoding_unknown:
        raise ValueError(f"image encoding contains unknown keys: {encoding_unknown}")
    normalized_encoding = {"format": encoding["format"]}
    if encoding["format"] == "jpeg":
        quality = encoding.get("quality")
        if not isinstance(quality, int) or not 1 <= quality <= 100:
            raise ValueError("jpeg quality must be in [1, 100]")
        normalized_encoding["quality"] = quality
    elif "quality" in encoding:
        raise ValueError("png encoding cannot declare quality")
    return {
        "role": role,
        "target_size": list(target),
        "geometry": geometry,
        "color_space": "RGB",
        "encoding": normalized_encoding,
    }


def validate_handshake(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("policy handshake must be an object")
    allowed = {
        "protocol_version",
        "provider_id",
        "adapter_version",
        "model_path",
        "robot_type",
        "observation_spec",
        "action_spec",
        "chunk_size",
        "control_hz",
        "capabilities",
        "model_metadata",
        "training_data",
        "batching",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"policy handshake contains unknown keys: {', '.join(unknown)}")
    protocol_version = value.get("protocol_version")
    if protocol_version not in {PROTOCOL_VERSION, EEF_PROTOCOL_VERSION}:
        raise ValueError(
            f"policy protocol must be {PROTOCOL_VERSION} or {EEF_PROTOCOL_VERSION}"
        )
    expected_robot_type = (
        ROBOT_TYPE if protocol_version == PROTOCOL_VERSION else EEF_ROBOT_TYPE
    )
    if value.get("robot_type") != expected_robot_type:
        raise ValueError(f"policy robot_type must be {expected_robot_type}")
    for name in ("provider_id", "adapter_version", "model_path"):
        if not str(value.get(name) or "").strip():
            raise ValueError(f"policy {name} must be non-empty")
    control_hz = value.get("control_hz")
    if isinstance(control_hz, bool) or control_hz not in SUPPORTED_CONTROL_HZ:
        raise ValueError(f"policy control_hz must be one of {SUPPORTED_CONTROL_HZ}")
    chunk_size = value.get("chunk_size")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("policy chunk_size must be positive")
    observation = value.get("observation_spec")
    if not isinstance(observation, dict) or set(observation) != {"images", "states", "prompt"}:
        raise ValueError("observation_spec must contain images, states, and prompt")
    images = observation.get("images")
    if not isinstance(images, list) or len(images) != len(CAMERA_ROLES):
        raise ValueError("policy must declare exactly three camera images")
    normalized_images = [_validate_image_spec(item) for item in images]
    roles = [item["role"] for item in normalized_images]
    if set(roles) != set(CAMERA_ROLES) or len(roles) != len(set(roles)):
        raise ValueError(f"policy camera roles must be exactly {list(CAMERA_ROLES)}")
    expected_state = (
        ACTION_REPRESENTATION
        if protocol_version == PROTOCOL_VERSION
        else EEF_ACTION_REPRESENTATION
    )
    states = observation.get("states")
    allowed_states = ([expected_state], [ACTION_REPRESENTATION, EEF_ACTION_REPRESENTATION])
    if states not in allowed_states:
        raise ValueError(f"policy states must be one of {list(allowed_states)}")
    if observation.get("prompt") is not True:
        raise ValueError("policy prompt must be true")
    action = value.get("action_spec")
    expected_action = (
        {
            "representation": ACTION_REPRESENTATION,
            "kind": "absolute",
            "dim": ACTION_DIM,
            "units": ACTION_UNITS,
        }
        if protocol_version == PROTOCOL_VERSION
        else EEF_ACTION_SPEC
    )
    if action != expected_action:
        raise ValueError(f"policy action_spec must be {expected_action}")
    capabilities = value.get("capabilities")
    if not isinstance(capabilities, dict) or set(capabilities) != {
        "reset",
        "inference_seed",
        "multiplex_sessions",
    }:
        raise ValueError(
            "capabilities must contain reset, inference_seed, and multiplex_sessions"
        )
    if capabilities.get("reset") is not True or not isinstance(
        capabilities.get("inference_seed"), bool
    ) or not isinstance(capabilities.get("multiplex_sessions"), bool):
        raise ValueError("invalid policy capabilities")
    if "model_metadata" in value and not isinstance(value["model_metadata"], dict):
        raise ValueError("model_metadata must be an object")
    normalized = dict(value)
    normalized["observation_spec"] = dict(observation)
    normalized["observation_spec"]["images"] = normalized_images
    if "training_data" in value:
        normalized["training_data"] = _validate_training_data(value["training_data"])
    if "batching" in value:
        batching = value["batching"]
        expected_keys = {"mode", "batch_size", "padding"}
        if not isinstance(batching, dict) or set(batching) != expected_keys:
            raise ValueError(
                "policy batching must contain mode, batch_size, and padding"
            )
        if batching.get("mode") != "fixed_padded":
            raise ValueError("policy batching mode must be fixed_padded")
        if batching.get("batch_size") not in {2, 4}:
            raise ValueError("policy batching batch_size must be 2 or 4")
        if batching.get("padding") != "repeat_last":
            raise ValueError("policy batching padding must be repeat_last")
        normalized["batching"] = dict(batching)
    return normalized


def validate_actions(
    value: Any,
    chunk_size: int,
    action_dim: int = ACTION_DIM,
) -> np.ndarray:
    actions = np.asarray(value, dtype=np.float32)
    expected = (int(chunk_size), int(action_dim))
    if actions.shape != expected:
        raise ValueError(f"policy returned actions with shape {actions.shape}, expected {expected}")
    if not np.isfinite(actions).all():
        raise ValueError("policy returned NaN or Inf actions")
    return actions
