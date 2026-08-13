"""Task-independent construction of negotiated policy observations."""

from __future__ import annotations

import io
import time
from typing import Any

import numpy as np
from PIL import Image

RAW_CAMERA_KEYS = {
    "wrist": "wrist_camera",
    "left_rear": "overhead_left_camera",
    "right_rear": "overhead_right_camera",
}


def _rgb(value: np.ndarray) -> Image.Image:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] not in {3, 4}:
        raise ValueError(f"expected HWC RGB image, got {array.shape}")
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(array))


def _center_crop_resize(image: Image.Image, height: int, width: int) -> Image.Image:
    source_ratio = image.width / image.height
    target_ratio = width / height
    if source_ratio > target_ratio:
        crop_width = max(1, round(image.height * target_ratio))
        left = (image.width - crop_width) // 2
        image = image.crop((left, 0, left + crop_width, image.height))
    else:
        crop_height = max(1, round(image.width / target_ratio))
        top = (image.height - crop_height) // 2
        image = image.crop((0, top, image.width, top + crop_height))
    return image.resize((width, height), Image.Resampling.BILINEAR)


def _letterbox(image: Image.Image, height: int, width: int) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.BILINEAR,
    )
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return canvas


def encode_image(value: np.ndarray, spec: dict) -> tuple[bytes, list[int]]:
    height, width = spec["target_size"]
    image = _rgb(value)
    geometry = spec["geometry"]
    if geometry == "resize":
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    elif geometry == "center_crop_resize":
        image = _center_crop_resize(image, height, width)
    elif geometry == "letterbox":
        image = _letterbox(image, height, width)
    else:
        raise ValueError(f"unsupported image geometry: {geometry}")
    encoding = spec["encoding"]
    stream = io.BytesIO()
    if encoding["format"] == "png":
        image.save(stream, format="PNG", compress_level=3)
    else:
        image.save(stream, format="JPEG", quality=int(encoding["quality"]))
    return stream.getvalue(), [height, width, 3]


class ObservationBuilder:
    """Build one episode's observations, including stateful EEF RPY unwrapping."""

    def __init__(self, env: Any, arm: Any, metadata: dict) -> None:
        self.env = env
        self.arm = arm
        self.metadata = metadata
        states = metadata["observation_spec"]["states"]
        if states not in (["joint_position"], ["eef_pose"]):
            raise ValueError(f"unsupported policy state contract: {states}")
        self.state_name = states[0]
        self._eef_helper = None
        self._previous_rpy: np.ndarray | None = None
        if self.state_name == "eef_pose":
            from tasks.common.eef_pose import EefPoseHelper

            self._eef_helper = EefPoseHelper(env.model, arm)

    def _state(self) -> np.ndarray:
        joints = np.asarray(self.env.data.qpos[self.arm.qadr], dtype=np.float64).reshape(6)
        if not np.isfinite(joints).all():
            raise RuntimeError("MuJoCo joint state contains NaN or Inf")
        if self.state_name == "joint_position":
            return joints.astype(np.float32)
        from tasks.common.eef_pose import unwrap_rpy

        pose = np.asarray(
            self._eef_helper.pose_from_data(self.env.data, float(joints[5])),
            dtype=np.float64,
        )
        if self._previous_rpy is not None:
            pose[3:6] = unwrap_rpy(pose[3:6], self._previous_rpy)
        self._previous_rpy = pose[3:6].copy()
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise RuntimeError("MuJoCo EEF pose contains NaN or Inf")
        return pose.astype(np.float32)

    def build(self, prompt: str) -> tuple[dict, dict]:
        started = time.perf_counter()
        rendered = self.env.render_cameras()
        images: dict[str, bytes] = {}
        shapes: dict[str, list[int]] = {}
        for spec in self.metadata["observation_spec"]["images"]:
            role = spec["role"]
            encoded, shape = encode_image(rendered[RAW_CAMERA_KEYS[role]], spec)
            images[role] = encoded
            shapes[role] = shape
        state = self._state()
        return (
            {
                "images": images,
                "states": {self.state_name: state.astype(float).tolist()},
                "prompt": prompt,
            },
            {
                "preprocess_ms": (time.perf_counter() - started) * 1000.0,
                "image_shapes": shapes,
                "transport_bytes": sum(len(value) for value in images.values()),
            },
        )


def build_observation(
    env: Any,
    arm: Any,
    prompt: str,
    metadata: dict,
) -> tuple[dict, dict]:
    """Compatibility wrapper for callers that build stateless joint observations."""
    return ObservationBuilder(env, arm, metadata).build(prompt)


__all__ = ["ObservationBuilder", "RAW_CAMERA_KEYS", "build_observation", "encode_image"]
