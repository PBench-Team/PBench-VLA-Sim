"""Build the frozen three-camera policy input for desk_place_all evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from tasks.desk_place_all.scene import DeskPlaceAllEnv


POLICY_IMAGE_SIZE = (224, 224)


def _resize_policy_image(image: np.ndarray) -> np.ndarray:
    """Match the unconditional PIL resize used by the training loader."""
    return np.asarray(Image.fromarray(np.asarray(image)).resize(POLICY_IMAGE_SIZE))


def build_policy_example(
    env: DeskPlaceAllEnv,
    *,
    instruction: str,
    state: np.ndarray,
) -> dict:
    """Return the policy request in the same camera order used for training."""
    images = env.render_cameras()
    return {
        "image": [
            _resize_policy_image(images["wrist_camera"]),
            _resize_policy_image(images["overhead_left_camera"]),
            _resize_policy_image(images["overhead_right_camera"]),
        ],
        "lang": instruction,
        "state": np.asarray(state),
    }
