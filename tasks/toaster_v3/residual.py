"""Zero the v2 tool residual and grasp-follow for furniture-pose replay.

toaster_v2 applies ``LAYOUT_RESIDUAL_M`` in the arm warp and walks a grasp onto
a jittered slice.  v3 leaves the clip alone: residual is zero, and a bread
offset must not drag the gripper.  Patches stay local so v2 source is untouched.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

_ZERO = {
    "toaster": np.zeros(3),
    "container": np.zeros(3),
}


def zero_residual(_layout_id: int) -> dict[str, np.ndarray]:
    return {owner: value.copy() for owner, value in _ZERO.items()}


def empty_slice_offsets(*_args: Any, **_kwargs: Any) -> dict[int, np.ndarray]:
    return {}


@contextmanager
def without_tool_residual() -> Iterator[None]:
    import tasks.toaster_v2.replay.retarget as retarget
    import tasks.toaster_v2.replay.runner as runner

    original_residual = retarget.object_residual_m
    original_offsets = retarget.grasp_slice_offsets
    original_runner_offsets = runner.grasp_slice_offsets
    retarget.object_residual_m = zero_residual
    retarget.grasp_slice_offsets = empty_slice_offsets
    runner.grasp_slice_offsets = empty_slice_offsets
    try:
        yield
    finally:
        retarget.object_residual_m = original_residual
        retarget.grasp_slice_offsets = original_offsets
        runner.grasp_slice_offsets = original_runner_offsets


__all__ = ["empty_slice_offsets", "without_tool_residual", "zero_residual"]
