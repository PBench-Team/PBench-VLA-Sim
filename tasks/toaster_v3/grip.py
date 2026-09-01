"""Uniform extra jaw close for furniture-pose replay.

v2 already subtracts ``grip_squeeze_rad`` from the gripper joint on every
frame.  Frozen v3 left it at zero.  A missed spatial grasp of tens of
millimetres will not be saved by a few millimetres of pad travel; this only
tests whether the pads were commanded too open on an otherwise aligned pick.
v2 source is not modified: the hook is patched locally around ``replay_task``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from tasks.toaster_v2.replay.retarget import CARRY_SQUEEZE_RAD

DEFAULT_GRIP_SQUEEZE_RAD = CARRY_SQUEEZE_RAD


@contextmanager
def extra_grip_squeeze(grip_squeeze_rad: float) -> Iterator[None]:
    import tasks.toaster_v2.replay.runner as runner

    squeeze = float(grip_squeeze_rad)
    original = runner._run_pass

    def wrapped(*args, **kwargs):
        kwargs["grip_squeeze_rad"] = squeeze
        return original(*args, **kwargs)

    if squeeze == 0.0:
        yield
        return
    runner._run_pass = wrapped
    try:
        yield
    finally:
        runner._run_pass = original


__all__ = ["DEFAULT_GRIP_SQUEEZE_RAD", "extra_grip_squeeze"]
