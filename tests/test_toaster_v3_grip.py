from __future__ import annotations

from tasks.toaster_v2.replay.retarget import CARRY_SQUEEZE_RAD
from tasks.toaster_v3 import cli
from tasks.toaster_v3.grip import DEFAULT_GRIP_SQUEEZE_RAD, extra_grip_squeeze


def test_default_squeeze_matches_v2_carry_constant() -> None:
    assert DEFAULT_GRIP_SQUEEZE_RAD == CARRY_SQUEEZE_RAD == 0.06


def test_extra_grip_squeeze_patches_run_pass_and_restores() -> None:
    import tasks.toaster_v2.replay.runner as runner

    original = runner._run_pass
    captured: dict[str, float] = {}

    def fake(*args, **kwargs):
        captured["grip_squeeze_rad"] = float(kwargs.get("grip_squeeze_rad", 0.0))
        return "ok"

    runner._run_pass = fake
    try:
        with extra_grip_squeeze(0.0):
            assert runner._run_pass is fake
            assert runner._run_pass() == "ok"
            assert captured["grip_squeeze_rad"] == 0.0
        with extra_grip_squeeze(0.06):
            assert runner._run_pass is not fake
            assert runner._run_pass() == "ok"
            assert captured["grip_squeeze_rad"] == 0.06
        assert runner._run_pass is fake
    finally:
        runner._run_pass = original


def test_eval_parser_accepts_grip_squeeze() -> None:
    args = cli._build_parser().parse_args(
        ["eval", "--policy", "frozen", "--grip-squeeze-rad", "0.06", "--no-video"]
    )
    assert args.grip_squeeze_rad == 0.06
