from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from so101_sim_robot.evaluation.benchmark import _new_output_dir
from so101_sim_robot.evaluation.session import checkpoint_output_parts
from so101_sim_robot.protocol.telemetry import utc_now


def test_checkpoint_output_parts_and_pbench_path(tmp_path: Path) -> None:
    checkpoint = tmp_path / "pi0_config" / "mixed_run_01" / "5000"
    checkpoint.mkdir(parents=True)
    assert checkpoint_output_parts(checkpoint) == ("pi0_config", "mixed_run_01", "5000")
    output = _new_output_dir(tmp_path / "outputs", "pbench_v1", "openpi", checkpoint, 8)
    assert (
        output.parent
        == tmp_path / "outputs" / "pbench_v1" / "openpi" / "pi0_config" / "mixed_run_01"
    )
    assert output.name.endswith("_5000_h8")


def test_new_output_dir_uses_system_local_time(tmp_path: Path) -> None:
    checkpoint = tmp_path / "pi0_config" / "mixed_run_01" / "5000"
    checkpoint.mkdir(parents=True)
    frozen = datetime(2026, 9, 5, 18, 18, 53, tzinfo=timezone(timedelta(hours=8)))

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return frozen.replace(tzinfo=None)
            return frozen.astimezone(tz)

    with patch("so101_sim_robot.evaluation.benchmark.datetime", FrozenDateTime):
        output = _new_output_dir(
            tmp_path / "outputs", "pbench_v1", "openpi", checkpoint, 8
        )
    assert output.name.startswith("20260905181853_")


def test_utc_now_uses_system_timezone() -> None:
    parsed = datetime.fromisoformat(utc_now())
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == datetime.now().astimezone().utcoffset()
