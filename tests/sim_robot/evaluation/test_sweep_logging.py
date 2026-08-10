from __future__ import annotations

from pathlib import Path

from so101_sim_robot.evaluation.sweep import _emit_job_output


def test_control_log_is_relayed_once_with_prefix(
    tmp_path: Path,
    capsys,
) -> None:
    config = {"control_id": "h8_ema1", "output_dir": str(tmp_path)}
    log = tmp_path / "runner.log"
    log.write_text("episode started\npartial", encoding="utf-8")

    emitted = _emit_job_output(config, 0)
    assert emitted == 1
    assert "[h8_ema1] episode started" in capsys.readouterr().out

    log.write_text("episode started\npartial complete\n", encoding="utf-8")
    emitted = _emit_job_output(config, emitted)
    output = capsys.readouterr().out
    assert emitted == 2
    assert "[h8_ema1] partial complete" in output
    assert "episode started" not in output
