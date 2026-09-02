from __future__ import annotations

from pathlib import Path

from so101_sim_robot.evaluation.benchmark import _new_output_dir
from so101_sim_robot.evaluation.session import checkpoint_output_parts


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
