from __future__ import annotations

from pathlib import Path

from so101_sim_robot.evaluation.benchmark import _new_output_dir as benchmark_output
from so101_sim_robot.evaluation.session import checkpoint_output_parts
from so101_sim_robot.evaluation.sweep import _new_output_dir as sweep_output


def test_openpi_step_is_nested_under_training_run(tmp_path: Path) -> None:
    checkpoint = tmp_path / "pi0_config" / "desk01_v21_full_01" / "5000"
    checkpoint.mkdir(parents=True)
    assert checkpoint_output_parts(checkpoint) == (
        "pi0_config",
        "desk01_v21_full_01",
        "5000",
    )

    output = sweep_output(tmp_path / "outputs", "desk01", "openpi", checkpoint)
    assert output.parent == (
        tmp_path
        / "outputs"
        / "desk01"
        / "auto"
        / "openpi"
        / "pi0_config"
        / "desk01_v21_full_01"
    )
    assert output.name.endswith("_5000")


def test_starvla_generic_checkpoint_directory_uses_experiment_name(
    tmp_path: Path,
) -> None:
    checkpoint = (
        tmp_path
        / "desk01_sim_qwenpi_v3"
        / "desk01_qwenpi_joint"
        / "checkpoints"
        / "steps_20000_pytorch_model.pt"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    assert checkpoint_output_parts(checkpoint) == (
        "desk01_sim_qwenpi_v3",
        "desk01_qwenpi_joint",
        "steps_20000_pytorch_model",
    )

    output = benchmark_output(
        tmp_path / "outputs",
        "desk01",
        "desk01_fixed_boxes_smoke_v1",
        "starvla",
        checkpoint,
        8,
    )
    assert output.parent == (
        tmp_path
        / "outputs"
        / "desk01"
        / "desk01_fixed_boxes_smoke_v1"
        / "starvla"
        / "desk01_sim_qwenpi_v3"
        / "desk01_qwenpi_joint"
    )
    assert output.name.endswith("_steps_20000_pytorch_model_h8")


def test_lerobot_pretrained_model_uses_run_and_numeric_step(tmp_path: Path) -> None:
    checkpoint = (
        tmp_path
        / "smolvla"
        / "desk01_eef_20k"
        / "output"
        / "checkpoints"
        / "020000"
        / "pretrained_model"
    )
    checkpoint.mkdir(parents=True)
    assert checkpoint_output_parts(checkpoint) == (
        "smolvla",
        "desk01_eef_20k",
        "020000",
    )
