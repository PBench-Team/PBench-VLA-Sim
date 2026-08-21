from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

from so101_sim_robot.config import load_config
from so101_sim_robot.providers.common import validate_base_config
from so101_sim_robot.providers.registry import provider_ids


def test_config_is_strict_and_registry_discovers_plugins(tmp_path: Path) -> None:
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    config_path = tmp_path / "deployment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 4,
                "output_root": str(tmp_path / "outputs"),
                "dataset_roots": {"desk01_v2": str(tmp_path / "datasets")},
                "providers": {
                    "test_provider": {
                        "project_root": str(tmp_path),
                        "python": sys.executable,
                        "checkpoint_roots": [str(checkpoint_root)],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert load_config(config_path)["output_root"] == str((tmp_path / "outputs").resolve())
    assert load_config(config_path)["dataset_roots"] == {
        "desk01_v2": str((tmp_path / "datasets").resolve())
    }
    assert provider_ids() == ["openpi", "smolvla", "starvla", "xiaomi"]
    value = yaml.safe_load(config_path.read_text())
    value["surprise"] = True
    config_path.write_text(yaml.safe_dump(value), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_config(config_path)


def test_config_rejects_removed_task_project_root(tmp_path: Path) -> None:
    config_path = tmp_path / "deployment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 4,
                "task_project_root": str(tmp_path),
                "output_root": str(tmp_path / "outputs"),
                "dataset_roots": {"desk01_v2": str(tmp_path / "datasets")},
                "providers": {"test_provider": {}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="task_project_root"):
        load_config(config_path)


def test_config_requires_dataset_roots(tmp_path: Path) -> None:
    config_path = tmp_path / "deployment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 4,
                "output_root": str(tmp_path / "outputs"),
                "providers": {"test_provider": {}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dataset_roots"):
        load_config(config_path)


def test_schema_v4_normalizes_task_dataset_roots(tmp_path: Path) -> None:
    config_path = tmp_path / "deployment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 4,
                "output_root": str(tmp_path / "outputs"),
                "dataset_roots": {
                    "desk01_v2": str(tmp_path / "desk"),
                    "tic_tac_toe": str(tmp_path / "tic"),
                },
                "providers": {"test_provider": {}},
            }
        ),
        encoding="utf-8",
    )
    value = load_config(config_path)
    assert value["schema_version"] == 4
    assert value["dataset_roots"] == {
        "desk01_v2": str((tmp_path / "desk").resolve()),
        "tic_tac_toe": str((tmp_path / "tic").resolve()),
    }
    assert "dataset_root" not in value

    raw = yaml.safe_load(config_path.read_text())
    raw["dataset_root"] = str(tmp_path / "legacy")
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys: dataset_root"):
        load_config(config_path)


def test_provider_config_preserves_python_symlink(tmp_path: Path) -> None:
    project = tmp_path / "project"
    checkpoints = project / "checkpoints"
    checkpoints.mkdir(parents=True)
    link = tmp_path / "venv-python"
    link.symlink_to(sys.executable)
    config = validate_base_config(
        {
            "project_root": str(project),
            "python": str(link),
            "checkpoint_roots": [str(checkpoints)],
        },
        "test",
        set(),
    )
    assert config["python"] == str(link)
