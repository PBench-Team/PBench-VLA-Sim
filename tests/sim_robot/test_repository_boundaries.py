from __future__ import annotations

from pathlib import Path

from so101_sim_robot.runner import _build_provenance


def test_starvla_imports_are_confined_to_provider() -> None:
    root = Path(__file__).resolve().parents[2] / "src/so101_sim_robot"
    offenders = []
    for path in root.rglob("*.py"):
        if "providers/starvla" in path.as_posix():
            continue
        text = path.read_text(encoding="utf-8")
        if "deployment.model_server" in text or "starVLA" in text:
            offenders.append(path.relative_to(root).as_posix())
    assert offenders == []


def test_openpi_imports_are_confined_to_provider() -> None:
    root = Path(__file__).resolve().parents[2] / "src/so101_sim_robot"
    offenders = []
    for path in root.rglob("*.py"):
        if "providers/openpi" in path.as_posix():
            continue
        text = path.read_text(encoding="utf-8")
        if "from openpi" in text or "import openpi" in text:
            offenders.append(path.relative_to(root).as_posix())
    assert offenders == []


def test_runner_never_imports_legacy_eval() -> None:
    root = Path(__file__).resolve().parents[2] / "src"
    combined = "\n".join(path.read_text(encoding="utf-8") for path in root.rglob("*.py"))
    assert "examples.desk01_sim_qwenpi_v3.eval_files" not in combined


def test_merged_runner_records_the_project_once() -> None:
    root = Path(__file__).resolve().parents[2]
    provenance = _build_provenance(root, root)
    assert set(provenance) == {"project", "stack_lock", "provider_project"}
    assert "sim_runner" not in provenance
    assert "task_project" not in provenance
