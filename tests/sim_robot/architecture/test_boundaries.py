from __future__ import annotations

from pathlib import Path

from so101_sim_robot.evaluation.session import build_provenance

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "src/so101_sim_robot"
ACTIVE_PYTHON_ROOTS = (ROOT / "src", ROOT / "tasks", ROOT / "sim_collect_studio")


def _python_text(root: Path) -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in root.rglob("*.py"))


def test_model_framework_imports_are_confined_to_provider_workers() -> None:
    offenders: list[str] = []
    markers = (
        "deployment.model_server",
        "from openpi",
        "import openpi",
        "from lerobot",
        "import lerobot",
        "from mibot",
        "import mibot",
    )
    for path in PACKAGE.rglob("*.py"):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative in {
            "providers/starvla/worker.py",
            "providers/openpi/worker.py",
            "providers/smolvla/worker.py",
            "providers/xiaomi/worker.py",
        }:
            continue
        text = path.read_text(encoding="utf-8")
        if any(marker in text for marker in markers):
            offenders.append(relative)
    assert offenders == []


def test_common_layers_do_not_import_concrete_tasks() -> None:
    offenders: list[str] = []
    for layer in ("evaluation", "simulation", "protocol", "runtime"):
        for path in (PACKAGE / layer).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if (
                "so101_sim_robot.tasks.desk01_v2" in text
                or "so101_sim_robot.tasks.tic_tac_toe" in text
                or "tasks.desk01_v2" in text
                or "tasks.tic_tac_toe" in text
            ):
                offenders.append(path.relative_to(PACKAGE).as_posix())
    assert offenders == []


def test_tasks_do_not_import_evaluation_or_each_other() -> None:
    task_root = PACKAGE / "tasks"
    assert "so101_sim_robot.evaluation" not in _python_text(task_root)
    assert "so101_sim_robot.protocol" not in _python_text(task_root)
    assert "tasks.tic_tac_toe" not in _python_text(task_root / "desk01_v2")
    assert "tasks.desk01_v2" not in _python_text(task_root / "tic_tac_toe")


def test_production_code_does_not_import_tools() -> None:
    combined = _python_text(PACKAGE)
    assert "from tools" not in combined
    assert "import tools" not in combined


def test_active_code_does_not_import_nexus() -> None:
    offenders = []
    for root in ACTIVE_PYTHON_ROOTS:
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "from so101_nexus" in text or "import so101_nexus" in text:
                offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []


def test_project_dependencies_do_not_restore_nexus_or_gymnasium() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "so101-nexus" not in pyproject
    assert "so101_nexus" not in pyproject
    assert "gymnasium" not in pyproject


def test_removed_internal_modules_are_not_retained_as_shims() -> None:
    removed = {
        "auto_plan.py",
        "benchmark.py",
        "contracts.py",
        "images.py",
        "provider_api.py",
        "registry.py",
        "results.py",
        "runner.py",
        "sweep.py",
        "sweep_job.py",
    }
    assert {path.name for path in PACKAGE.iterdir() if path.is_file()} & removed == set()


def test_provenance_records_the_project_once() -> None:
    provenance = build_provenance(ROOT, ROOT)
    assert set(provenance) == {"project", "stack_lock", "provider_project"}
    assert "sim_runner" not in provenance
    assert "task_project" not in provenance
