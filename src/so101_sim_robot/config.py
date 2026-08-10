"""Strict deployment configuration loading."""

from __future__ import annotations

from pathlib import Path

import yaml

from .tasks.registry import task_ids

TOP_LEVEL_KEYS = {
    "schema_version",
    "output_root",
    "dataset_root",
    "dataset_roots",
    "providers",
}


def load_config(path: Path) -> dict:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("deployment config must be an object")
    unknown = sorted(set(raw) - TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"deployment config contains unknown keys: {', '.join(unknown)}")
    schema_version = raw.get("schema_version")
    if schema_version not in {3, 4}:
        raise ValueError("deployment config schema_version must be 3 or 4")
    if not isinstance(raw.get("output_root"), str) or not raw["output_root"].strip():
        raise ValueError("output_root must be a non-empty path")
    output_root = Path(raw["output_root"]).expanduser().resolve()
    if schema_version == 3:
        if "dataset_roots" in raw:
            raise ValueError("schema v3 uses dataset_root, not dataset_roots")
        if not isinstance(raw.get("dataset_root"), str) or not raw["dataset_root"].strip():
            raise ValueError("dataset_root must be a non-empty path")
        dataset_root = Path(raw["dataset_root"]).expanduser().resolve()
        dataset_roots = {"desk01": str(dataset_root)}
    else:
        if "dataset_root" in raw:
            raise ValueError("schema v4 uses dataset_roots, not dataset_root")
        roots = raw.get("dataset_roots")
        if not isinstance(roots, dict) or not roots:
            raise ValueError("dataset_roots must be a non-empty task-to-path object")
        unknown_tasks = sorted(set(roots) - set(task_ids()))
        if unknown_tasks:
            raise ValueError(
                f"dataset_roots contains unsupported tasks: {', '.join(unknown_tasks)}"
            )
        dataset_roots = {}
        for task, value in roots.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"dataset_roots.{task} must be a non-empty path")
            dataset_roots[task] = str(Path(value).expanduser().resolve())
    providers = raw.get("providers")
    if not isinstance(providers, dict) or not providers:
        raise ValueError("providers must be a non-empty object")
    result = {
        "schema_version": schema_version,
        "output_root": str(output_root),
        "dataset_roots": dataset_roots,
        "providers": dict(providers),
        "config_path": str(path),
    }
    if schema_version == 3:
        result["dataset_root"] = dataset_roots["desk01"]
    return result
