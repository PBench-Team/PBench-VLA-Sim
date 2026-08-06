"""Strict deployment configuration loading."""

from __future__ import annotations

from pathlib import Path

import yaml

TOP_LEVEL_KEYS = {"schema_version", "output_root", "dataset_root", "providers"}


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
    if raw.get("schema_version") != 3:
        raise ValueError("deployment config schema_version must be 3")
    for name in ("output_root", "dataset_root"):
        if not isinstance(raw.get(name), str) or not raw[name].strip():
            raise ValueError(f"{name} must be a non-empty path")
    output_root = Path(raw["output_root"]).expanduser().resolve()
    dataset_root = Path(raw["dataset_root"]).expanduser().resolve()
    providers = raw.get("providers")
    if not isinstance(providers, dict) or not providers:
        raise ValueError("providers must be a non-empty object")
    return {
        "schema_version": 3,
        "output_root": str(output_root),
        "dataset_root": str(dataset_root),
        "providers": dict(providers),
        "config_path": str(path),
    }
