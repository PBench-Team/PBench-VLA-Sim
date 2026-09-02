"""Strict deployment configuration loading."""

from __future__ import annotations

from pathlib import Path

import yaml

TOP_LEVEL_KEYS = {
    "schema_version",
    "output_root",
    "providers",
}


def load_config(path: Path) -> dict:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError("deployment config must be an object")
    unknown = sorted(set(raw) - TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(
            f"deployment config contains unknown keys: {', '.join(unknown)}"
        )
    schema_version = raw.get("schema_version")
    if schema_version != 5:
        raise ValueError("deployment config schema_version must be 5")
    if not isinstance(raw.get("output_root"), str) or not raw["output_root"].strip():
        raise ValueError("output_root must be a non-empty path")
    output_root = Path(raw["output_root"]).expanduser().resolve()
    providers = raw.get("providers")
    if not isinstance(providers, dict) or not providers:
        raise ValueError("providers must be a non-empty object")
    result = {
        "schema_version": schema_version,
        "output_root": str(output_root),
        "providers": dict(providers),
        "config_path": str(path),
    }
    return result
