"""Provider configuration and launch helpers."""

from __future__ import annotations

import os
from pathlib import Path

from so101_sim_robot.protocol.contracts import SUPPORTED_CONTROL_HZ

CONFIG_KEYS = {
    "label",
    "project_root",
    "python",
    "checkpoint_roots",
    "options",
    "startup_timeout",
}


def validate_base_config(raw: dict, provider_id: str, option_keys: set[str]) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"{provider_id} config must be an object")
    unknown = sorted(set(raw) - CONFIG_KEYS)
    if unknown:
        raise ValueError(f"{provider_id} config contains unknown keys: {', '.join(unknown)}")
    root = Path(str(raw.get("project_root") or "")).expanduser().resolve()
    python = Path(str(raw.get("python") or "")).expanduser()
    if not python.is_absolute():
        python = (Path.cwd() / python).absolute()
    if not root.is_dir():
        raise FileNotFoundError(f"{provider_id}.project_root does not exist: {root}")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"{provider_id}.python is not executable: {python}")
    root_values = raw.get("checkpoint_roots")
    if not isinstance(root_values, list) or not root_values:
        raise ValueError(f"{provider_id}.checkpoint_roots must be a non-empty list")
    checkpoint_roots = []
    for value in root_values:
        path = Path(str(value)).expanduser()
        checkpoint_roots.append((path if path.is_absolute() else root / path).resolve())
    if any(not path.is_dir() for path in checkpoint_roots):
        missing = [str(path) for path in checkpoint_roots if not path.is_dir()]
        raise FileNotFoundError(f"{provider_id} checkpoint roots do not exist: {missing}")
    options = raw.get("options") or {}
    if not isinstance(options, dict):
        raise ValueError(f"{provider_id}.options must be an object")
    unknown_options = sorted(set(options) - option_keys)
    if unknown_options:
        raise ValueError(
            f"{provider_id}.options contains unknown keys: {', '.join(unknown_options)}"
        )
    timeout = float(raw.get("startup_timeout", 600.0))
    if timeout <= 0:
        raise ValueError(f"{provider_id}.startup_timeout must be positive")
    return {
        "label": str(raw.get("label") or provider_id),
        "project_root": str(root),
        # Do not resolve this symlink: venv/bin/python commonly points at the
        # base interpreter, and dereferencing it silently drops the venv.
        "python": str(python),
        "checkpoint_roots": [str(path) for path in checkpoint_roots],
        "options": dict(options),
        "startup_timeout": timeout,
    }


def validate_checkpoint_in_roots(checkpoint: Path, roots: list[str]) -> Path:
    path = checkpoint.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    allowed = [Path(value).resolve() for value in roots]
    if not any(path.is_relative_to(root) for root in allowed):
        raise ValueError(f"checkpoint is outside configured roots: {path}")
    return path


def offline_env(gpus: tuple[int, ...]) -> dict[str, str]:
    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(value) for value in gpus)
    return env


def validate_control_hz(value: object, *, context: str) -> int:
    try:
        supported = value in SUPPORTED_CONTROL_HZ
    except TypeError as error:
        raise ValueError(f"{context} must be one of {SUPPORTED_CONTROL_HZ}") from error
    if not supported or isinstance(value, bool):
        raise ValueError(f"{context} must be one of {SUPPORTED_CONTROL_HZ}")
    return int(value)
