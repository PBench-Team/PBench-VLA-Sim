"""Task-plan hashing and stable dataset identifiers."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_key(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-") or "dataset"
    suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{suffix}"


__all__ = ["canonical_sha256", "dataset_key", "file_sha256"]
