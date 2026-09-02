"""Authoritative project-local SO101 MuJoCo model paths."""

from __future__ import annotations

from pathlib import Path


SO101_MODEL_DIR = Path(__file__).resolve().parents[1] / "assets/robotstudio_so101"
SO101_MODEL_XML = SO101_MODEL_DIR / "so101.xml"


__all__ = ["SO101_MODEL_DIR", "SO101_MODEL_XML"]
