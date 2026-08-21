from __future__ import annotations

from pathlib import Path

import pytest

from tasks.desk01_v2.expert.merge import _aggregate_manifest


def _manifest(action_hold_control_ticks: int | None = 2) -> dict:
    manifest = {
        "target_expert_success_rate": 0.8,
        "minimum_reliability_samples": 20,
    }
    if action_hold_control_ticks is not None:
        manifest["action_hold_control_ticks"] = action_hold_control_ticks
    return manifest


def _aggregate(manifests: list[dict]) -> dict:
    return _aggregate_manifest(
        [Path(f"shard-{index}") for index in range(len(manifests))],
        manifests,
        [],
        [],
    )


def test_aggregate_manifest_preserves_action_hold_contract() -> None:
    assert _aggregate([_manifest(), _manifest()])["action_hold_control_ticks"] == 2


def test_aggregate_manifest_rejects_missing_or_mismatched_action_hold() -> None:
    with pytest.raises(ValueError, match="missing required manifest field"):
        _aggregate([_manifest(), _manifest(None)])
    with pytest.raises(ValueError, match="shards disagree"):
        _aggregate([_manifest(2), _manifest(1)])
