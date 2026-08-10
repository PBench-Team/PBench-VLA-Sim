from __future__ import annotations

import pytest

from so101_sim_robot.evaluation.selection import deterministic_sample


def _select(
    candidates: list[dict],
    *,
    namespace: str = "dataset",
    fingerprint: str = "manifest-sha256",
) -> list[int]:
    return [
        row["id"]
        for row in deterministic_sample(
            candidates,
            count=4,
            root_seed=42,
            namespace=namespace,
            fingerprint=fingerprint,
            unique_key=lambda row: row["id"],
        )
    ]


def test_selection_is_reproducible_and_candidate_order_independent() -> None:
    candidates = [{"id": index} for index in range(20)]
    expected = _select(candidates)
    assert _select(candidates) == expected
    assert _select(list(reversed(candidates))) == expected


def test_selection_uses_an_independent_dataset_namespace() -> None:
    candidates = [{"id": index} for index in range(20)]
    assert _select(candidates, namespace="dataset-a") != _select(
        candidates,
        namespace="dataset-b",
    )
    assert _select(candidates, fingerprint="manifest-a") != _select(
        candidates,
        fingerprint="manifest-b",
    )


def test_selection_rejects_duplicate_keys_and_insufficient_candidates() -> None:
    with pytest.raises(ValueError, match="duplicate keys"):
        deterministic_sample(
            [{"id": 1}, {"id": 1}],
            count=1,
            root_seed=42,
            namespace="dataset",
            fingerprint="manifest",
            unique_key=lambda row: row["id"],
        )
    with pytest.raises(ValueError, match="only 1 candidates"):
        deterministic_sample(
            [{"id": 1}],
            count=2,
            root_seed=42,
            namespace="dataset",
            fingerprint="manifest",
            unique_key=lambda row: row["id"],
        )
