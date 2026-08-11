"""Reusable deterministic selection for homogeneous episode candidates."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def _key_token(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def deterministic_sample(
    candidates: Sequence[T],
    *,
    count: int,
    root_seed: int,
    namespace: str,
    fingerprint: str,
    unique_key: Callable[[T], object],
) -> list[T]:
    """Select a stable subset independent of candidate and dataset ordering."""
    if count <= 0:
        raise ValueError("selection count must be positive")
    if root_seed < 0:
        raise ValueError("selection root_seed must be non-negative")
    if not namespace or not fingerprint:
        raise ValueError("selection namespace and fingerprint must be non-empty")

    keyed = []
    for candidate in candidates:
        key = unique_key(candidate)
        keyed.append((key, _key_token(key), candidate))
    tokens = [token for _, token, _ in keyed]
    if len(tokens) != len(set(tokens)):
        raise ValueError(f"selection candidates contain duplicate keys in {namespace}")
    if len(keyed) < count:
        raise ValueError(
            f"selection {namespace} has only {len(keyed)} candidates; need {count}"
        )

    try:
        ordered = sorted(keyed, key=lambda item: item[0])
    except TypeError:
        ordered = sorted(keyed, key=lambda item: item[1])
    payload = (
        f"so101-train-selection-v1\0{int(root_seed)}\0"
        f"{namespace}\0{fingerprint}"
    ).encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(payload).digest(), "big"))
    selected = rng.sample(ordered, count)
    try:
        selected.sort(key=lambda item: item[0])
    except TypeError:
        selected.sort(key=lambda item: item[1])
    return [candidate for _, _, candidate in selected]


__all__ = ["deterministic_sample"]
