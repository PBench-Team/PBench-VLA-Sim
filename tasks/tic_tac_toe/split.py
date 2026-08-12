"""Frozen D4-orbit split and collection selections."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tasks.tic_tac_toe.catalog import load_states

SPLIT_SCHEMA = "tic_tac_toe_split_v1"
SPLIT_VERSION = "v1_seed42"
SPLIT_SEED = 42
TRAIN_ORBIT_COUNT = 262
HELDOUT_ORBIT_COUNT = 66
PRODUCTION_EPISODE_COUNT = 300
PILOT_INSTANCE_COUNT = 20
BENCHMARK_EPISODE_COUNT = 25

Stratum = tuple[str, int, str]


def _stratum(state: dict[str, Any]) -> Stratum:
    return (
        state["side_to_move"],
        int(state["occupied_count"]),
        state["tactic"],
    )


def _stratum_key(stratum: Stratum) -> str:
    side, occupied_count, tactic = stratum
    return f"{side}_n{occupied_count}/{tactic}"


def _rank(seed: int, namespace: str, value: str) -> bytes:
    return hashlib.sha256(
        f"tic-tac-toe-split-v1\0{seed}\0{namespace}\0{value}".encode()
    ).digest()


def _ranked(values: Iterable[str], *, seed: int, namespace: str) -> list[str]:
    return sorted(values, key=lambda value: (_rank(seed, namespace, value), value))


def _allocate(
    weights: dict[Stratum, int],
    total: int,
    *,
    minimums: dict[Stratum, int] | None = None,
    caps: dict[Stratum, int] | None = None,
) -> dict[Stratum, int]:
    """Allocate an exact total by largest remainder with explicit bounds."""
    keys = sorted(weights, key=_stratum_key)
    minimums = minimums or {key: 0 for key in keys}
    caps = caps or {key: total for key in keys}
    result = {key: int(minimums.get(key, 0)) for key in keys}
    if sum(result.values()) > total:
        raise ValueError("allocation minimums exceed total")
    if sum(int(caps.get(key, total)) for key in keys) < total:
        raise ValueError("allocation caps cannot satisfy total")
    weight_total = sum(weights.values())
    if weight_total <= 0:
        raise ValueError("allocation weights must be positive")
    ideals = {key: total * weights[key] / weight_total for key in keys}
    for key in keys:
        floor = int(ideals[key])
        result[key] = min(max(result[key], floor), int(caps.get(key, total)))
    while sum(result.values()) < total:
        candidates = [key for key in keys if result[key] < int(caps.get(key, total))]
        if not candidates:
            raise ValueError("allocation exhausted its caps")
        key = max(
            candidates,
            key=lambda item: (
                ideals[item] - result[item],
                weights[item],
                _stratum_key(item),
            ),
        )
        result[key] += 1
    while sum(result.values()) > total:
        candidates = [key for key in keys if result[key] > int(minimums.get(key, 0))]
        if not candidates:
            raise ValueError("allocation cannot respect its minimums")
        key = min(
            candidates,
            key=lambda item: (
                ideals[item] - result[item],
                weights[item],
                _stratum_key(item),
            ),
        )
        result[key] -= 1
    return result


def _selection_rows(
    state_ids: list[str],
    *,
    states_by_id: dict[str, dict[str, Any]],
    seed_base: int,
) -> list[dict[str, Any]]:
    rows = []
    for index, state_id in enumerate(state_ids):
        state = states_by_id[state_id]
        rows.append(
            {
                "state_id": state_id,
                "layout_seed": seed_base + index,
                "symmetry_orbit_id": state["symmetry_orbit_id"],
                "side_to_move": state["side_to_move"],
                "bucket_id": state["bucket_id"],
                "occupied_count": state["occupied_count"],
                "tactic": state["tactic"],
                "optimal_cell": state["optimal_cell"],
            }
        )
    return rows


def _select_stratified(
    members: dict[Stratum, list[str]],
    count: int,
    *,
    seed: int,
    namespace: str,
) -> list[str]:
    nonempty = {key: values for key, values in members.items() if values}
    allocation = _allocate(
        {key: len(values) for key, values in nonempty.items()},
        count,
        minimums={key: 1 for key in nonempty},
        caps={key: len(values) for key, values in nonempty.items()},
    )
    selected = []
    for key, values in nonempty.items():
        selected.extend(
            _ranked(values, seed=seed, namespace=f"{namespace}/{_stratum_key(key)}")[
                : allocation[key]
            ]
        )
    return _ranked(selected, seed=seed, namespace=f"{namespace}/schedule")


def manifest_sha256(manifest: dict[str, Any]) -> str:
    payload = {
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_split_manifest() -> dict[str, Any]:
    states = list(load_states())
    states_by_id = {state["state_id"]: state for state in states}
    orbit_strata: dict[str, Stratum] = {}
    orbits_by_stratum: dict[Stratum, set[str]] = defaultdict(set)
    for state in states:
        orbit = state["symmetry_orbit_id"]
        stratum = _stratum(state)
        previous = orbit_strata.setdefault(orbit, stratum)
        if previous != stratum:
            raise RuntimeError(f"orbit {orbit} crosses strata")
        orbits_by_stratum[stratum].add(orbit)

    orbit_weights = {key: len(value) for key, value in orbits_by_stratum.items()}
    heldout_caps = {
        key: 0 if len(value) == 1 else len(value) - 1
        for key, value in orbits_by_stratum.items()
    }
    heldout_allocation = _allocate(
        orbit_weights,
        HELDOUT_ORBIT_COUNT,
        caps=heldout_caps,
    )
    heldout_orbits: set[str] = set()
    for key, orbits in orbits_by_stratum.items():
        ranked = _ranked(
            orbits,
            seed=SPLIT_SEED,
            namespace=f"heldout-orbits/{_stratum_key(key)}",
        )
        heldout_orbits.update(ranked[: heldout_allocation[key]])
    all_orbits = set(orbit_strata)
    train_orbits = all_orbits - heldout_orbits

    train_states_by_stratum: dict[Stratum, list[str]] = defaultdict(list)
    heldout_states_by_stratum: dict[Stratum, list[str]] = defaultdict(list)
    for state in states:
        destination = (
            heldout_states_by_stratum
            if state["symmetry_orbit_id"] in heldout_orbits
            else train_states_by_stratum
        )
        destination[_stratum(state)].append(state["state_id"])

    production_ids = _select_stratified(
        train_states_by_stratum,
        PRODUCTION_EPISODE_COUNT,
        seed=SPLIT_SEED,
        namespace="production-300",
    )
    production_rows = _selection_rows(
        production_ids,
        states_by_id=states_by_id,
        seed_base=100_000,
    )
    production_by_stratum: dict[Stratum, list[str]] = defaultdict(list)
    for state_id in production_ids:
        production_by_stratum[_stratum(states_by_id[state_id])].append(state_id)
    train_seen_ids = _select_stratified(
        production_by_stratum,
        BENCHMARK_EPISODE_COUNT,
        seed=SPLIT_SEED,
        namespace="benchmark-train-seen-25",
    )
    heldout_ids = _select_stratified(
        heldout_states_by_stratum,
        BENCHMARK_EPISODE_COUNT,
        seed=SPLIT_SEED,
        namespace="benchmark-orbit-heldout-25",
    )
    pilot_ids = _select_stratified(
        production_by_stratum,
        PILOT_INSTANCE_COUNT,
        seed=SPLIT_SEED,
        namespace="pilot-20",
    )
    production_by_id = {row["state_id"]: row for row in production_rows}
    pilot_rows = [dict(production_by_id[state_id]) for state_id in pilot_ids]

    strata = []
    for key in sorted(orbits_by_stratum, key=_stratum_key):
        strata.append(
            {
                "stratum": _stratum_key(key),
                "catalog_states": sum(1 for state in states if _stratum(state) == key),
                "total_orbits": len(orbits_by_stratum[key]),
                "train_orbits": len(orbits_by_stratum[key] - heldout_orbits),
                "heldout_orbits": len(orbits_by_stratum[key] & heldout_orbits),
                "production_states": sum(
                    1
                    for state_id in production_ids
                    if _stratum(states_by_id[state_id]) == key
                ),
            }
        )

    manifest: dict[str, Any] = {
        "schema": SPLIT_SCHEMA,
        "version": SPLIT_VERSION,
        "task": "tic_tac_toe",
        "seed": SPLIT_SEED,
        "catalog": {"states": len(states), "symmetry_orbits": len(all_orbits)},
        "orbit_split": {
            "train_count": len(train_orbits),
            "heldout_count": len(heldout_orbits),
            "train": sorted(train_orbits),
            "heldout": sorted(heldout_orbits),
        },
        "strata": strata,
        "collection": {
            "production_300": production_rows,
            "pilot_20": pilot_rows,
        },
        "benchmarks": {
            "train_seen_25": _selection_rows(
                train_seen_ids,
                states_by_id=states_by_id,
                seed_base=200_000,
            ),
            "orbit_heldout_25": _selection_rows(
                heldout_ids,
                states_by_id=states_by_id,
                seed_base=300_000,
            ),
        },
        "notes": {
            "orbit_isolation": "D4 symmetry_orbit_id is disjoint across train and heldout",
            "rare_train_only_strata": ["black_n2/strategic", "white_n1/strategic"],
            "heldout_coverage_exclusions": [
                "black_n2/strategic",
                "white_n1/strategic",
            ],
            "layout_seed_contract": (
                "production, train-seen, and orbit-heldout use disjoint seed ranges"
            ),
        },
    }
    manifest["manifest_sha256"] = manifest_sha256(manifest)
    validate_split_manifest(manifest)
    return manifest


def validate_split_manifest(manifest: dict[str, Any]) -> None:
    errors: list[str] = []
    if manifest.get("schema") != SPLIT_SCHEMA:
        errors.append("split schema mismatch")
    if manifest.get("manifest_sha256") != manifest_sha256(manifest):
        errors.append("manifest sha256 mismatch")
    orbit_split = manifest.get("orbit_split", {})
    train_orbits = set(orbit_split.get("train", []))
    heldout_orbits = set(orbit_split.get("heldout", []))
    if len(train_orbits) != TRAIN_ORBIT_COUNT:
        errors.append(
            f"train orbit count is {len(train_orbits)}, expected {TRAIN_ORBIT_COUNT}"
        )
    if len(heldout_orbits) != HELDOUT_ORBIT_COUNT:
        errors.append(
            f"heldout orbit count is {len(heldout_orbits)}, expected {HELDOUT_ORBIT_COUNT}"
        )
    if train_orbits & heldout_orbits:
        errors.append("train and heldout orbits overlap")
    collection = manifest.get("collection", {})
    production = collection.get("production_300", [])
    pilot = collection.get("pilot_20", [])
    if len(production) != PRODUCTION_EPISODE_COUNT:
        errors.append("production selection does not contain 300 states")
    if len({row["state_id"] for row in production}) != len(production):
        errors.append("production state ids are not unique")
    if len(pilot) != PILOT_INSTANCE_COUNT:
        errors.append("pilot selection does not contain 20 states")
    if not {row["state_id"] for row in pilot} <= {
        row["state_id"] for row in production
    }:
        errors.append("pilot states are not a production subset")
    production_strata = {
        (row["side_to_move"], row["occupied_count"], row["tactic"])
        for row in production
    }
    if len(production_strata) != 18:
        errors.append("production selection does not cover all 18 nonempty strata")
    train_seen = manifest.get("benchmarks", {}).get("train_seen_25", [])
    orbit_heldout = manifest.get("benchmarks", {}).get("orbit_heldout_25", [])
    if len(train_seen) != BENCHMARK_EPISODE_COUNT:
        errors.append("train-seen selection does not contain 25 states")
    if len(orbit_heldout) != BENCHMARK_EPISODE_COUNT:
        errors.append("orbit-heldout selection does not contain 25 states")
    if not all(row["symmetry_orbit_id"] in train_orbits for row in production):
        errors.append("production contains a heldout orbit")
    if not all(row["symmetry_orbit_id"] in train_orbits for row in train_seen):
        errors.append("train-seen contains a heldout orbit")
    if not all(row["symmetry_orbit_id"] in heldout_orbits for row in orbit_heldout):
        errors.append("orbit-heldout contains a training orbit")
    seed_sets = [
        {row["layout_seed"] for row in production},
        {row["layout_seed"] for row in train_seen},
        {row["layout_seed"] for row in orbit_heldout},
    ]
    if any(
        seed_sets[left] & seed_sets[right] for left in range(3) for right in range(left)
    ):
        errors.append("layout seed ranges overlap")
    if errors:
        raise ValueError("; ".join(errors))


def write_split_manifest(path: Path) -> dict[str, Any]:
    manifest = build_split_manifest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def load_split_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    validate_split_manifest(manifest)
    return manifest


__all__ = [
    "BENCHMARK_EPISODE_COUNT",
    "HELDOUT_ORBIT_COUNT",
    "PILOT_INSTANCE_COUNT",
    "PRODUCTION_EPISODE_COUNT",
    "SPLIT_SCHEMA",
    "SPLIT_SEED",
    "SPLIT_VERSION",
    "TRAIN_ORBIT_COUNT",
    "build_split_manifest",
    "load_split_manifest",
    "manifest_sha256",
    "validate_split_manifest",
    "write_split_manifest",
]
