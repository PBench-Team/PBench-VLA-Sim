from __future__ import annotations

import hashlib
import json
from collections import Counter

from tasks.tic_tac_toe.split import (
    BOARD_POSITION_QUOTAS,
    DEFAULT_SPLIT_MANIFEST_PATH,
    TRAIN_SEEN_PRODUCTION_INDICES,
    board_position,
    heldout_rows,
    load_split_manifest,
    manifest_sha256,
    production_rows,
    train_seen_rows,
    validate_split_manifest,
)


def test_v1_data_plan_is_the_only_authoritative_manifest() -> None:
    assert hashlib.sha256(DEFAULT_SPLIT_MANIFEST_PATH.read_bytes()).hexdigest() == (
        "a493f8acd754af0d7efd8c76727033a6d94981abab811f596ee1ca1dc4caa8ed"
    )
    manifest = load_split_manifest()
    validate_split_manifest(manifest)
    assert manifest["schema"] == "tic_tac_toe_split_v1"
    assert manifest["version"] == "v1_seed42"
    assert manifest["manifest_sha256"] == manifest_sha256(manifest)
    assert manifest["manifest_sha256"] == (
        "cf114c9126337ef64bee74cb51d75e4f7bc3ef6b3ce81aa840c59055ba95a759"
    )


def test_production_is_exactly_the_first_150_v1_rows() -> None:
    manifest = load_split_manifest()
    production = production_rows(manifest)
    assert production == manifest["collection"]["production_300"][:150]
    assert len(production) == 150
    assert len({row["state_id"] for row in production}) == 150
    assert {row["optimal_cell"] for row in production} == set(range(9))
    assert Counter(board_position(row["layout_seed"]) for row in production) == (
        BOARD_POSITION_QUOTAS
    )


def test_benchmarks_are_frozen_views_without_orbit_leakage() -> None:
    manifest = load_split_manifest()
    production = production_rows(manifest)
    train_seen = train_seen_rows(manifest)
    heldout = heldout_rows(manifest)
    train_orbits = set(manifest["orbit_split"]["train"])
    heldout_orbits = set(manifest["orbit_split"]["heldout"])

    assert len(train_orbits) == 262
    assert len(heldout_orbits) == 66
    assert train_orbits.isdisjoint(heldout_orbits)
    assert len(TRAIN_SEEN_PRODUCTION_INDICES) == 25
    assert [row["state_id"] for row in train_seen] == [
        production[index]["state_id"] for index in TRAIN_SEEN_PRODUCTION_INDICES
    ]
    assert [row["layout_seed"] for row in train_seen] == list(
        range(200_000, 200_025)
    )
    benchmark_payload = json.dumps(
        [
            {"state_id": row["state_id"], "layout_seed": row["layout_seed"]}
            for row in train_seen
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert hashlib.sha256(benchmark_payload).hexdigest() == (
        "ec307070c065601e1d696d47870b1500a8df7f47827420e527d2662ae233bb94"
    )
    assert heldout == manifest["benchmarks"]["orbit_heldout_25"]
    assert all(row["symmetry_orbit_id"] in train_orbits for row in train_seen)
    assert all(row["symmetry_orbit_id"] in heldout_orbits for row in heldout)

    seed_sets = (
        {row["layout_seed"] for row in production},
        {row["layout_seed"] for row in train_seen},
        {row["layout_seed"] for row in heldout},
    )
    assert seed_sets[0].isdisjoint(seed_sets[1])
    assert seed_sets[0].isdisjoint(seed_sets[2])
    assert seed_sets[1].isdisjoint(seed_sets[2])
