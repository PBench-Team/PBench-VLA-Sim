from __future__ import annotations

from tasks.tic_tac_toe.split import (
    build_v1_split_manifest,
    manifest_sha256,
    validate_v1_split_manifest,
)


def test_v1_split_has_exact_counts_and_zero_orbit_leakage() -> None:
    manifest = build_v1_split_manifest()
    validate_v1_split_manifest(manifest)
    train = set(manifest["orbit_split"]["train"])
    heldout = set(manifest["orbit_split"]["heldout"])
    assert len(train) == 262
    assert len(heldout) == 66
    assert train.isdisjoint(heldout)
    assert len(manifest["collection"]["production_300"]) == 300
    assert len(manifest["collection"]["pilot_20"]) == 20
    assert len(manifest["benchmarks"]["train_seen_25"]) == 25
    assert len(manifest["benchmarks"]["orbit_heldout_25"]) == 25


def test_v1_split_is_reproducible_and_keeps_rare_strata_in_train() -> None:
    first = build_v1_split_manifest()
    second = build_v1_split_manifest()
    assert first == second
    assert first["manifest_sha256"] == manifest_sha256(first)
    strata = {row["stratum"]: row for row in first["strata"]}
    for name in ("black_n2/strategic", "white_n1/strategic"):
        assert strata[name]["total_orbits"] == 1
        assert strata[name]["heldout_orbits"] == 0
        assert strata[name]["train_orbits"] == 1
        assert strata[name]["production_states"] >= 1


def test_v1_benchmark_layout_seeds_are_unseen() -> None:
    manifest = build_v1_split_manifest()
    production = manifest["collection"]["production_300"]
    train_seen = manifest["benchmarks"]["train_seen_25"]
    heldout = manifest["benchmarks"]["orbit_heldout_25"]
    production_seeds = {row["layout_seed"] for row in production}
    train_seen_seeds = {row["layout_seed"] for row in train_seen}
    heldout_seeds = {row["layout_seed"] for row in heldout}
    assert production_seeds.isdisjoint(train_seen_seeds)
    assert production_seeds.isdisjoint(heldout_seeds)
    assert train_seen_seeds.isdisjoint(heldout_seeds)
    assert {row["state_id"] for row in train_seen} <= {
        row["state_id"] for row in production
    }
