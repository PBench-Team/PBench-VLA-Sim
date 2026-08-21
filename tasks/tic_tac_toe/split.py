"""Read-only access to the frozen v1 tic-tac-toe data plan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

SPLIT_SCHEMA = "tic_tac_toe_split_v1"
SPLIT_VERSION = "v1_seed42"
SPLIT_SEED = 42
SPLIT_MANIFEST_SHA256 = (
    "cf114c9126337ef64bee74cb51d75e4f7bc3ef6b3ce81aa840c59055ba95a759"
)
TRAIN_ORBIT_COUNT = 262
HELDOUT_ORBIT_COUNT = 66
PRODUCTION_SOURCE_COUNT = 300
PRODUCTION_EPISODE_COUNT = 150
BENCHMARK_EPISODE_COUNT = 25
BOARD_POSITION_QUOTAS = {"left_rear": 100, "right_rear": 50}
DEFAULT_SPLIT_MANIFEST_PATH = Path(__file__).with_name("data") / "v1_split_seed42.json"

# Frozen v1 production-row indices used for the 25-state train-seen benchmark.
# Keeping only indices avoids duplicating the full v1 rows in another manifest.
TRAIN_SEEN_PRODUCTION_INDICES = (
    60,
    53,
    97,
    27,
    40,
    71,
    128,
    34,
    61,
    77,
    123,
    39,
    74,
    68,
    130,
    149,
    73,
    31,
    44,
    38,
    91,
    45,
    25,
    132,
    118,
)

BoardPosition = Literal["left_rear", "right_rear"]
BenchmarkSplit = Literal["train_seen", "heldout"]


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


def board_position(layout_seed: int) -> BoardPosition:
    if layout_seed < 0:
        raise ValueError("layout_seed must be non-negative")
    return "right_rear" if layout_seed % 3 == 2 else "left_rear"


def production_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the formal 150-episode view of the frozen v1 production order."""
    rows = manifest["collection"]["production_300"]
    return [dict(row) for row in rows[:PRODUCTION_EPISODE_COUNT]]


def train_seen_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the frozen train-seen benchmark drawn from production first 150."""
    production = production_rows(manifest)
    rows = []
    for benchmark_index, production_index in enumerate(
        TRAIN_SEEN_PRODUCTION_INDICES
    ):
        row = dict(production[production_index])
        row["layout_seed"] = 200_000 + benchmark_index
        rows.append(row)
    return rows


def heldout_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in manifest["benchmarks"]["orbit_heldout_25"]]


def benchmark_rows(
    manifest: dict[str, Any], split: BenchmarkSplit
) -> list[dict[str, Any]]:
    if split == "train_seen":
        return train_seen_rows(manifest)
    if split == "heldout":
        return heldout_rows(manifest)
    raise ValueError(f"unsupported benchmark split {split!r}")


def validate_split_manifest(manifest: dict[str, Any]) -> None:
    errors: list[str] = []
    if manifest.get("schema") != SPLIT_SCHEMA:
        errors.append("split schema mismatch")
    if manifest.get("version") != SPLIT_VERSION:
        errors.append("split version mismatch")
    if manifest.get("seed") != SPLIT_SEED:
        errors.append("split seed mismatch")
    if manifest.get("manifest_sha256") != manifest_sha256(manifest):
        errors.append("manifest sha256 mismatch")
    if manifest.get("manifest_sha256") != SPLIT_MANIFEST_SHA256:
        errors.append("manifest is not the frozen v1 data plan")

    orbit_split = manifest.get("orbit_split", {})
    train_orbits = set(orbit_split.get("train", []))
    heldout_orbits = set(orbit_split.get("heldout", []))
    if len(train_orbits) != TRAIN_ORBIT_COUNT:
        errors.append("train orbit count mismatch")
    if len(heldout_orbits) != HELDOUT_ORBIT_COUNT:
        errors.append("heldout orbit count mismatch")
    if train_orbits & heldout_orbits:
        errors.append("train and heldout orbits overlap")

    source = manifest.get("collection", {}).get("production_300", [])
    if len(source) != PRODUCTION_SOURCE_COUNT:
        errors.append("v1 production source does not contain 300 rows")
        production = []
    else:
        production = source[:PRODUCTION_EPISODE_COUNT]
    if len({row.get("state_id") for row in production}) != len(production):
        errors.append("production first 150 state ids are not unique")
    if {int(row.get("optimal_cell", -1)) for row in production} != set(range(9)):
        errors.append("production first 150 does not cover all nine target cells")
    board_counts = {
        position: sum(
            board_position(int(row["layout_seed"])) == position
            for row in production
        )
        for position in BOARD_POSITION_QUOTAS
    }
    if board_counts != BOARD_POSITION_QUOTAS:
        errors.append("production first 150 board-position quota mismatch")

    if (
        len(TRAIN_SEEN_PRODUCTION_INDICES) != BENCHMARK_EPISODE_COUNT
        or len(set(TRAIN_SEEN_PRODUCTION_INDICES)) != BENCHMARK_EPISODE_COUNT
        or any(
            not 0 <= index < PRODUCTION_EPISODE_COUNT
            for index in TRAIN_SEEN_PRODUCTION_INDICES
        )
    ):
        errors.append("train-seen production indices are invalid")
    train_seen = train_seen_rows(manifest) if production else []
    heldout = heldout_rows(manifest)
    if len(train_seen) != BENCHMARK_EPISODE_COUNT:
        errors.append("train-seen selection does not contain 25 rows")
    if len(heldout) != BENCHMARK_EPISODE_COUNT:
        errors.append("heldout selection does not contain 25 rows")
    if not all(row.get("symmetry_orbit_id") in train_orbits for row in train_seen):
        errors.append("train-seen selection contains a heldout orbit")
    if not all(row.get("symmetry_orbit_id") in heldout_orbits for row in heldout):
        errors.append("heldout selection contains a training orbit")

    seed_sets = (
        {int(row["layout_seed"]) for row in production},
        {int(row["layout_seed"]) for row in train_seen},
        {int(row["layout_seed"]) for row in heldout},
    )
    if any(
        seed_sets[left] & seed_sets[right]
        for left in range(len(seed_sets))
        for right in range(left)
    ):
        errors.append("production and benchmark layout seeds overlap")
    if errors:
        raise ValueError("; ".join(errors))


def load_split_manifest(
    path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_split_manifest(manifest)
    return manifest


__all__ = [
    "BENCHMARK_EPISODE_COUNT",
    "BOARD_POSITION_QUOTAS",
    "DEFAULT_SPLIT_MANIFEST_PATH",
    "HELDOUT_ORBIT_COUNT",
    "PRODUCTION_EPISODE_COUNT",
    "PRODUCTION_SOURCE_COUNT",
    "SPLIT_SCHEMA",
    "SPLIT_MANIFEST_SHA256",
    "SPLIT_SEED",
    "SPLIT_VERSION",
    "TRAIN_ORBIT_COUNT",
    "TRAIN_SEEN_PRODUCTION_INDICES",
    "BenchmarkSplit",
    "BoardPosition",
    "benchmark_rows",
    "board_position",
    "heldout_rows",
    "load_split_manifest",
    "manifest_sha256",
    "production_rows",
    "train_seen_rows",
    "validate_split_manifest",
]
