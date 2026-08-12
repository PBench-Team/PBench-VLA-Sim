"""Frozen stratified train-seen/orbit-heldout Tic-Tac-Toe planning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from so101_sim_robot.tasks.api import PlanDraft, PlanRequest
from so101_sim_robot.tasks.plan_support import (
    canonical_sha256,
    dataset_key,
    file_sha256,
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON metadata: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"metadata must be an object: {path}")
    return value


def _resolve_dataset(dataset_root: Path, name: str) -> Path:
    root = dataset_root.expanduser().resolve()
    direct = root / "meta" / "collection_manifest.json"
    nested = root / name / "meta" / "collection_manifest.json"
    if root.name == name and direct.is_file():
        return root
    if nested.is_file():
        return root / name
    raise FileNotFoundError(
        f"tic-tac-toe dataset {name!r} was not found at {root} or {root / name}"
    )


def split_manifest_path() -> Path:
    return (
        Path(__file__).resolve().parents[4]
        / "tasks"
        / "tic_tac_toe"
        / "data"
        / "v1_split_seed42.json"
    )


def build_plan(
    request: PlanRequest,
    *,
    control_defaults: dict[str, Any],
) -> PlanDraft:
    if request.training_data.get("task") != "tic_tac_toe":
        raise ValueError("checkpoint training_data.task does not match tic_tac_toe")
    datasets = request.training_data.get("datasets")
    if not isinstance(datasets, list) or len(datasets) != 1:
        raise ValueError("tic-tac-toe requires exactly one training dataset")
    entry = datasets[0]
    if entry.get("robot_type") != "sim_so101":
        raise ValueError("tic-tac-toe training dataset robot_type must be sim_so101")
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tic-tac-toe training dataset name is invalid")
    if not 1 <= request.episodes_per_dataset <= 25:
        raise ValueError("tic-tac-toe episodes_per_dataset must be in [1, 25]")
    if not request.splits or any(
        value not in {"train_seen", "heldout"} for value in request.splits
    ):
        raise ValueError("tic-tac-toe splits must contain train_seen and/or heldout")

    dataset = _resolve_dataset(request.dataset_root, name)
    collection_path = dataset / "meta" / "collection_manifest.json"
    collection = _read_json(collection_path)
    if collection.get("task") != "tic_tac_toe":
        raise ValueError("collection manifest task does not match tic_tac_toe")
    from tasks.tic_tac_toe.layout import SAMPLING_MODE, scene_config_sha256

    if "version" in collection:
        raise ValueError("legacy versioned tic-tac-toe datasets are not supported")
    if collection.get("selection") != "production":
        raise ValueError("tic-tac-toe evaluation requires a production dataset")
    if collection.get("sampling_mode") != SAMPLING_MODE:
        raise ValueError("tic-tac-toe collection sampling mode mismatch")
    if collection.get("scene_config_sha256") != scene_config_sha256():
        raise ValueError("tic-tac-toe collection scene configuration mismatch")
    if collection.get("automatic_checks_passed") is not True:
        raise ValueError("tic-tac-toe collection automatic gate did not pass")
    rows = collection.get("selected_episodes")
    if not isinstance(rows, list) or len(rows) != 300:
        raise ValueError("tic-tac-toe production collection must contain 300 episodes")

    from tasks.tic_tac_toe.split import load_split_manifest

    split_path = split_manifest_path()
    split_manifest = load_split_manifest(split_path)
    split_hash = split_manifest["manifest_sha256"]
    if collection.get("split_manifest_sha256") != split_hash:
        raise ValueError("collection and frozen split manifest hashes do not match")
    source_by_state = {row["state_id"]: int(row["episode_index"]) for row in rows}
    definitions = {
        "train_seen": split_manifest["benchmarks"]["train_seen_25"],
        "heldout": split_manifest["benchmarks"]["orbit_heldout_25"],
    }
    train_orbits = set(split_manifest["orbit_split"]["train"])
    heldout_orbits = set(split_manifest["orbit_split"]["heldout"])
    episodes: list[dict[str, Any]] = []
    output_key = dataset_key(name)
    for split in request.splits:
        selected = definitions[split][: request.episodes_per_dataset]
        for index, row in enumerate(selected):
            orbit = row["symmetry_orbit_id"]
            expected_orbits = train_orbits if split == "train_seen" else heldout_orbits
            if orbit not in expected_orbits:
                raise ValueError(
                    f"{split} state {row['state_id']} is in the wrong orbit set"
                )
            if split == "train_seen" and row["state_id"] not in source_by_state:
                raise ValueError(
                    f"train-seen state is absent from production: {row['state_id']}"
                )
            episodes.append(
                {
                    "episode_id": f"{output_key}_{split}_{index:02d}_{row['state_id']}",
                    "dataset": name,
                    "dataset_key": output_key,
                    "split": split,
                    "split_kind": (
                        "training_orbit" if split == "train_seen" else "d4_orbit"
                    ),
                    "sampling_mode": SAMPLING_MODE,
                    **dict(row),
                    "source_episode_index": source_by_state.get(row["state_id"]),
                }
            )

    return PlanDraft(
        mode="automatic",
        task="tic_tac_toe",
        source={
            "kind": "checkpoint_training_data",
            "id": str(request.training_data["data_mix"]),
            "sha256": canonical_sha256(request.training_data),
        },
        selection={
            "strategy": "tic_tac_toe_frozen_orbit",
            "parameters": {
                "sampling_mode": SAMPLING_MODE,
                "scene_config_sha256": scene_config_sha256(),
                "episodes_per_dataset": request.episodes_per_dataset,
                "selected_splits": list(request.splits),
                "split_manifest": str(split_path),
                "split_manifest_sha256": split_hash,
            },
        },
        datasets=[
            {
                "name": name,
                "output_key": output_key,
                "dataset_path": str(dataset),
                "manifest_relpath": "meta/collection_manifest.json",
                "manifest_sha256": file_sha256(collection_path),
                "split_manifest_sha256": split_hash,
                "training_episode_count": len(rows),
            }
        ],
        control_defaults=control_defaults,
        episodes=episodes,
    )


__all__ = ["build_plan", "split_manifest_path"]
