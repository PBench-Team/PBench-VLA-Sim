"""Checkpoint-dataset-driven deterministic DESK01 episode planning."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Sequence

AUTO_PLAN_SCHEMA = "so101-sim-auto-plan-v1"
MAXIMUM_CANDIDATES_PER_DATASET = 10_000
MINIMUM_TRAINING_EPISODES = 25


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_key(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-") or "dataset"
    suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{suffix}"


def _selection_rng(selection_seed: int, name: str, manifest_sha256: str) -> random.Random:
    payload = (
        f"so101-train-selection-v1\0{int(selection_seed)}\0{name}\0{manifest_sha256}"
    ).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest(), "big"))


def _manifest_rows(path: Path) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid collection manifest: {path}") from error
    rows = manifest.get("selected_episodes") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"collection manifest has no selected_episodes: {path}")
    normalized: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    profiles: set[tuple[str, int, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"invalid selected episode in {path}: {row!r}")
        try:
            episode_index = int(row["episode_index"])
            scene_id = str(row["scene_id"])
            task_index = int(row["task_index"])
            layout_seed = int(row["layout_seed"])
            sampling_mode = str(row["sampling_mode"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid selected episode in {path}: {row!r}") from error
        if (
            episode_index < 0
            or task_index < 0
            or layout_seed < 0
            or not scene_id
            or not sampling_mode
        ):
            raise ValueError(f"invalid selected episode in {path}: {row!r}")
        if layout_seed in seen_seeds:
            raise ValueError(f"duplicate layout seed {layout_seed} in {path}")
        seen_seeds.add(layout_seed)
        profiles.add((scene_id, task_index, sampling_mode))
        normalized.append(
            {
                "episode_index": episode_index,
                "scene_id": scene_id,
                "task_index": task_index,
                "layout_seed": layout_seed,
                "sampling_mode": sampling_mode,
            }
        )
    if len(profiles) != 1:
        raise ValueError(f"dataset contains multiple profiles in {path}: {sorted(profiles)}")
    normalized.sort(key=lambda item: (item["layout_seed"], item["episode_index"]))
    scene_id, task_index, sampling_mode = next(iter(profiles))
    return (
        normalized,
        _sha256(path),
        {
            "scene_id": scene_id,
            "task_index": task_index,
            "sampling_mode": sampling_mode,
        },
    )


def _episode(
    dataset: str,
    split: str,
    profile: dict[str, Any],
    layout_seed: int,
    **source: Any,
) -> dict[str, Any]:
    return {
        "episode_id": (
            f"{_dataset_key(dataset)}_{split}_{profile['scene_id']}_seed_{layout_seed}"
        ),
        "dataset": dataset,
        "dataset_key": _dataset_key(dataset),
        "split": split,
        "scene_id": profile["scene_id"],
        "task_index": profile["task_index"],
        "sampling_mode": profile["sampling_mode"],
        "layout_seed": int(layout_seed),
        **source,
    }


def build_auto_plan(
    dataset_root: Path,
    training_data: dict[str, Any],
    *,
    episodes_per_dataset: int,
    selection_seed: int,
    test_seed_offset: int,
    is_valid_initialization: Callable[[str, int, int, str], bool],
    maximum_candidates_per_dataset: int = MAXIMUM_CANDIDATES_PER_DATASET,
) -> dict[str, Any]:
    """Build a dataset-stable train-seen/heldout plan."""
    if episodes_per_dataset <= 0:
        raise ValueError("episodes_per_dataset must be positive")
    if selection_seed < 0 or test_seed_offset <= 0:
        raise ValueError("selection_seed must be non-negative and test_seed_offset positive")
    if maximum_candidates_per_dataset <= 0:
        raise ValueError("maximum_candidates_per_dataset must be positive")
    entries = training_data.get("datasets") if isinstance(training_data, dict) else None
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
        raise ValueError("training_data must contain datasets")
    names = [entry.get("name") if isinstance(entry, dict) else None for entry in entries]
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("training_data contains an invalid dataset name")
    if len(names) != len(set(names)):
        raise ValueError(f"training_data contains duplicate datasets: {names}")

    root = Path(dataset_root).expanduser().resolve()
    dataset_specs: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    for name in sorted(names):
        manifest_path = root / name / "meta" / "collection_manifest.json"
        rows, manifest_sha256, profile = _manifest_rows(manifest_path)
        required_training_episodes = max(
            MINIMUM_TRAINING_EPISODES,
            episodes_per_dataset,
        )
        if len(rows) < required_training_episodes:
            raise ValueError(
                f"dataset {name} has only {len(rows)} training episodes; "
                f"need at least {required_training_episodes}"
            )
        rng = _selection_rng(selection_seed, name, manifest_sha256)
        selected = sorted(
            rng.sample(rows, episodes_per_dataset),
            key=lambda item: (item["layout_seed"], item["episode_index"]),
        )
        train_seeds = {int(item["layout_seed"]) for item in rows}
        train_episodes = [
            _episode(
                name,
                "train_seen",
                profile,
                row["layout_seed"],
                source_episode_index=row["episode_index"],
            )
            for row in selected
        ]
        heldout_episodes: list[dict[str, Any]] = []
        checked = 0
        rejected = 0
        candidate = min(train_seeds) + test_seed_offset
        while (
            len(heldout_episodes) < episodes_per_dataset
            and checked < maximum_candidates_per_dataset
        ):
            seed = candidate + checked
            checked += 1
            if seed in train_seeds or not is_valid_initialization(
                profile["scene_id"],
                seed,
                profile["task_index"],
                profile["sampling_mode"],
            ):
                rejected += 1
                continue
            heldout_episodes.append(_episode(name, "heldout", profile, seed))
        if len(heldout_episodes) != episodes_per_dataset:
            raise RuntimeError(
                f"found only {len(heldout_episodes)}/{episodes_per_dataset} heldout "
                f"episodes for {name} after {checked} candidates"
            )
        if train_seeds & {item["layout_seed"] for item in heldout_episodes}:
            raise RuntimeError(f"training and heldout seeds overlap for {name}")
        episodes.extend(train_episodes)
        episodes.extend(heldout_episodes)
        dataset_specs.append(
            {
                "name": name,
                "output_key": _dataset_key(name),
                "manifest_relpath": f"{name}/meta/collection_manifest.json",
                "manifest_sha256": manifest_sha256,
                "training_episode_count": len(rows),
                "profile": profile,
                "heldout_candidates_checked": checked,
                "heldout_candidates_rejected": rejected,
            }
        )
    return {
        "schema": AUTO_PLAN_SCHEMA,
        "task": "desk01",
        "generation": {
            "episodes_per_dataset": episodes_per_dataset,
            "selection_seed": selection_seed,
            "test_seed_offset": test_seed_offset,
            "settle_physics_steps": 250,
            "maximum_candidates_per_dataset": maximum_candidates_per_dataset,
        },
        "datasets": dataset_specs,
        "episodes": episodes,
    }
