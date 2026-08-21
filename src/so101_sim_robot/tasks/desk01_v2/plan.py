"""DESK01 v2 checkpoint-dataset-driven episode planning."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from so101_sim_robot.tasks.api import PlanDraft, PlanRequest
from so101_sim_robot.tasks.plan_support import (
    canonical_sha256,
    dataset_key,
    file_sha256,
)

MAXIMUM_CANDIDATES_PER_DATASET = 10_000
MINIMUM_TRAINING_EPISODES = 25


def _manifest_rows(
    path: Path,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid collection manifest: {path}") from error
    rows = manifest.get("selected_episodes") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"collection manifest has no selected_episodes: {path}")
    if manifest.get("task") != "desk01_v2":
        raise ValueError(f"collection manifest task is not desk01_v2: {path}")
    from tasks.desk01_v2.catalog import SCENES_PATH

    catalog_sha256 = file_sha256(SCENES_PATH)
    if manifest.get("scene_catalog_sha256") != catalog_sha256:
        raise ValueError(
            f"collection manifest catalog does not match DESK01 v2: {path}"
        )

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
            layout_id = str(row["layout_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid selected episode in {path}: {row!r}") from error
        if (
            episode_index < 0
            or task_index < 0
            or layout_seed < 0
            or not scene_id
            or not sampling_mode
            or not layout_id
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
                "layout_id": layout_id,
            }
        )
    if len(profiles) != 1:
        raise ValueError(
            f"dataset contains multiple profiles in {path}: {sorted(profiles)}"
        )
    normalized.sort(key=lambda item: (item["layout_seed"], item["episode_index"]))
    scene_id, task_index, sampling_mode = next(iter(profiles))
    return (
        normalized,
        file_sha256(path),
        {
            "scene_id": scene_id,
            "task_index": task_index,
            "sampling_mode": sampling_mode,
            "layout_ids": sorted({row["layout_id"] for row in normalized}),
            "scene_catalog_sha256": catalog_sha256,
        },
    )


def _episode(
    dataset: str,
    split: str,
    profile: dict[str, Any],
    layout_seed: int,
    layout_id: str,
    **source: Any,
) -> dict[str, Any]:
    output_key = dataset_key(dataset)
    return {
        "episode_id": (
            f"{output_key}_{split}_{profile['scene_id']}_seed_{layout_seed}"
        ),
        "dataset": dataset,
        "dataset_key": output_key,
        "split": split,
        "scene_id": profile["scene_id"],
        "task_index": profile["task_index"],
        "sampling_mode": profile["sampling_mode"],
        "layout_id": layout_id,
        "layout_seed": int(layout_seed),
        **source,
    }


def initialization_validator() -> Callable[[str, int, int, str, str], bool]:
    from tasks.desk01_v2.catalog import get_scene
    from tasks.desk01_v2.layout import instantiate_scene
    from tasks.desk01_v2.validation import validate_instance_physics

    def validate(
        scene_id: str,
        seed: int,
        task_index: int,
        sampling_mode: str,
        layout_id: str,
    ) -> bool:
        try:
            scene = get_scene(scene_id)
            instance = instantiate_scene(
                scene,
                seed,
                task_index=task_index,
                sampling_mode=sampling_mode,
                layout_id=layout_id,
            )
            report = validate_instance_physics(instance, scene=scene, settle_steps=250)
        except (RuntimeError, ValueError, FloatingPointError):
            return False
        return bool(report.passed)

    return validate


def build_plan(
    request: PlanRequest,
    *,
    control_defaults: dict[str, Any],
    is_valid_initialization: Callable[[str, int, int, str, str], bool] | None = None,
    maximum_candidates_per_dataset: int = MAXIMUM_CANDIDATES_PER_DATASET,
) -> dict[str, Any]:
    if request.training_data.get("task") != "desk01_v2":
        raise ValueError("checkpoint training_data.task does not match desk01_v2")
    if request.episodes_per_dataset <= 0:
        raise ValueError("episodes_per_dataset must be positive")
    if request.selection_seed < 0 or request.test_seed_offset <= 0:
        raise ValueError(
            "selection_seed must be non-negative and test_seed_offset positive"
        )
    if maximum_candidates_per_dataset <= 0:
        raise ValueError("maximum_candidates_per_dataset must be positive")
    if not request.splits or any(
        value not in {"train_seen", "heldout"} for value in request.splits
    ):
        raise ValueError("splits must contain train_seen and/or heldout")

    entries = request.training_data.get("datasets")
    if (
        not isinstance(entries, Sequence)
        or isinstance(entries, (str, bytes))
        or not entries
    ):
        raise ValueError("training_data must contain datasets")
    names = [
        entry.get("name") if isinstance(entry, dict) else None for entry in entries
    ]
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("training_data contains an invalid dataset name")
    if len(names) != len(set(names)):
        raise ValueError(f"training_data contains duplicate datasets: {names}")

    validator = is_valid_initialization or initialization_validator()
    root = request.dataset_root.expanduser().resolve()
    datasets: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    for name in sorted(names):
        manifest_path = root / name / "meta" / "collection_manifest.json"
        rows, manifest_sha256, profile = _manifest_rows(manifest_path)
        required = max(MINIMUM_TRAINING_EPISODES, request.episodes_per_dataset)
        if len(rows) < required:
            raise ValueError(
                f"dataset {name} has only {len(rows)} training episodes; need at least {required}"
            )
        selected = request.deterministic_sample(
            rows,
            count=request.episodes_per_dataset,
            root_seed=request.selection_seed,
            namespace=name,
            fingerprint=manifest_sha256,
            unique_key=lambda row: (row["layout_seed"], row["episode_index"]),
        )
        train_seeds = {int(item["layout_seed"]) for item in rows}
        train_episodes = [
            _episode(
                name,
                "train_seen",
                profile,
                row["layout_seed"],
                layout_id=row["layout_id"],
                source_episode_index=row["episode_index"],
            )
            for row in selected
        ]

        heldout_episodes: list[dict[str, Any]] = []
        checked = 0
        rejected = 0
        candidate = min(train_seeds) + request.test_seed_offset
        for selected_row in selected:
            while checked < maximum_candidates_per_dataset:
                seed = candidate + checked
                checked += 1
                if seed in train_seeds or not validator(
                    profile["scene_id"],
                    seed,
                    profile["task_index"],
                    profile["sampling_mode"],
                    selected_row["layout_id"],
                ):
                    rejected += 1
                    continue
                heldout_episodes.append(
                    _episode(
                        name,
                        "heldout",
                        profile,
                        seed,
                        layout_id=selected_row["layout_id"],
                    )
                )
                break
        if len(heldout_episodes) != request.episodes_per_dataset:
            raise RuntimeError(
                f"found only {len(heldout_episodes)}/{request.episodes_per_dataset} heldout "
                f"episodes for {name} after {checked} candidates"
            )
        if train_seeds & {item["layout_seed"] for item in heldout_episodes}:
            raise RuntimeError(f"training and heldout seeds overlap for {name}")

        by_split = {
            "train_seen": train_episodes,
            "heldout": heldout_episodes,
        }
        for split in request.splits:
            episodes.extend(by_split[split])
        datasets.append(
            {
                "name": name,
                "output_key": dataset_key(name),
                "manifest_relpath": f"{name}/meta/collection_manifest.json",
                "manifest_sha256": manifest_sha256,
                "training_episode_count": len(rows),
                "profile": profile,
                "heldout_candidates_checked": checked,
                "heldout_candidates_rejected": rejected,
            }
        )

    normalized_training_data = {
        **request.training_data,
        "datasets": sorted(entries, key=lambda item: str(item["name"])),
    }
    return PlanDraft(
        mode="automatic",
        task="desk01_v2",
        source={
            "kind": "checkpoint_training_data",
            "id": str(request.training_data["data_mix"]),
            "sha256": canonical_sha256(normalized_training_data),
        },
        selection={
            "strategy": "desk01_v2_seed_holdout_v1",
            "parameters": {
                "train_seen_selector": "deterministic_random_v1",
                "episodes_per_dataset": request.episodes_per_dataset,
                "selection_seed": request.selection_seed,
                "test_seed_offset": request.test_seed_offset,
                "selected_splits": list(request.splits),
                "settle_physics_steps": 250,
                "maximum_candidates_per_dataset": maximum_candidates_per_dataset,
            },
        },
        datasets=datasets,
        control_defaults=control_defaults,
        episodes=episodes,
    )


__all__ = ["build_plan", "initialization_validator"]
