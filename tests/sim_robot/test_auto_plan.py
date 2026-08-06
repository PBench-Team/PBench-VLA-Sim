from __future__ import annotations

import json
from pathlib import Path

import pytest

from so101_sim_robot.auto_plan import build_auto_plan
from so101_sim_robot.benchmark import canonical_sha256


def _dataset(
    root: Path,
    name: str,
    scene_id: str,
    seeds: range,
    *,
    sampling_mode: str = "fixed_boxes",
) -> None:
    meta = root / name / "meta"
    meta.mkdir(parents=True)
    rows = [
        {
            "episode_index": index,
            "scene_id": scene_id,
            "task_index": 0,
            "layout_seed": seed,
            "sampling_mode": sampling_mode,
        }
        for index, seed in enumerate(seeds)
    ]
    (meta / "collection_manifest.json").write_text(
        json.dumps({"selected_episodes": rows}, indent=2) + "\n",
        encoding="utf-8",
    )


def _training_data(names: list[str], mix: str = "mix") -> dict:
    return {
        "data_mix": mix,
        "datasets": [
            {"name": name, "weight": 1.0, "robot_type": "desk01_joint"}
            for name in names
        ],
    }


def test_plan_is_dataset_stable_and_balanced(tmp_path: Path) -> None:
    _dataset(tmp_path, "dataset_d1", "D1", range(100, 140))
    _dataset(tmp_path, "dataset_d2", "D2", range(200, 240))

    def valid(scene_id: str, seed: int, task_index: int, mode: str) -> bool:
        assert task_index == 0 and mode == "fixed_boxes"
        return seed % 2 == (0 if scene_id == "D1" else 1)

    first = build_auto_plan(
        tmp_path,
        _training_data(["dataset_d2", "dataset_d1"], "checkpoint-a"),
        episodes_per_dataset=5,
        selection_seed=42,
        test_seed_offset=1_000,
        is_valid_initialization=valid,
    )
    second = build_auto_plan(
        tmp_path,
        _training_data(["dataset_d1", "dataset_d2"], "checkpoint-b"),
        episodes_per_dataset=5,
        selection_seed=42,
        test_seed_offset=1_000,
        is_valid_initialization=valid,
    )
    assert canonical_sha256(first) == canonical_sha256(second)
    assert [item["name"] for item in first["datasets"]] == [
        "dataset_d1",
        "dataset_d2",
    ]
    for dataset in first["datasets"]:
        rows = [
            item for item in first["episodes"] if item["dataset"] == dataset["name"]
        ]
        assert sum(item["split"] == "train_seen" for item in rows) == 5
        assert sum(item["split"] == "heldout" for item in rows) == 5
        train = {item["layout_seed"] for item in rows if item["split"] == "train_seen"}
        heldout = {item["layout_seed"] for item in rows if item["split"] == "heldout"}
        assert train.isdisjoint(heldout)


def test_plan_rejects_mixed_profile_and_short_dataset(tmp_path: Path) -> None:
    _dataset(tmp_path, "short", "D1", range(4))
    with pytest.raises(ValueError, match="only 4 training episodes"):
        build_auto_plan(
            tmp_path,
            _training_data(["short"]),
            episodes_per_dataset=5,
            selection_seed=42,
            test_seed_offset=100,
            is_valid_initialization=lambda *_: True,
        )

    _dataset(tmp_path, "mixed", "D1", range(10, 35))
    path = tmp_path / "mixed/meta/collection_manifest.json"
    value = json.loads(path.read_text())
    value["selected_episodes"][0]["scene_id"] = "D2"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="multiple profiles"):
        build_auto_plan(
            tmp_path,
            _training_data(["mixed"]),
            episodes_per_dataset=5,
            selection_seed=42,
            test_seed_offset=100,
            is_valid_initialization=lambda *_: True,
        )


def test_plan_fails_when_heldout_search_is_exhausted(tmp_path: Path) -> None:
    _dataset(tmp_path, "dataset", "D1", range(10, 35))
    with pytest.raises(RuntimeError, match="heldout"):
        build_auto_plan(
            tmp_path,
            _training_data(["dataset"]),
            episodes_per_dataset=5,
            selection_seed=42,
            test_seed_offset=100,
            is_valid_initialization=lambda *_: False,
            maximum_candidates_per_dataset=3,
        )
