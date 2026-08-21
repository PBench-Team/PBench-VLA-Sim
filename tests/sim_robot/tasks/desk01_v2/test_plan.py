from __future__ import annotations

import json
from pathlib import Path

import pytest

from so101_sim_robot.evaluation.plans import canonical_sha256, finalize_plan
from so101_sim_robot.evaluation.selection import deterministic_sample
from so101_sim_robot.tasks.api import PlanRequest
from so101_sim_robot.tasks.desk01_v2.plan import build_plan
from so101_sim_robot.tasks.desk01_v2.plugin import CONTROL_DEFAULTS
from so101_sim_robot.tasks.plan_support import file_sha256
from tasks.desk01_v2.catalog import SCENES_PATH


def _dataset(
    root: Path,
    name: str,
    scene_id: str,
    seeds: range,
    *,
    sampling_mode: str = "task_layout",
) -> None:
    meta = root / name / "meta"
    meta.mkdir(parents=True)
    layout_id = {
        "D1": "blue_left_red_right",
        "D2": "medium_left_5cm",
    }[scene_id]
    rows = [
        {
            "episode_index": index,
            "scene_id": scene_id,
            "task_index": 0,
            "layout_seed": seed,
            "sampling_mode": sampling_mode,
            "layout_id": layout_id,
        }
        for index, seed in enumerate(seeds)
    ]
    (meta / "collection_manifest.json").write_text(
        json.dumps(
            {
                "task": "desk01_v2",
                "scene_catalog_sha256": file_sha256(SCENES_PATH),
                "selected_episodes": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _training_data(names: list[str], mix: str = "mix") -> dict:
    return {
        "task": "desk01_v2",
        "data_mix": mix,
        "datasets": [
            {"name": name, "weight": 1.0, "robot_type": "sim_so101"} for name in names
        ],
    }


def _build(
    root: Path,
    training_data: dict,
    *,
    valid,
    episodes_per_dataset: int = 5,
    maximum_candidates_per_dataset: int = 10_000,
) -> dict:
    request = PlanRequest(
        dataset_root=root,
        training_data=training_data,
        episodes_per_dataset=episodes_per_dataset,
        selection_seed=42,
        test_seed_offset=1_000,
        splits=("train_seen", "heldout"),
        deterministic_sample=deterministic_sample,
    )
    return finalize_plan(
        build_plan(
            request,
            control_defaults=dict(CONTROL_DEFAULTS),
            is_valid_initialization=valid,
            maximum_candidates_per_dataset=maximum_candidates_per_dataset,
        )
    )


def test_plan_is_dataset_stable_and_balanced(tmp_path: Path) -> None:
    _dataset(tmp_path, "dataset_d1", "D1", range(100, 140))
    _dataset(tmp_path, "dataset_d2", "D2", range(200, 240))

    def valid(
        scene_id: str,
        seed: int,
        task_index: int,
        mode: str,
        layout_id: str,
    ) -> bool:
        assert task_index == 0 and mode == "task_layout"
        assert layout_id in {"blue_left_red_right", "medium_left_5cm"}
        return seed % 2 == (0 if scene_id == "D1" else 1)

    first = _build(
        tmp_path,
        _training_data(["dataset_d2", "dataset_d1"], "checkpoint-a"),
        valid=valid,
    )
    second = _build(
        tmp_path,
        _training_data(["dataset_d1", "dataset_d2"], "checkpoint-a"),
        valid=valid,
    )
    assert canonical_sha256(first) == canonical_sha256(second)
    assert first["schema"] == "so101-sim-episode-plan-v2"
    assert [item["name"] for item in first["datasets"]] == [
        "dataset_d1",
        "dataset_d2",
    ]
    expected_seeds = {
        "dataset_d1": {
            "train_seen": [104, 115, 124, 128, 132],
            "heldout": [1100, 1102, 1104, 1106, 1108],
        },
        "dataset_d2": {
            "train_seen": [200, 203, 209, 214, 229],
            "heldout": [1201, 1203, 1205, 1207, 1209],
        },
    }
    for dataset in first["datasets"]:
        rows = [
            item for item in first["episodes"] if item["dataset"] == dataset["name"]
        ]
        assert sum(item["split"] == "train_seen" for item in rows) == 5
        assert sum(item["split"] == "heldout" for item in rows) == 5
        train = {item["layout_seed"] for item in rows if item["split"] == "train_seen"}
        heldout = {item["layout_seed"] for item in rows if item["split"] == "heldout"}
        assert train.isdisjoint(heldout)
        assert {
            split: [row["layout_seed"] for row in rows if row["split"] == split]
            for split in ("train_seen", "heldout")
        } == expected_seeds[dataset["name"]]
        assert all(
            row["episode_id"]
            == (
                f"{row['dataset_key']}_{row['split']}_{row['scene_id']}"
                f"_seed_{row['layout_seed']}"
            )
            for row in rows
        )


def test_plan_rejects_mixed_profile_and_short_dataset(tmp_path: Path) -> None:
    _dataset(tmp_path, "short", "D1", range(4))
    with pytest.raises(ValueError, match="only 4 training episodes"):
        _build(tmp_path, _training_data(["short"]), valid=lambda *_: True)

    _dataset(tmp_path, "mixed", "D1", range(10, 35))
    path = tmp_path / "mixed/meta/collection_manifest.json"
    value = json.loads(path.read_text())
    value["selected_episodes"][0]["scene_id"] = "D2"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="multiple profiles"):
        _build(tmp_path, _training_data(["mixed"]), valid=lambda *_: True)


def test_plan_fails_when_heldout_search_is_exhausted(tmp_path: Path) -> None:
    _dataset(tmp_path, "dataset", "D1", range(10, 35))
    with pytest.raises(RuntimeError, match="heldout"):
        _build(
            tmp_path,
            _training_data(["dataset"]),
            valid=lambda *_: False,
            maximum_candidates_per_dataset=3,
        )
