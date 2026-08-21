from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from so101_sim_robot.evaluation.plans import (
    build_episode_plan,
    canonical_sha256,
    finalize_plan,
)
from so101_sim_robot.evaluation.results import (
    build_summary,
    completed_sweep_result_is_reusable,
)
from so101_sim_robot.evaluation.selection import deterministic_sample
from so101_sim_robot.tasks.api import PlanRequest
from so101_sim_robot.tasks.tic_tac_toe.outcome import (
    StablePlacementTracker,
    placement_signature,
)
from so101_sim_robot.tasks.tic_tac_toe.plan import build_plan
from so101_sim_robot.tasks.tic_tac_toe.plugin import CONTROL_DEFAULTS
from tasks.tic_tac_toe.layout import SAMPLING_MODE, scene_config, scene_config_sha256
from tasks.tic_tac_toe.split import (
    heldout_rows,
    load_split_manifest,
    production_rows,
    train_seen_rows,
)


def _dataset(tmp_path: Path) -> tuple[Path, dict]:
    split = load_split_manifest(Path("tasks/tic_tac_toe/data/v1_split_seed42.json"))
    root = tmp_path / "randomized_active_dataset"
    meta = root / "meta"
    meta.mkdir(parents=True)
    selected = [
        {"episode_index": index, **row}
        for index, row in enumerate(production_rows(split))
    ]
    manifest = {
        "task": "tic_tac_toe",
        "sampling_mode": SAMPLING_MODE,
        "scene_config": scene_config(),
        "scene_config_sha256": scene_config_sha256(),
        "selection": "production",
        "automatic_checks_passed": True,
        "split_manifest_sha256": split["manifest_sha256"],
        "selected_episodes": selected,
    }
    (meta / "collection_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return root, split


def _training_data() -> dict:
    return {
        "task": "tic_tac_toe",
        "data_mix": "randomized_active_dataset",
        "datasets": [
            {
                "name": "randomized_active_dataset",
                "weight": 1.0,
                "robot_type": "sim_so101",
            }
        ],
    }


def _build_plan(root: Path, *, splits: tuple[str, ...]) -> dict:
    request = PlanRequest(
        dataset_root=root,
        training_data=_training_data(),
        episodes_per_dataset=25,
        selection_seed=42,
        test_seed_offset=1_000,
        splits=splits,
        deterministic_sample=deterministic_sample,
    )
    return finalize_plan(build_plan(request, control_defaults=dict(CONTROL_DEFAULTS)))


def test_frozen_plan_uses_train_and_heldout_orbits_without_leakage(
    tmp_path: Path,
) -> None:
    root, split = _dataset(tmp_path)
    plan = _build_plan(root, splits=("train_seen", "heldout"))
    assert plan["schema"] == "so101-sim-episode-plan-v2"
    assert plan["task"] == "tic_tac_toe"
    assert len(plan["episodes"]) == 50
    train = [row for row in plan["episodes"] if row["split"] == "train_seen"]
    heldout = [row for row in plan["episodes"] if row["split"] == "heldout"]
    output_key = plan["datasets"][0]["output_key"]
    expected_train = train_seen_rows(split)
    expected_heldout = heldout_rows(split)
    assert [row["episode_id"] for row in train] == [
        f"{output_key}_train_seen_{index:02d}_{row['state_id']}"
        for index, row in enumerate(expected_train)
    ]
    assert [row["episode_id"] for row in heldout] == [
        f"{output_key}_heldout_{index:02d}_{row['state_id']}"
        for index, row in enumerate(expected_heldout)
    ]
    assert {row["symmetry_orbit_id"] for row in train} <= set(
        split["orbit_split"]["train"]
    )
    assert {row["symmetry_orbit_id"] for row in heldout} <= set(
        split["orbit_split"]["heldout"]
    )
    assert {row["symmetry_orbit_id"] for row in train}.isdisjoint(
        {row["symmetry_orbit_id"] for row in heldout}
    )
    assert all(row["source_episode_index"] is not None for row in train)
    assert all(row["source_episode_index"] is None for row in heldout)
    assert Counter(row["bucket_id"] for row in train) == Counter(
        row["bucket_id"] for row in expected_train
    )
    assert Counter(row["bucket_id"] for row in heldout) == Counter(
        row["bucket_id"] for row in expected_heldout
    )
    assert (
        plan["selection"]["parameters"]["split_manifest_sha256"]
        == split["manifest_sha256"]
    )
    assert plan["source"]["sha256"] == canonical_sha256(_training_data())


def test_plan_rejects_collection_split_hash_mismatch(tmp_path: Path) -> None:
    root, _ = _dataset(tmp_path)
    path = root / "meta/collection_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["split_manifest_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="hashes"):
        _build_plan(root, splits=("train_seen",))


def _result(
    episode_id: str,
    *,
    split: str,
    placement: bool,
    task: bool,
    optimal: int,
    placed: int | None,
    reason: str | None,
) -> dict:
    return {
        "episode_id": episode_id,
        "dataset": "randomized_active_dataset",
        "split": split,
        "side_to_move": "black",
        "bucket_id": "black_n4",
        "tactic": "block",
        "occupied_count": 4,
        "status": "completed",
        "success": task,
        "placement_success": placement,
        "task_success": task,
        "optimal_cell": optimal,
        "placed_cell": placed,
        "failure_reason": reason,
        "video_path": None,
        "round_trip_samples_ms": [],
        "model_inference_samples_ms": [],
        "broker_queue_samples_ms": [],
        "broker_worker_round_trip_samples_ms": [],
        "clipped_action_steps": 0,
    }


def test_summary_reports_both_layers_and_confusion_matrix() -> None:
    plan = build_episode_plan(
        mode="automatic",
        task="tic_tac_toe",
        source={"kind": "test", "id": "test", "sha256": "sha256"},
        selection={"strategy": "test", "parameters": {}},
        datasets=[{"name": "randomized_active_dataset"}],
        control_defaults=dict(CONTROL_DEFAULTS),
        episodes=[
            {
                "episode_id": episode_id,
                "dataset": "randomized_active_dataset",
                "dataset_key": "dataset",
                "split": split,
                "sampling_mode": SAMPLING_MODE,
            }
            for episode_id, split in (
                ("correct", "train_seen"),
                ("wrong", "train_seen"),
                ("edge", "heldout"),
            )
        ],
    )
    results = {
        "correct": _result(
            "correct",
            split="train_seen",
            placement=True,
            task=True,
            optimal=4,
            placed=4,
            reason=None,
        ),
        "wrong": _result(
            "wrong",
            split="train_seen",
            placement=True,
            task=False,
            optimal=4,
            placed=2,
            reason="wrong_empty_cell",
        ),
        "edge": _result(
            "edge",
            split="heldout",
            placement=False,
            task=False,
            optimal=7,
            placed=None,
            reason="cell_boundary_or_off_board",
        ),
    }
    summary = build_summary(
        plan,
        results,
        {
            "immutable": {
                "provider_id": "test_provider",
                "checkpoint": "/tmp/checkpoint",
                "episode_plan_sha256": canonical_sha256(plan),
            },
            "provenance": {},
        },
        {"control_id": "h16_ema1", "control_profile": {}},
    )
    metrics = summary["task_metrics"]
    success_metrics = summary["success_metrics"]
    assert set(success_metrics) == {"placement_success", "task_success"}
    assert success_metrics["placement_success"]["label"] == "放置成功"
    assert success_metrics["placement_success"]["overall"]["success_rate"] == 2 / 3
    assert success_metrics["task_success"]["overall"]["success_rate"] == 1 / 3
    assert (
        success_metrics["placement_success"]["by_split"]["train_seen"]["success_rate"]
        == 1.0
    )
    assert metrics["placement_success"]["success_rate"] == 2 / 3
    assert metrics["task_success"]["success_rate"] == 1 / 3
    assert summary["overall"] == metrics["task_success"]
    assert metrics["by_split"]["train_seen"]["placement_success"]["success_rate"] == 1.0
    confusion = metrics["target_actual_confusion"]
    assert confusion["matrix"][4][4] == 1
    assert confusion["matrix"][4][2] == 1
    assert confusion["invalid_actual_by_failure"] == {"cell_boundary_or_off_board": 1}


def _placement_evaluation(
    *,
    reason: str | None,
    placed_cell: int | None,
    placement_success: bool,
    task_success: bool,
    released: bool = True,
    stable: bool = True,
    board_state_preserved: bool = True,
) -> dict:
    return {
        "placement_success": placement_success,
        "task_success": task_success,
        "placed_cell": placed_cell,
        "board_state_preserved": board_state_preserved,
        "failure_reason": reason,
        "active_piece": {"released": released, "stable": stable},
    }


def test_placement_tracker_requires_board_contact_and_three_matching_frames() -> None:
    wrong = _placement_evaluation(
        reason="wrong_empty_cell",
        placed_cell=2,
        placement_success=True,
        task_success=False,
    )
    assert placement_signature(wrong, False) is None
    tracker = StablePlacementTracker()
    for _ in range(4):
        assert tracker.update(wrong, ever_active_board_contact=False) is None
    assert tracker.frames == 0

    held = _placement_evaluation(
        reason="robot_contact",
        placed_cell=2,
        placement_success=False,
        task_success=False,
        released=False,
    )
    assert tracker.update(held, ever_active_board_contact=True) is None
    assert tracker.frames == 0

    assert tracker.update(wrong, ever_active_board_contact=True) is None
    assert tracker.update(wrong, ever_active_board_contact=True) is None
    assert tracker.update(wrong, ever_active_board_contact=True) == "wrong_empty_cell"


def test_placement_tracker_resets_when_outcome_changes_and_gates_success() -> None:
    wrong = _placement_evaluation(
        reason="wrong_empty_cell",
        placed_cell=2,
        placement_success=True,
        task_success=False,
    )
    boundary = _placement_evaluation(
        reason="cell_boundary_or_off_board",
        placed_cell=None,
        placement_success=False,
        task_success=False,
    )
    success = _placement_evaluation(
        reason=None,
        placed_cell=4,
        placement_success=True,
        task_success=True,
    )
    tracker = StablePlacementTracker()
    assert tracker.update(wrong, ever_active_board_contact=True) is None
    assert tracker.update(wrong, ever_active_board_contact=True) is None
    assert tracker.frames == 2
    assert tracker.update(boundary, ever_active_board_contact=True) is None
    assert tracker.frames == 1
    assert tracker.update(success, ever_active_board_contact=True) is None
    assert tracker.update(success, ever_active_board_contact=True) is None
    assert tracker.update(success, ever_active_board_contact=True) == "success"


def test_composite_video_reuse_requires_one_current_layout_file(tmp_path: Path) -> None:
    moving = {
        "failure_reason": "wrong_empty_cell",
        "active_piece": {"released": True, "stable": False},
    }
    assert placement_signature(moving, True) is None

    result = {
        "status": "completed",
        "success": False,
        "video_path": "videos/composite.mp4",
        "video_layout": "wrist_left_rear_right_rear_horizontal_v1",
    }
    path = tmp_path / result["video_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"video")
    assert completed_sweep_result_is_reusable(result, tmp_path, "all")
    path.unlink()
    assert not completed_sweep_result_is_reusable(result, tmp_path, "all")

    result["video_paths"] = {"wrist": "videos/wrist.mp4"}
    result["video_layout"] = None
    (tmp_path / "videos/wrist.mp4").write_bytes(b"legacy")
    assert not completed_sweep_result_is_reusable(result, tmp_path, "all")
