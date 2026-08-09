from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from so101_sim_robot.benchmark import (
    CONTROL_DEFAULTS,
    TIC_TAC_TOE_CONTROL_DEFAULTS,
    canonical_sha256,
    load_benchmark,
    validate_benchmark,
)
from so101_sim_robot.results import build_summary, completed_result_is_reusable


def plan() -> dict:
    return {
        "schema": "so101-sim-benchmark-v1",
        "suite_id": "desk01_test_v1",
        "task": "desk01",
        "sampling_mode": "fixed_boxes",
        "generation": {},
        "control_profile": dict(CONTROL_DEFAULTS),
        "episodes": [
            {"episode_id": "D1_seed_1", "scene_id": "D1", "task_index": 0, "layout_seed": 1},
            {"episode_id": "D2_seed_2", "scene_id": "D2", "task_index": 0, "layout_seed": 2},
        ],
    }


def test_plan_hash_and_duplicate_validation() -> None:
    value = validate_benchmark(plan())
    assert canonical_sha256(value) == canonical_sha256(plan())
    value["episodes"][1]["episode_id"] = value["episodes"][0]["episode_id"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_benchmark(value)


def test_tic_tac_toe_benchmark_episode_schema() -> None:
    value = {
        "schema": "so101-sim-benchmark-v1",
        "suite_id": "tic_tac_toe_test_v1",
        "task": "tic_tac_toe",
        "sampling_mode": "v1_fixed",
        "generation": {"split": "train_seen"},
        "control_profile": dict(TIC_TAC_TOE_CONTROL_DEFAULTS),
        "episodes": [
            {
                "episode_id": "tic_0",
                "state_id": "black_n4_ebeeebeww",
                "layout_seed": 200000,
                "symmetry_orbit_id": "black_ebebeewwe",
                "side_to_move": "black",
                "bucket_id": "black_n4",
                "occupied_count": 4,
                "tactic": "block",
                "optimal_cell": 6,
            }
        ],
    }
    assert validate_benchmark(value)["task"] == "tic_tac_toe"
    value["control_profile"] = dict(CONTROL_DEFAULTS)
    with pytest.raises(ValueError, match="official control_profile"):
        validate_benchmark(value)
    value["control_profile"] = dict(TIC_TAC_TOE_CONTROL_DEFAULTS)
    value["episodes"][0]["optimal_cell"] = 9
    with pytest.raises(ValueError, match="optimal_cell"):
        validate_benchmark(value)


@pytest.mark.parametrize(
    ("suite_id", "episodes_per_scene"),
    [
        ("desk01_guided_smoke_v1", 1),
        ("desk01_guided_v1", 25),
        ("desk01_fixed_boxes_smoke_v1", 1),
        ("desk01_fixed_boxes_v1", 25),
    ],
)
def test_bundled_suites_have_balanced_scene_counts(
    suite_id: str, episodes_per_scene: int
) -> None:
    value, _ = load_benchmark(suite_id)
    counts = {
        scene_id: sum(item["scene_id"] == scene_id for item in value["episodes"])
        for scene_id in ("D1", "D2")
    }
    assert counts == {"D1": episodes_per_scene, "D2": episodes_per_scene}


def test_bundled_suite_files_match_stack_lock() -> None:
    root = Path(__file__).resolve().parents[2]
    locked = yaml.safe_load((root / "stack.lock.yaml").read_text(encoding="utf-8"))[
        "benchmarks"
    ]
    benchmark_dir = root / "src/so101_sim_robot/benchmarks"
    actual = {
        path.stem: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in benchmark_dir.glob("*.json")
    }
    assert actual == locked


def test_reuse_and_summary(tmp_path: Path) -> None:
    video = tmp_path / "videos/success/D1.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    first = {
        "episode_id": "D1_seed_1",
        "scene_id": "D1",
        "status": "completed",
        "success": True,
        "video_path": "videos/success/D1.mp4",
        "round_trip_samples_ms": [2.0],
        "model_inference_samples_ms": [1.0],
        "clipped_action_steps": 0,
    }
    second = {
        "episode_id": "D2_seed_2",
        "scene_id": "D2",
        "status": "completed",
        "success": False,
        "video_path": "videos/failure/D2.mp4",
        "round_trip_samples_ms": [4.0],
        "model_inference_samples_ms": [3.0],
        "clipped_action_steps": 1,
    }
    (tmp_path / second["video_path"]).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / second["video_path"]).write_bytes(b"video")
    assert completed_result_is_reusable(first, tmp_path)
    config = {
        "immutable": {
            "provider_id": "test_provider",
            "checkpoint": "/tmp/checkpoint",
            "control_profile": dict(CONTROL_DEFAULTS),
        },
        "provenance": {},
    }
    summary = build_summary(plan(), {first["episode_id"]: first, second["episode_id"]: second}, config)
    assert summary["overall"]["success_rate"] == 0.5
    assert summary["by_scene"]["D1"]["success_rate"] == 1.0
    assert summary["clipped_action_steps"] == 1
