from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from tasks.tic_tac_toe.layout import SAMPLING_MODE
from so101_sim_robot.evaluation.plans import canonical_sha256, finalize_plan
from so101_sim_robot.evaluation.results import build_summary, completed_result_is_reusable
from so101_sim_robot.evaluation.suites import (
    load_suite_source,
    validate_suite_source,
)
from so101_sim_robot.tasks.desk01.plugin import CONTROL_DEFAULTS
from so101_sim_robot.tasks.registry import load_task
from so101_sim_robot.tasks.tic_tac_toe.plugin import (
    CONTROL_DEFAULTS as TIC_TAC_TOE_CONTROL_DEFAULTS,
)


def source() -> dict:
    return {
        "schema": "so101-sim-benchmark-v1",
        "suite_id": "desk01_test_v1",
        "task": "desk01",
        "sampling_mode": "fixed_boxes",
        "generation": {},
        "control_profile": dict(CONTROL_DEFAULTS),
        "episodes": [
            {
                "episode_id": "D1_seed_1",
                "scene_id": "D1",
                "task_index": 0,
                "layout_seed": 1,
            },
            {
                "episode_id": "D2_seed_2",
                "scene_id": "D2",
                "task_index": 0,
                "layout_seed": 2,
            },
        ],
    }


def _compile(value: dict, tmp_path: Path) -> dict:
    validated = validate_suite_source(value)
    path = tmp_path / f"{validated['suite_id']}.json"
    path.write_text(json.dumps(validated), encoding="utf-8")
    return finalize_plan(
        load_task(validated["task"]).compile_benchmark(
            validated,
            source_path=path,
        )
    )


def test_source_validation_and_v2_compilation(tmp_path: Path) -> None:
    value = validate_suite_source(source())
    assert canonical_sha256(value) == canonical_sha256(source())
    plan = _compile(value, tmp_path)
    assert plan["schema"] == "so101-sim-episode-plan-v2"
    assert plan["mode"] == "benchmark"
    assert {row["sampling_mode"] for row in plan["episodes"]} == {"fixed_boxes"}

    value["episodes"][1]["episode_id"] = value["episodes"][0]["episode_id"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_suite_source(value)


def test_tic_tac_toe_benchmark_episode_schema(tmp_path: Path) -> None:
    value = {
        "schema": "so101-sim-benchmark-v1",
        "suite_id": "tic_tac_toe_test_v1",
        "task": "tic_tac_toe",
        "sampling_mode": SAMPLING_MODE,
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
    assert _compile(value, tmp_path)["task"] == "tic_tac_toe"
    value["control_profile"] = dict(CONTROL_DEFAULTS)
    with pytest.raises(ValueError, match="official control_profile"):
        validate_suite_source(value)
    value["control_profile"] = dict(TIC_TAC_TOE_CONTROL_DEFAULTS)
    value["episodes"][0]["optimal_cell"] = 9
    with pytest.raises(ValueError, match="optimal_cell"):
        _compile(value, tmp_path)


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
    suite_id: str,
    episodes_per_scene: int,
) -> None:
    value, _ = load_suite_source(suite_id)
    counts = {
        scene_id: sum(item["scene_id"] == scene_id for item in value["episodes"])
        for scene_id in ("D1", "D2")
    }
    assert counts == {"D1": episodes_per_scene, "D2": episodes_per_scene}


def test_bundled_suite_files_match_stack_lock() -> None:
    root = Path(__file__).resolve().parents[3]
    locked = yaml.safe_load((root / "stack.lock.yaml").read_text(encoding="utf-8"))[
        "benchmarks"
    ]
    benchmark_dir = root / "src/so101_sim_robot/benchmarks"
    actual = {
        path.stem: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in benchmark_dir.glob("*.json")
    }
    assert actual == locked


def test_reuse_and_unified_summary(tmp_path: Path) -> None:
    video = tmp_path / "videos/success/D1.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    first = {
        "episode_id": "D1_seed_1",
        "scene_id": "D1",
        "status": "completed",
        "success": True,
        "video_path": "videos/success/D1.mp4",
        "video_layout": "wrist_left_rear_right_rear_horizontal_v1",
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
        "video_layout": "wrist_left_rear_right_rear_horizontal_v1",
        "round_trip_samples_ms": [4.0],
        "model_inference_samples_ms": [3.0],
        "clipped_action_steps": 1,
    }
    (tmp_path / second["video_path"]).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / second["video_path"]).write_bytes(b"video")
    assert completed_result_is_reusable(first, tmp_path)
    plan = _compile(source(), tmp_path)
    run_config = {
        "immutable": {
            "provider_id": "test_provider",
            "checkpoint": "/tmp/checkpoint",
            "episode_plan_sha256": canonical_sha256(plan),
        },
        "provenance": {},
    }
    summary = build_summary(
        plan,
        {first["episode_id"]: first, second["episode_id"]: second},
        run_config,
        {"control_id": "default", "control_profile": dict(CONTROL_DEFAULTS)},
    )
    assert summary["schema"] == "so101-sim-summary-v2"
    assert summary["overall"]["success_rate"] == 0.5
    assert summary["task_metrics"]["by_scene"]["D1"]["success_rate"] == 1.0
    assert summary["clipped_action_steps"] == 1
