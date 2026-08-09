from __future__ import annotations

from pathlib import Path

from so101_sim_robot.results import (
    build_sweep_control_summary,
    completed_sweep_result_is_reusable,
)


def _plan() -> dict:
    return {
        "schema": "so101-sim-auto-plan-v1",
        "datasets": [
            {"name": "dataset", "output_key": "dataset_key"},
        ],
        "episodes": [
            {
                "episode_id": "train",
                "dataset": "dataset",
                "split": "train_seen",
                "scene_id": "D1",
            },
            {
                "episode_id": "test",
                "dataset": "dataset",
                "split": "heldout",
                "scene_id": "D1",
            },
        ],
    }


def _result(episode_id: str, split: str, success: bool) -> dict:
    return {
        "episode_id": episode_id,
        "dataset": "dataset",
        "split": split,
        "scene_id": "D1",
        "status": "completed",
        "success": success,
        "video_path": None,
        "round_trip_samples_ms": [3.0],
        "model_inference_samples_ms": [1.0],
        "broker_queue_samples_ms": [0.5],
        "broker_worker_round_trip_samples_ms": [2.0],
        "clipped_action_steps": 0,
    }


def test_video_policy_controls_reuse(tmp_path: Path) -> None:
    success = _result("train", "train_seen", True)
    failure = _result("test", "heldout", False)
    assert completed_sweep_result_is_reusable(success, tmp_path, "none")
    assert completed_sweep_result_is_reusable(success, tmp_path, "failures")
    assert not completed_sweep_result_is_reusable(failure, tmp_path, "failures")
    failure["video_path"] = "videos/failure.mp4"
    video = tmp_path / failure["video_path"]
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    assert completed_sweep_result_is_reusable(failure, tmp_path, "failures")


def test_control_summary_groups_dataset_and_split() -> None:
    rows = {
        "train": _result("train", "train_seen", True),
        "test": _result("test", "heldout", False),
    }
    config = {
        "control_id": "h8_ema1",
        "control_profile": {"execute_horizon": 8, "action_ema_alpha": 1.0},
    }
    summary = build_sweep_control_summary(_plan(), rows, config)
    assert summary["overall"]["success_rate"] == 0.5
    assert summary["by_dataset"]["dataset"]["trials"] == 2
    assert summary["by_split"]["train_seen"]["success_rate"] == 1.0
    assert summary["by_dataset_split"]["dataset"]["heldout"]["success_rate"] == 0.0
    assert summary["timing"]["broker_queue"]["mean_ms"] == 0.5
    assert "batching" not in summary


def test_control_summary_reports_request_weighted_batch_occupancy() -> None:
    rows = {
        "train": _result("train", "train_seen", True),
        "test": _result("test", "heldout", False),
    }
    rows["train"].update(
        {
            "inference_batch_size_actual_samples": [4, 2],
            "inference_batch_size_fixed_samples": [4, 4],
            "broker_batch_wait_samples_ms": [0.0, 2.0],
            "broker_batch_arrival_span_samples_ms": [1.0, 0.5],
        }
    )
    rows["test"].update(
        {
            "inference_batch_size_actual_samples": [2],
            "inference_batch_size_fixed_samples": [4],
            "broker_batch_wait_samples_ms": [2.0],
            "broker_batch_arrival_span_samples_ms": [0.5],
        }
    )
    summary = build_sweep_control_summary(
        _plan(),
        rows,
        {
            "control_id": "h8_ema1",
            "control_profile": {"execute_horizon": 8, "action_ema_alpha": 1.0},
        },
    )
    assert summary["batching"]["request_weighted_actual_size"]["mean"] == 8 / 3
    assert summary["batching"]["request_weighted_actual_size"]["distribution"] == {
        "2": 2,
        "4": 1,
    }
    assert summary["batching"]["request_weighted_occupancy_ratio_mean"] == 2 / 3
    assert summary["timing"]["broker_batch_wait"]["mean_ms"] == 4 / 3
