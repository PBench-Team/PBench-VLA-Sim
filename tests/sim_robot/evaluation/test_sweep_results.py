from __future__ import annotations

from pathlib import Path

from so101_sim_robot.evaluation.plans import build_episode_plan, canonical_sha256
from so101_sim_robot.evaluation.results import (
    build_summary,
    completed_sweep_result_is_reusable,
)
from so101_sim_robot.tasks.desk01_v2.plugin import CONTROL_DEFAULTS


def _plan() -> dict:
    return build_episode_plan(
        mode="automatic",
        task="desk01_v2",
        source={"kind": "test", "id": "test", "sha256": "sha256"},
        selection={"strategy": "test", "parameters": {}},
        datasets=[{"name": "dataset", "output_key": "dataset_key"}],
        control_defaults=dict(CONTROL_DEFAULTS),
        episodes=[
            {
                "episode_id": "train",
                "dataset": "dataset",
                "dataset_key": "dataset_key",
                "split": "train_seen",
                "scene_id": "D1",
                "sampling_mode": "task_layout",
            },
            {
                "episode_id": "test",
                "dataset": "dataset",
                "dataset_key": "dataset_key",
                "split": "heldout",
                "scene_id": "D1",
                "sampling_mode": "task_layout",
            },
        ],
    )


def _run_config(plan: dict) -> dict:
    return {
        "immutable": {
            "provider_id": "test_provider",
            "checkpoint": "/tmp/checkpoint",
            "episode_plan_sha256": canonical_sha256(plan),
        },
        "provenance": {},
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
        "video_layout": "wrist_left_rear_right_rear_horizontal_v1",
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
    plan = _plan()
    summary = build_summary(plan, rows, _run_config(plan), config)
    assert summary["overall"]["success_rate"] == 0.5
    assert summary["by_dataset"]["dataset"]["trials"] == 2
    assert summary["by_split"]["train_seen"]["success_rate"] == 1.0
    assert summary["by_dataset_split"]["dataset"]["heldout"]["success_rate"] == 0.0
    assert summary["success_metrics"]["success"]["label"] == "任务成功"
    assert (
        summary["success_metrics"]["success"]["by_dataset_split"]["dataset"]
        ["heldout"]["success_rate"]
        == 0.0
    )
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
    plan = _plan()
    summary = build_summary(
        plan,
        rows,
        _run_config(plan),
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


def test_control_summary_aggregates_eef_ik_diagnostics() -> None:
    rows = {
        "train": _result("train", "train_seen", True),
        "test": _result("test", "heldout", False),
    }
    rows["train"].update(
        {
            "ik_nonconverged_steps": 2,
            "ik_held_steps": 0,
            "ik_solve_samples_ms": [1.0, 3.0],
            "ik_position_residual_samples_m": [0.001, 0.002],
            "ik_rotation_residual_samples_rad": [0.02, 0.04],
        }
    )
    rows["test"].update(
        {
            "ik_nonconverged_steps": 1,
            "ik_held_steps": 1,
            "ik_solve_samples_ms": [2.0],
            "ik_position_residual_samples_m": [0.003],
            "ik_rotation_residual_samples_rad": [0.06],
        }
    )
    plan = _plan()
    summary = build_summary(
        plan,
        rows,
        _run_config(plan),
        {
            "control_id": "h8_ema1",
            "control_profile": {"execute_horizon": 8, "action_ema_alpha": 1.0},
        },
    )
    diagnostics = summary["ik_diagnostics"]
    assert diagnostics["nonconverged_steps"] == 3
    assert diagnostics["held_steps"] == 1
    assert diagnostics["solve"]["mean_ms"] == 2.0
    assert diagnostics["position_residual"]["max"] == 0.003
    assert diagnostics["rotation_residual"]["p95"] > 0.05
