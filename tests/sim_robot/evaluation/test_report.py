from __future__ import annotations

from so101_sim_robot.evaluation.report import render_summary_markdown


def _metric(successes: int, trials: int) -> dict:
    rate = successes / trials
    return {
        "successes": successes,
        "trials": trials,
        "success_rate": rate,
        "wilson_95": [0.2, 0.8],
    }


def _success_metric(
    label: str,
    overall: dict,
    train: dict,
    heldout: dict,
) -> dict:
    return {
        "label": label,
        "overall": overall,
        "by_dataset": {"dataset_v1": overall},
        "by_split": {"train_seen": train, "heldout": heldout},
        "by_dataset_split": {
            "dataset_v1": {"train_seen": train, "heldout": heldout}
        },
    }


def _control_summary() -> dict:
    train = _metric(2, 2)
    heldout = _metric(1, 2)
    overall = _metric(3, 4)
    return {
        "schema": "so101-sim-summary-v2",
        "mode": "automatic",
        "task": "desk01_v2",
        "source_id": "checkpoint_training_data",
        "provider_id": "starvla",
        "checkpoint": "/tmp/checkpoint.pt",
        "control_id": "h8_ema1",
        "control_profile": {
            "execute_horizon": 8,
            "action_ema_alpha": 1.0,
        },
        "generated_at": "2026-08-11T00:00:00+00:00",
        "overall": overall,
        "by_dataset": {"dataset_v1": overall},
        "by_split": {"train_seen": train, "heldout": heldout},
        "by_dataset_split": {
            "dataset_v1": {"train_seen": train, "heldout": heldout}
        },
        "success_metrics": {
            "success": _success_metric("任务成功", overall, train, heldout)
        },
        "timing": {
            "model_inference": {
                "count": 4,
                "mean_ms": 10.125,
                "p50_ms": 10.0,
                "p95_ms": 12.0,
                "max_ms": 13.0,
            }
        },
        "clipped_action_steps": 1,
        "task_metrics": {"by_scene": {"D1": train, "D2": heldout}},
    }


def test_control_summary_markdown_is_paper_friendly() -> None:
    report = render_summary_markdown(_control_summary())

    assert report.startswith("# 仿真闭环评测结果\n")
    assert "| 指标 | 数据集 | train-seen | heldout | 总体 |" in report
    assert "| 任务成功 | dataset_v1 | 100.0 (2/2) | 50.0 (1/2) | 75.0 (3/4) |" in report
    assert "| 任务成功 | dataset_v1 | heldout | 1/2 | 50.0 | 20.0–80.0 |" in report
    assert "### 按场景表现" in report
    assert "| D1 | 2/2 | 100.0 | 20.0–80.0 |" in report
    assert "| 模型推理 | 4 | 10.12 | 10.00 | 12.00 | 13.00 |" in report
    assert "| 动作裁剪步数 | 1 |" in report


def test_sweep_summary_markdown_compares_controls_and_reports_progress() -> None:
    control_summary = _control_summary()
    report = render_summary_markdown(
        {
            "schema": "so101-sim-sweep-summary-v2",
            "mode": "automatic",
            "task": "desk01_v2",
            "source_id": "checkpoint_training_data",
            "provider_id": "starvla",
            "checkpoint": "/tmp/checkpoint.pt",
            "generated_at": "2026-08-11T00:00:00+00:00",
            "complete": False,
            "controls": [
                {
                    "control_id": "h8_ema1",
                    "control_profile": control_summary["control_profile"],
                    "status": "complete",
                    "completed_episodes": 4,
                    "planned_episodes": 4,
                    "summary": control_summary,
                },
                {
                    "control_id": "h16_ema1",
                    "control_profile": {
                        "execute_horizon": 16,
                        "action_ema_alpha": 1.0,
                    },
                    "status": "incomplete",
                    "completed_episodes": 2,
                    "planned_episodes": 4,
                    "summary": None,
                },
            ],
        }
    )

    assert "| h8_ema1 | 完成 | 4/4 |" in report
    assert "| h16_ema1 | 未完成 | 2/4 |" in report
    expected = (
        "| h8_ema1 | 8 | 1.0 | 任务成功 | dataset_v1 | "
        "100.0 (2/2) | 50.0 (1/2) | 75.0 (3/4) |"
    )
    assert expected in report


def test_tic_tac_toe_task_tables_include_both_success_layers_and_confusion() -> None:
    summary = _control_summary()
    summary["task"] = "tic_tac_toe"
    summary["success_metrics"] = {
        "placement_success": _success_metric(
            "放置成功",
            _metric(2, 4),
            _metric(2, 2),
            _metric(0, 2),
        ),
        "task_success": _success_metric(
            "任务成功",
            _metric(1, 4),
            _metric(1, 2),
            _metric(0, 2),
        ),
    }
    summary["task_metrics"] = {
        "placement_success": _metric(2, 4),
        "task_success": _metric(1, 4),
        "by_side": {
            "black": {
                "placement_success": _metric(2, 4),
                "task_success": _metric(1, 4),
            }
        },
        "target_actual_confusion": {
            "cell_order": [0, 1],
            "matrix": [[1, 0], [0, 1]],
            "invalid_actual_by_failure": {"off_board": 2},
        },
    }

    report = render_summary_markdown(summary)

    assert "| 放置成功 | dataset_v1 | 100.0 (2/2) | 0.0 (0/2) | 50.0 (2/4) |" in report
    assert "| 任务成功 | dataset_v1 | 50.0 (1/2) | 0.0 (0/2) | 25.0 (1/4) |" in report
    assert "| 行棋方 | black | 50.0 (2/4) | 25.0 (1/4) |" in report
    assert "| 目标格 \\ 实际格 | 0 | 1 |" in report
    assert "| off_board | 2 |" in report

    sweep_report = render_summary_markdown(
        {
            "schema": "so101-sim-sweep-summary-v2",
            "mode": "automatic",
            "task": "tic_tac_toe",
            "source_id": "checkpoint_training_data",
            "provider_id": "starvla",
            "checkpoint": "/tmp/checkpoint.pt",
            "generated_at": "2026-08-11T00:00:00+00:00",
            "complete": True,
            "controls": [
                {
                    "control_id": "h8_ema1",
                    "control_profile": summary["control_profile"],
                    "status": "complete",
                    "completed_episodes": 4,
                    "planned_episodes": 4,
                    "summary": summary,
                }
            ],
        }
    )
    expected = (
        "| h8_ema1 | 8 | 1.0 | 放置成功 | dataset_v1 | "
        "100.0 (2/2) | 0.0 (0/2) | 50.0 (2/4) |"
    )
    assert expected in sweep_report
