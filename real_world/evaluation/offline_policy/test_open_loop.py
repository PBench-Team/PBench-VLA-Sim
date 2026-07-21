"""真机训练集开环评测的轻量探针。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_open_loop import DATA_ROOT, _metric_block, build_sample_plan


DATASET = DATA_ROOT / "so101_dataset_v21"


def test_default_plan_has_2881_unpadded_samples() -> None:
    plan = build_sample_plan(DATASET, stride=8, horizon=8)
    assert len(plan) == 2881
    assert plan[0]["sample_id"] == "0:0"
    assert plan[-1]["frame_index"] + 8 <= plan[-1]["episode_length"]
    assert {row["task_index"] for row in plan} == set(range(18))


def test_max_samples_is_a_deterministic_prefix() -> None:
    full = build_sample_plan(DATASET, stride=8, horizon=8)
    short = build_sample_plan(DATASET, stride=8, horizon=8, max_samples=3)
    assert short == full[:3]


def test_metric_block_uses_joint_degrees_and_gripper_units() -> None:
    target = np.zeros((1, 2, 6), dtype=np.float32)
    prediction = np.array(
        [[[1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12]]],
        dtype=np.float32,
    )
    metrics = _metric_block(prediction, target)
    assert metrics["samples"] == 1
    assert metrics["action_vectors"] == 2
    assert metrics["joint_mae_deg"] == 4.5
    assert metrics["gripper_mae"] == 9.0
    assert metrics["per_joint_mae_deg"] == [1.5, 3.0, 4.5, 6.0, 7.5]
    assert metrics["per_horizon_gripper_mae"] == [6.0, 12.0]
