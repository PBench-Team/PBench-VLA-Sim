"""real2sim manifest 与单位适配的轻量探针。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_manifest import build_manifest, parse_instruction
from run_closed_loop import FixedRateStepper
from unit_adapter import real_action_to_sim_units, sim_state_to_real_units


PROJECT_ROOT = HERE.parents[3]
DATA_ROOT = Path(os.environ.get("DATA_ROOT_DIR", PROJECT_ROOT / "real_world/datasets"))


def test_unit_adapter_round_trip() -> None:
    low = np.array([-1.9, -1.7, -1.69, -1.65, -2.74, -0.17453])
    high = np.array([1.9, 1.7, 1.69, 1.65, 2.84, 1.74533])
    qpos = np.array([0.2, -1.2, 1.1, 0.6, -0.3, 0.4])
    real = sim_state_to_real_units(qpos, low, high)
    recovered, clipped = real_action_to_sim_units(real, low, high)
    assert not clipped
    np.testing.assert_allclose(recovered, qpos, atol=1e-6)


def test_unit_adapter_reports_clipping() -> None:
    low = np.full(6, -1.0)
    high = np.full(6, 1.0)
    command, clipped = real_action_to_sim_units(
        np.array([200.0, 0.0, 0.0, 0.0, 0.0, 150.0]),
        low,
        high,
    )
    assert clipped
    assert np.all(command <= high)
    assert np.all(command >= low)


def test_parse_all_real_tasks() -> None:
    path = DATA_ROOT / "so101_dataset_v21/meta/tasks.jsonl"
    tasks = [json.loads(line)["task"] for line in path.read_text().splitlines() if line]
    assert len(tasks) == 18
    signatures = [parse_instruction(task) for task in tasks]
    assert len(set(signatures)) == 18


def test_manifest_has_exact_100_balanced_tasks() -> None:
    tasks = DATA_ROOT / "so101_dataset_v21/meta/tasks.jsonl"
    manifest = build_manifest(tasks, start_seed=300000, episodes=100)
    assert len(manifest["items"]) == 100
    counts = {int(key): value for key, value in manifest["task_quotas"].items()}
    assert sum(counts.values()) == 100
    assert sorted(counts.values()) == [5] * 8 + [6] * 10
    assert {row["real_task_index"] for row in manifest["items"]} == set(range(18))


def test_fixed_rate_stepper_exactly_tracks_30_hz() -> None:
    class Opt:
        timestep = 0.001

    class Model:
        opt = Opt()

    stepper = FixedRateStepper(Model(), control_hz=30.0)
    substeps = [stepper.next_substeps() for _ in range(30)]
    assert set(substeps) == {33, 34}
    assert sum(substeps) == 1000
