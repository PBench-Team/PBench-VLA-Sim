from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from so101_sim_robot.pbench.results import RESULT_SCHEMA, build_summary, reusable_result
from so101_sim_robot.pbench.rules import ROUNDS, TASK_IDS
from so101_sim_robot.pbench.scoring import (
    HomeTracker,
    MilestoneTracker,
    smoothstep_commands,
)


def test_milestones_debounce_lock_and_respect_dependencies() -> None:
    prompts = [
        {
            "nodes": [
                {"id": "grasp", "kind": "grasp", "weight": 0.4, "depends_on": []},
                {
                    "id": "place",
                    "kind": "place",
                    "weight": 0.6,
                    "depends_on": ["grasp"],
                },
            ]
        }
    ]
    tracker = MilestoneTracker(prompts)
    values = {"grasp": True, "place": True}
    evaluate = lambda node: (values[node["id"]], {})
    for frame in range(1, 4):
        tracker.observe(prompts[0]["nodes"], frame, evaluate)
    assert tracker.score == pytest.approx(0.4)
    for frame in range(4, 7):
        tracker.observe(prompts[0]["nodes"], frame, evaluate)
    assert tracker.score == pytest.approx(1.0)
    values["grasp"] = values["place"] = False
    tracker.observe(prompts[0]["nodes"], 7, evaluate)
    assert tracker.score == pytest.approx(1.0)


def test_terminal_only_node_does_not_score_on_initial_observation() -> None:
    nodes = [
        {
            "id": "remain",
            "kind": "remain_on_desk",
            "weight": 1.0,
            "depends_on": [],
            "terminal_only": True,
        }
    ]
    tracker = MilestoneTracker([{"nodes": nodes}])
    tracker.observe(nodes, 1, lambda _node: (True, {}))
    assert tracker.score == 0.0
    tracker.finish_prompt(nodes, 10, lambda _node: (True, {}))
    assert tracker.score == 1.0


def test_home_requires_departure_then_25_consecutive_frames() -> None:
    home = np.zeros(6)
    tracker = HomeTracker(np.full(6, 0.04))
    assert not any(tracker.observe(home, home) for _ in range(30))
    assert not tracker.observe(np.array([0.05, 0, 0, 0, 0, 0]), home)
    assert not any(tracker.observe(home, home) for _ in range(24))
    assert tracker.observe(home, home)


def test_smoothstep_auto_home_commands_are_delta_bounded() -> None:
    start = np.array([0.8, -1.0, 1.2, 0.4, -0.2, 0.3])
    target = np.zeros(6)
    commands = smoothstep_commands(start, target)
    previous = start
    for command in commands:
        assert np.max(np.abs(command - previous)) <= 0.02 + 1e-12
        previous = command
    assert commands[-1] == pytest.approx(target)


def test_resume_hash_and_score_aggregation(tmp_path: Path) -> None:
    video = tmp_path / "videos" / "1-1_round1.mp4"
    video.parent.mkdir()
    video.write_bytes(b"video")
    row = {
        "schema": RESULT_SCHEMA,
        "trial_id": "1-1_round1",
        "trial_hash": "abc",
        "task_id": "1-1",
        "round": 1,
        "status": "completed",
        "score": 0.75,
        "success": False,
        "video_layout": "wrist_left_rear_right_rear_horizontal_v1",
        "video_path": "videos/1-1_round1.mp4",
    }
    assert reusable_result(row, tmp_path, "abc")
    assert not reusable_result(row, tmp_path, "changed")
    summary = build_summary(
        (("1-1", 1),), {"1-1_round1": row}, provider_id="openpi", checkpoint="/tmp/c"
    )
    assert summary["selected_score"] == {"score": 0.75, "out_of": 1}
    assert summary["official_score"] is None


def test_full_suite_summary_reports_official_score() -> None:
    selected = tuple((task_id, round_id) for task_id in TASK_IDS for round_id in ROUNDS)
    rows = {
        f"{task_id}_round{round_id}": {
            "task_id": task_id,
            "round": round_id,
            "status": "completed",
            "score": 1.0,
        }
        for task_id, round_id in selected
    }
    summary = build_summary(selected, rows, provider_id="openpi", checkpoint="/tmp/c")
    assert summary["official_score"] == {"score": 27.0, "out_of": 27}
    assert summary["by_task"]["1-1"] == {"score": 3.0, "out_of": 3}
    assert summary["by_round"]["1"] == {"score": 9.0, "out_of": 9}
