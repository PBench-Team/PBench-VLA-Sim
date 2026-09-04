from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from so101_sim_robot.pbench.results import RESULT_SCHEMA, build_summary, reusable_result
from so101_sim_robot.pbench.rules import ROUNDS, TASK_IDS, rule_for
from so101_sim_robot.pbench.scoring import (
    HomeTracker,
    MilestoneTracker,
    PenaltyTracker,
    smoothstep_commands,
)


def test_grasp_latches_but_place_must_hold_at_prompt_end() -> None:
    prompts = [
        {
            "id": "move",
            "nodes": [
                {
                    "id": "grasp",
                    "kind": "grasp",
                    "weight": 0.4,
                    "target": "piece",
                    "depends_on": [],
                },
                {
                    "id": "place",
                    "kind": "place",
                    "weight": 0.6,
                    "depends_on": ["grasp"],
                },
            ],
        }
    ]
    tracker = MilestoneTracker(prompts)
    values = {"grasp": True, "place": True}
    evaluate = lambda node: (values[node["id"]], {})
    tracker.start_prompt("move", evaluate, lambda _target: 0.12)
    for frame in range(1, 4):
        tracker.observe("move", frame, evaluate)
    assert tracker.score == pytest.approx(0.4)
    for frame in range(4, 7):
        tracker.observe("move", frame, evaluate)
    assert tracker.score == pytest.approx(0.4)
    values["grasp"] = values["place"] = False
    tracker.observe("move", 7, evaluate)
    tracker.finish_prompt("move", 7, evaluate)
    assert tracker.score == pytest.approx(0.4)
    by_id = {item["id"]: item for item in tracker.result()}
    assert by_id["place"]["first_frame"] == 3
    assert by_id["place"]["terminal_satisfied"] is False
    assert tracker.result()[0]["grasp_baseline_z_m"] == pytest.approx(0.12)


def test_mechanism_transient_success_does_not_score_at_prompt_end() -> None:
    node = {
        "id": "door_open",
        "kind": "mechanism",
        "weight": 1.0,
        "depends_on": [],
    }
    tracker = MilestoneTracker([{"id": "open", "nodes": [node]}])
    target_reached = True
    evaluate = lambda _node: (target_reached, {"target_reached": target_reached})
    tracker.start_prompt("open", lambda _node: (False, {}), lambda _target: 0.0)
    for frame in range(1, 4):
        tracker.observe("open", frame, evaluate)
    assert tracker.score == 0.0

    target_reached = False
    tracker.observe("open", 4, evaluate)
    tracker.finish_prompt("open", 4, evaluate)

    result = tracker.result()[0]
    assert tracker.score == 0.0
    assert result["first_frame"] == 1
    assert result["latched"] is False
    assert result["terminal_satisfied"] is False


def test_mechanism_satisfied_only_at_terminal_does_not_score() -> None:
    node = {
        "id": "door_open",
        "kind": "mechanism",
        "weight": 1.0,
        "depends_on": [],
    }
    tracker = MilestoneTracker([{"id": "open", "nodes": [node]}])
    tracker.start_prompt("open", lambda _node: (False, {}), lambda _target: 0.0)
    tracker.finish_prompt("open", 10, lambda _node: (True, {"target_reached": True}))

    result = tracker.result()[0]
    assert tracker.score == 0.0
    assert result["first_frame"] is None
    assert result["terminal_satisfied"] is True
    assert result["latched"] is False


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
    tracker = MilestoneTracker([{"id": "only", "nodes": nodes}])
    tracker.start_prompt("only", lambda _node: (True, {}), lambda _target: 0.0)
    tracker.observe("only", 1, lambda _node: (True, {}))
    assert tracker.score == 0.0
    tracker.finish_prompt("only", 10, lambda _node: (True, {}))
    assert tracker.score == 1.0


def test_trial_window_scores_early_tiramisu_with_trial_baseline() -> None:
    prompts = [
        {"id": "open", "nodes": []},
        {
            "id": "load",
            "nodes": [
                {
                    "id": "tiramisu_grasp",
                    "kind": "grasp",
                    "weight": 1.0,
                    "target": "tiramisu",
                    "depends_on": [],
                    "scoring_window": "trial",
                }
            ],
        },
    ]
    tracker = MilestoneTracker(prompts)
    tracker.start_trial(lambda _target: 0.08)
    tracker.start_prompt("open", lambda _node: (False, {}), lambda _target: 9.0)
    seen = []

    def evaluate(node: dict) -> tuple[bool, dict]:
        seen.append(node["grasp_baseline_z_m"])
        return True, {}

    for frame in range(1, 4):
        tracker.observe("open", frame, evaluate)
    assert tracker.score == 1.0
    assert seen == [0.08, 0.08, 0.08]


def test_mechanism_satisfied_at_prompt_start_is_preconditioned() -> None:
    prompts = [
        {
            "id": "load",
            "nodes": [
                {
                    "id": "drawer_close",
                    "kind": "mechanism",
                    "weight": 1.0,
                    "depends_on": [],
                }
            ],
        }
    ]
    tracker = MilestoneTracker(prompts)
    tracker.start_prompt("load", lambda _node: (True, {"value": 0.0}), lambda _: 0.0)
    for frame in range(1, 5):
        tracker.observe("load", frame, lambda _node: (True, {}))
    result = tracker.result()[0]
    assert tracker.score == 0.0
    assert result["preconditioned"] is True
    assert result["latched"] is False


def test_order_penalty_uses_latch_order_and_penalties_multiply() -> None:
    nodes = [
        {
            "id": f"node_{index}",
            "kind": "other",
            "weight": 0.25,
            "depends_on": [],
            "order_index": index,
        }
        for index in range(4)
    ]
    tracker = MilestoneTracker([{"id": "toast", "nodes": nodes}])
    active = set()

    def evaluate(node: dict) -> tuple[bool, dict]:
        return node["id"] in active, {}

    for start, node_id in zip((1, 4, 7, 10), ("node_3", "node_0", "node_1", "node_2")):
        active = {node_id}
        for frame in range(start, start + 3):
            tracker.observe("toast", frame, evaluate)
    active = {node["id"] for node in nodes}
    tracker.finish_prompt("toast", 13, evaluate)
    order = tracker.apply_order_penalty("toast")
    tracker.apply_penalty(("node_0",), "other_penalty", 0.5)
    assert order == {
        "actual": ["node_3", "node_0", "node_1", "node_2"],
        "canonical": ["node_0", "node_1", "node_2", "node_3"],
        "first_mismatch_index": 0,
        "penalized_nodes": ["node_0", "node_1", "node_2", "node_3"],
    }
    assert tracker.score == pytest.approx(0.4375)
    by_id = {item["id"]: item for item in tracker.result()}
    assert by_id["node_0"]["multiplier"] == pytest.approx(0.25)
    assert by_id["node_1"]["multiplier"] == pytest.approx(0.5)


class _TouchScene:
    def __init__(self, touched: set[str]) -> None:
        self._touched = touched

    def bread_ids(self) -> tuple[str, ...]:
        return ("target", "foreign")

    def touched(self, target: str) -> tuple[bool, dict]:
        return target in self._touched, {"target": target}


def test_foreign_bread_touch_halves_only_prompt_grasp_and_place() -> None:
    nodes = [
        {
            "id": "grasp",
            "kind": "grasp",
            "weight": 0.3,
            "target": "target",
            "depends_on": [],
        },
        {
            "id": "place",
            "kind": "place",
            "weight": 0.3,
            "target": "target",
            "depends_on": ["grasp"],
        },
        {"id": "switch", "kind": "mechanism", "weight": 0.4, "depends_on": []},
    ]
    prompts = [{"id": "toast", "nodes": nodes}]
    milestones = MilestoneTracker(prompts)
    penalties = PenaltyTracker("2-3", prompts, milestones)
    scene = _TouchScene({"foreign"})
    penalties.begin_prompt("toast", scene)
    penalties.observe("toast", 5, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    assert by_id["grasp"]["penalties"] == ["toaster_foreign_bread"]
    assert by_id["place"]["multiplier"] == 0.5
    assert by_id["switch"]["multiplier"] == 1.0
    assert penalties.result("toast")["toaster_foreign_bread"]["touched_breads"]


def _latch_desk_13(milestones: MilestoneTracker, *, remain: bool = True) -> None:
    evaluate = lambda node: (node["kind"] != "remain_on_desk" or remain, {})
    milestones.start_prompt("sort", evaluate, lambda _target: 0.0)
    for frame in range(1, 7):
        milestones.observe("sort", frame, evaluate)
    milestones.finish_prompt("sort", 7, evaluate)


def test_blue_cube_remain_requires_policy_home() -> None:
    prompts = rule_for("1-3", 1)["prompts"]
    milestones = MilestoneTracker(prompts)
    penalties = PenaltyTracker("1-3", prompts, milestones)
    _latch_desk_13(milestones)
    penalties.finish_prompt("sort", termination="timeout_auto_home")
    remain = next(
        item for item in milestones.result() if item["id"] == "blue_cube_remains"
    )
    assert remain["terminal_satisfied"] is True
    assert remain["latched"] is True
    assert remain["awarded"] == 0.0
    assert remain["penalties"] == ["not_policy_home"]
    assert penalties.result("sort")["not_policy_home"] == {
        "termination": "timeout_auto_home",
        "required": "policy_returned_home",
    }
    assert milestones.score == pytest.approx(0.6)


def test_blue_cube_remain_scores_when_policy_returns_home() -> None:
    prompts = rule_for("1-3", 1)["prompts"]
    milestones = MilestoneTracker(prompts)
    penalties = PenaltyTracker("1-3", prompts, milestones)
    _latch_desk_13(milestones)
    penalties.finish_prompt("sort", termination="policy_returned_home")
    remain = next(
        item for item in milestones.result() if item["id"] == "blue_cube_remains"
    )
    assert remain["awarded"] == pytest.approx(0.4)
    assert remain["penalties"] == []
    assert penalties.result("sort")["not_policy_home"] is None
    assert milestones.score == pytest.approx(1.0)


def test_blue_cube_remain_requires_red_and_yellow_place() -> None:
    prompts = rule_for("1-3", 1)["prompts"]
    milestones = MilestoneTracker(prompts)
    penalties = PenaltyTracker("1-3", prompts, milestones)
    evaluate = lambda node: (node["kind"] == "grasp", {})
    milestones.start_prompt("sort", evaluate, lambda _target: 0.0)
    for frame in range(1, 4):
        milestones.observe("sort", frame, evaluate)
    milestones.finish_prompt("sort", 4, lambda _node: (True, {}))
    penalties.finish_prompt("sort", termination="policy_returned_home")
    remain = next(
        item for item in milestones.result() if item["id"] == "blue_cube_remains"
    )
    assert remain["terminal_satisfied"] is False
    assert remain["latched"] is False
    assert remain["awarded"] == 0.0
    assert milestones.score == pytest.approx(0.3)


def test_blue_cube_touch_zeros_remain_even_after_policy_home() -> None:
    prompts = rule_for("1-3", 1)["prompts"]
    milestones = MilestoneTracker(prompts)
    penalties = PenaltyTracker("1-3", prompts, milestones)
    _latch_desk_13(milestones)
    penalties.observe("sort", 2, _TouchScene({"blue_cube"}))
    penalties.finish_prompt("sort", termination="policy_returned_home")
    remain = next(
        item for item in milestones.result() if item["id"] == "blue_cube_remains"
    )
    assert remain["penalties"] == ["blue_cube_touched"]
    assert remain["awarded"] == 0.0
    assert milestones.score == pytest.approx(0.6)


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
    assert not reusable_result({**row, "schema": "so101-pbench-result-v1"}, tmp_path, "abc")
    assert not reusable_result({**row, "schema": "so101-pbench-result-v2"}, tmp_path, "abc")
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
