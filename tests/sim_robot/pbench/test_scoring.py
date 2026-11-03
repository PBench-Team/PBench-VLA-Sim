from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from so101_sim_robot.pbench.results import RESULT_SCHEMA, build_summary, reusable_result
from so101_sim_robot.pbench.rules import ROUNDS, TASK_IDS, rule_for
from so101_sim_robot.pbench.scoring import (
    FOREIGN_BREAD_CONTACT_HOLD_FRAMES,
    FOREIGN_BREAD_UNSEATED_FRAMES,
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


def test_50_hz_scoring_preserves_25_hz_debounce_duration() -> None:
    node = {
        "id": "grasp",
        "kind": "grasp",
        "weight": 1.0,
        "target": "piece",
        "depends_on": [],
    }
    tracker = MilestoneTracker([{"id": "move", "nodes": [node]}], control_hz=50)
    evaluate = lambda _node: (True, {})
    tracker.start_prompt("move", evaluate, lambda _target: 0.0)
    for frame in range(1, 6):
        tracker.observe("move", frame, evaluate)
    assert tracker.score == 0.0
    tracker.observe("move", 6, evaluate)
    assert tracker.score == 1.0
    assert tracker.result()[0]["first_frame"] == 1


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


@pytest.mark.parametrize("completed", [(2, 3), (0, 2, 3)])
def test_order_penalty_compares_only_completed_nodes(completed) -> None:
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

    def evaluate(node):
        return node["id"] in active, {}

    for step, index in enumerate(completed):
        active.add(f"node_{index}")
        for frame in range(step * 3 + 1, step * 3 + 4):
            tracker.observe("toast", frame, evaluate)
    tracker.finish_prompt("toast", len(completed) * 3 + 1, evaluate)
    order = tracker.apply_order_penalty("toast")
    assert order["actual"] == order["canonical"] == [f"node_{i}" for i in completed]
    assert order["penalized_nodes"] == []
    assert tracker.score == pytest.approx(len(completed) * 0.25)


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
    def __init__(
        self,
        touched: set[str] | None = None,
        positions: dict[str, list[float]] | None = None,
        seats: dict[str, str | None] | None = None,
    ) -> None:
        self._touched = set(touched or ())
        self.positions = positions or {
            "target": [0.0, 0.0, 0.0],
            "foreign": [0.0, 0.0, 0.0],
        }
        self.seats = seats or {
            "target": "toaster_right_slot",
            "foreign": "rear_container",
        }

    def bread_ids(self) -> tuple[str, ...]:
        return ("target", "foreign")

    def touched(self, target: str) -> tuple[bool, dict]:
        return target in self._touched, {"target": target}

    def object_position(self, target: str) -> np.ndarray:
        return np.asarray(self.positions[target], dtype=float)

    def bread_occupied_seats(self, target: str) -> tuple[str, ...]:
        seat = self.seats.get(target)
        if seat is None:
            return ()
        if isinstance(seat, str):
            return (seat,)
        return tuple(seat)

    def bread_seat(self, target: str) -> str | None:
        occupied = self.bread_occupied_seats(target)
        return occupied[0] if occupied else None


def _toaster_prompt() -> list[dict]:
    return [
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


def _foreign_penalties(scene: _TouchScene) -> tuple[MilestoneTracker, PenaltyTracker]:
    prompts = [{"id": "toast", "nodes": _toaster_prompt()}]
    milestones = MilestoneTracker(prompts)
    penalties = PenaltyTracker("2-3", prompts, milestones)
    penalties.begin_prompt("toast", scene)
    return milestones, penalties


def test_foreign_bread_brief_touch_does_not_penalize() -> None:
    scene = _TouchScene({"foreign"})
    milestones, penalties = _foreign_penalties(scene)
    penalties.observe("toast", 5, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == []
    assert by_id["place"]["multiplier"] == 1.0
    assert by_id["switch"]["multiplier"] == 1.0
    assert foreign["touched_breads"] == {}
    assert foreign["breads"]["foreign"]["first_contact_frame"] == 5
    assert foreign["breads"]["foreign"]["consecutive_contact_frames"] == 1


def test_foreign_bread_sustained_contact_halves_grasp_and_place() -> None:
    scene = _TouchScene({"foreign"})
    milestones, penalties = _foreign_penalties(scene)
    for frame in range(1, FOREIGN_BREAD_CONTACT_HOLD_FRAMES + 1):
        penalties.observe("toast", frame, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == ["toaster_foreign_bread"]
    assert by_id["place"]["multiplier"] == 0.5
    assert by_id["switch"]["multiplier"] == 1.0
    assert foreign["penalized_breads"] == ["foreign"]
    assert foreign["breads"]["foreign"]["reasons"] == ["sustained_contact"]
    assert foreign["touched_breads"]


def test_foreign_bread_contact_counter_resets_after_break() -> None:
    scene = _TouchScene({"foreign"})
    milestones, penalties = _foreign_penalties(scene)
    hold = FOREIGN_BREAD_CONTACT_HOLD_FRAMES
    for frame in range(1, hold):
        penalties.observe("toast", frame, scene)
    scene._touched.clear()
    penalties.observe("toast", hold, scene)
    scene._touched.add("foreign")
    for frame in range(hold + 1, 2 * hold):
        penalties.observe("toast", frame, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == []
    assert foreign["penalized_breads"] == []
    assert foreign["breads"]["foreign"]["max_consecutive_contact_frames"] == hold - 1


def test_foreign_bread_still_in_start_seat_if_leaning_on_same_and_other() -> None:
    scene = _TouchScene()
    milestones, penalties = _foreign_penalties(scene)
    scene.seats["foreign"] = ("rear_container", "front_container")
    penalties.observe("toast", 3, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == []
    assert foreign["penalized_breads"] == []
    assert "rear_container" in foreign["breads"]["foreign"]["occupied_seats"]


def test_foreign_bread_in_container_slide_does_not_penalize() -> None:
    scene = _TouchScene()
    milestones, penalties = _foreign_penalties(scene)
    scene.positions["foreign"] = [0.10, 0.0, 0.0]
    penalties.observe("toast", 3, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == []
    assert foreign["penalized_breads"] == []
    assert foreign["breads"]["foreign"]["seat"] == "rear_container"


def test_foreign_bread_relocated_to_other_seat_halves_grasp_and_place() -> None:
    scene = _TouchScene()
    milestones, penalties = _foreign_penalties(scene)
    scene.seats["foreign"] = "front_container"
    penalties.observe("toast", 3, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == ["toaster_foreign_bread"]
    assert by_id["place"]["multiplier"] == 0.5
    assert by_id["switch"]["multiplier"] == 1.0
    assert foreign["breads"]["foreign"]["reasons"] == ["left_start_seat"]
    assert foreign["breads"]["foreign"]["seat"] == "front_container"


def test_foreign_bread_brief_unseat_does_not_penalize() -> None:
    scene = _TouchScene()
    milestones, penalties = _foreign_penalties(scene)
    scene.seats["foreign"] = None
    for frame in range(1, FOREIGN_BREAD_UNSEATED_FRAMES):
        penalties.observe("toast", frame, scene)
    scene.seats["foreign"] = "rear_container"
    penalties.observe("toast", FOREIGN_BREAD_UNSEATED_FRAMES, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == []
    assert foreign["penalized_breads"] == []
    assert foreign["breads"]["foreign"]["consecutive_unseated_frames"] == 0


def test_foreign_bread_unseated_halves_grasp_and_place() -> None:
    scene = _TouchScene()
    milestones, penalties = _foreign_penalties(scene)
    scene.seats["foreign"] = None
    for frame in range(1, FOREIGN_BREAD_UNSEATED_FRAMES + 1):
        penalties.observe("toast", frame, scene)
    by_id = {item["id"]: item for item in milestones.result()}
    foreign = penalties.result("toast")["toaster_foreign_bread"]
    assert by_id["grasp"]["penalties"] == ["toaster_foreign_bread"]
    assert foreign["breads"]["foreign"]["reasons"] == ["left_start_seat"]
    assert foreign["breads"]["foreign"]["consecutive_unseated_frames"] == (
        FOREIGN_BREAD_UNSEATED_FRAMES
    )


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


def test_blue_cube_remain_does_not_require_red_and_yellow_place() -> None:
    prompts = rule_for("1-3", 1)["prompts"]
    milestones = MilestoneTracker(prompts)
    penalties = PenaltyTracker("1-3", prompts, milestones)
    evaluate = lambda node: (False, {"on_desk": False})
    milestones.start_prompt("sort", evaluate, lambda _target: 0.0)
    for frame in range(1, 4):
        milestones.observe("sort", frame, evaluate)
    milestones.finish_prompt("sort", 4, evaluate)
    penalties.finish_prompt("sort", termination="policy_returned_home")
    remain = next(
        item for item in milestones.result() if item["id"] == "blue_cube_remains"
    )
    assert remain["depends_on"] == []
    assert remain["terminal_satisfied"] is True
    assert remain["latched"] is True
    assert remain["awarded"] == pytest.approx(0.4)
    assert remain["diagnostic"] == {"on_desk": False}
    assert milestones.score == pytest.approx(0.4)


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
    # v3 rows came from the plain joint-interpolation auto-home.
    assert not reusable_result({**row, "schema": "so101-pbench-result-v3"}, tmp_path, "abc")
    traced = {**row, "physics_trace": {"directory": "physics/trial", "incomplete_step": False}}
    assert not reusable_result(traced, tmp_path, "abc")
    directory = tmp_path / "physics/trial"
    directory.mkdir(parents=True)
    for name in ("model.mjb", "trace.npz"):
        (directory / name).write_bytes(b"recorded")
    assert reusable_result(traced, tmp_path, "abc")
    traced["physics_trace"]["incomplete_step"] = True
    assert not reusable_result(traced, tmp_path, "abc")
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
