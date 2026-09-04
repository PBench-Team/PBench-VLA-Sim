from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from so101_sim_robot.pbench.layouts import selected_trials, validate_layouts
from so101_sim_robot.pbench.rules import ROUNDS, TASK_IDS, rule_for


def _pose(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> dict:
    return {"position_m": [x, y, z], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}


def _toaster_layout() -> dict:
    return {
        "toaster": _pose(0.12, 0.33),
        "front_box": _pose(-0.12, 0.24),
        "rear_box": _pose(-0.12, 0.34),
        "breads": [
            {"id": "bread_front", "model_id": "left", "pose": _pose(-0.12, 0.24, 0.04)},
            {
                "id": "bread_left_slot",
                "model_id": "right",
                "pose": _pose(0.08, 0.33, 0.13),
            },
        ],
        "mechanisms": {"switch": "white", "slider": "up"},
    }


def _desk_layout() -> dict:
    return {
        "boxes": [
            {
                "id": "small_red",
                "size": "small",
                "color": "red",
                "pose": _pose(-0.12, 0.32),
            },
            {
                "id": "small_blue",
                "size": "small",
                "color": "blue",
                "pose": _pose(0.12, 0.32),
            },
        ],
        "blocks": [
            {
                "id": "red_cube",
                "shape": "cube",
                "color": "red",
                "pose": _pose(-0.12, 0.12, 0.015),
            },
            {
                "id": "yellow_cube",
                "shape": "cube",
                "color": "yellow",
                "pose": _pose(0.0, 0.12, 0.015),
            },
            {
                "id": "blue_cube",
                "shape": "cube",
                "color": "blue",
                "pose": _pose(0.12, 0.12, 0.015),
            },
        ],
    }


def test_frozen_rules_score_one_point_per_task_round() -> None:
    for task_id in TASK_IDS:
        for round_id in ROUNDS:
            nodes = [
                node
                for prompt in rule_for(task_id, round_id)["prompts"]
                for node in prompt["nodes"]
            ]
            assert sum(node["weight"] for node in nodes) == pytest.approx(1.0)


def test_rules_match_pbench_scoring_windows_gates_and_order() -> None:
    desk_13 = {
        node["id"]: node for node in rule_for("1-3", 1)["prompts"][0]["nodes"]
    }
    assert desk_13["blue_cube_remains"]["depends_on"] == [
        "red_cube_place",
        "yellow_cube_place",
    ]
    assert desk_13["blue_cube_remains"]["terminal_only"] is True

    toaster = rule_for("2-1", 1)["prompts"]
    assert toaster[1]["gate"] == [
        {"kind": "milestone_latched", "node_id": "slider_down"},
        {"kind": "milestone_latched", "node_id": "black_button"},
    ]
    assert [node["order_index"] for node in toaster[0]["nodes"]] == [0, 1, 2, 3]
    assert toaster[0]["nodes"][2]["depends_on"] == []

    dynamic = rule_for("2-2", 1)["prompts"][1]
    assert dynamic["gate"][0]["kind"] == "state_check"
    assert dynamic["bind_target_nodes"] == [
        "front_to_right_grasp",
        "front_to_right_place",
    ]

    microwave = rule_for("3-1", 1)["prompts"]
    tiramisu = [
        node for node in microwave[1]["nodes"] if node["id"].startswith("tiramisu")
    ]
    assert {node["scoring_window"] for node in tiramisu} == {"trial"}
    assert microwave[1]["nodes"][2]["depends_on"] == []
    assert microwave[2]["gate"] == [
        {"kind": "milestone_latched", "node_id": "drawer_close"},
        {"kind": "milestone_latched", "node_id": "door_close"},
        {"kind": "milestone_latched", "node_id": "knob_right"},
    ]


def test_selected_trials_are_grid_ordered_intersection() -> None:
    assert selected_trials(("3-3", "1-1"), (3, 1)) == (
        ("1-1", 1),
        ("1-1", 3),
        ("3-3", 1),
        ("3-3", 3),
    )


def test_layout_validation_requires_only_selected_trials() -> None:
    payload = {
        "schema": "so101-pbench-layouts-v1",
        "suite_id": "pbench_v1",
        "trials": {"2-1": {"1": _toaster_layout()}},
    }
    validated = validate_layouts(payload, (("2-1", 1),))
    assert validated["trials"]["2-1"]["1"]["mechanisms"]["slider"] == "up"
    with pytest.raises(ValueError, match="incomplete"):
        validate_layouts(payload, (("2-1", 1), ("2-1", 2)))


def test_complete_layout_template_validates_with_runtime_bound_target() -> None:
    root = Path(__file__).resolve().parents[3]
    payload = json.loads(
        (root / "configs/so101-sim-robot/pbench_layouts.template.json").read_text(
            encoding="utf-8"
        )
    )
    validated = validate_layouts(payload, selected_trials())
    assert validated["trials"]["2-2"]["1"]["mechanisms"] == {
        "switch": "white",
        "slider": "up",
    }


def test_microwave_closed_initial_door_must_meet_closed_threshold() -> None:
    root = Path(__file__).resolve().parents[3]
    payload = json.loads(
        (root / "configs/so101-sim-robot/pbench_layouts.template.json").read_text(
            encoding="utf-8"
        )
    )
    payload["trials"]["3-1"]["1"]["mechanisms"]["door_angle_rad"] = 0.5
    with pytest.raises(ValueError, match="door closed"):
        validate_layouts(payload, (("3-1", 1),))


def test_layout_contract_rejects_seed_fields() -> None:
    payload = {
        "schema": "so101-pbench-layouts-v1",
        "suite_id": "pbench_v1",
        "trials": {"2-1": {"1": _toaster_layout()}},
    }
    seeded = deepcopy(payload)
    seeded["trials"]["2-1"]["1"]["layout_seed"] = 42
    with pytest.raises(ValueError, match="cannot contain seed"):
        validate_layouts(seeded, (("2-1", 1),))


def test_free_objects_accept_full_quaternions_but_static_assets_are_planar() -> None:
    layout = _desk_layout()
    layout["blocks"][0]["pose"]["quaternion_wxyz"] = [
        0.9950041653,
        0.0998334166,
        0.0,
        0.0,
    ]
    payload = {
        "schema": "so101-pbench-layouts-v1",
        "suite_id": "pbench_v1",
        "trials": {"1-3": {"1": layout}},
    }
    validate_layouts(payload, (("1-3", 1),))

    layout["boxes"][0]["pose"]["quaternion_wxyz"] = [
        0.9950041653,
        0.0998334166,
        0.0,
        0.0,
    ]
    with pytest.raises(ValueError, match="supports yaw rotation only"):
        validate_layouts(payload, (("1-3", 1),))
