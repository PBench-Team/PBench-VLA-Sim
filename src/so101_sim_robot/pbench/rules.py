"""Frozen PBench v1 prompts, score nodes, dependencies, and prompt gates."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

SUITE_ID = "pbench_v1"
RULES_SCHEMA = "so101-pbench-rules-v1"
TASK_IDS = tuple(f"{row}-{column}" for row in range(1, 4) for column in range(1, 4))
ROUNDS = (1, 2, 3)
DEFAULT_PROMPT_DURATION_S = 120.0


def _node(
    node_id: str,
    kind: str,
    weight: float,
    *,
    target: str | None = None,
    destination: str | int | None = None,
    depends_on: tuple[str, ...] = (),
    terminal_only: bool = False,
    order_index: int | None = None,
    scoring_window: str = "prompt",
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": node_id,
        "kind": kind,
        "weight": weight,
        "depends_on": list(depends_on),
        "scoring_window": scoring_window,
    }
    if target is not None:
        result["target"] = target
    if destination is not None:
        result["destination"] = destination
    if terminal_only:
        result["terminal_only"] = True
    if order_index is not None:
        result["order_index"] = order_index
    return result


def _prompt(
    prompt_id: str,
    text: str,
    nodes: list[dict[str, Any]],
    *,
    gate: list[dict[str, Any]] | None = None,
    max_duration_s: float = DEFAULT_PROMPT_DURATION_S,
    bind_target_nodes: tuple[str, ...] = (),
) -> dict[str, Any]:
    result = {
        "id": prompt_id,
        "text": text,
        "max_duration_s": max_duration_s,
        "gate": list(gate or ()),
        "nodes": nodes,
    }
    if bind_target_nodes:
        result["bind_target_nodes"] = list(bind_target_nodes)
    return result


def _grasp_place(
    prefix: str,
    target: str,
    destination: str | int,
    weight: float,
    *,
    order_start: int | None = None,
    scoring_window: str = "prompt",
) -> list[dict[str, Any]]:
    grasp = f"{prefix}_grasp"
    return [
        _node(
            grasp,
            "grasp",
            weight,
            target=target,
            order_index=order_start,
            scoring_window=scoring_window,
        ),
        _node(
            f"{prefix}_place",
            "place",
            weight,
            target=target,
            destination=destination,
            depends_on=(grasp,),
            order_index=None if order_start is None else order_start + 1,
            scoring_window=scoring_window,
        ),
    ]


_TTT_ROUNDS = {
    1: (
        "black_far_center",
        "black_piece",
        1,
        "Place the black cube in the far center cell.",
    ),
    2: (
        "white_near_right",
        "white_piece",
        8,
        "Place the white cube in the near right cell.",
    ),
    3: (
        "black_middle_left",
        "black_piece",
        3,
        "Place the black cube in the middle left cell.",
    ),
}


def _ttt_round(round_id: int) -> dict[str, Any]:
    variant, piece, cell, text = _TTT_ROUNDS[round_id]
    return {
        "layout_kind": "tic_tac_toe",
        "variant": variant,
        "prompts": [
            _prompt(
                "move",
                text,
                _grasp_place("piece", piece, cell, 0.5),
            )
        ],
    }


_DESK_12_NODES = [
    *_grasp_place("red_cuboid", "red_cuboid", "medium_red", 0.125),
    *_grasp_place("red_l_block", "red_l_block", "medium_red", 0.125),
    *_grasp_place("blue_cuboid", "blue_cuboid", "small_yellow", 0.125),
    *_grasp_place("green_cuboid", "green_cuboid", "small_yellow", 0.125),
]
_DESK_13_NODES = [
    *_grasp_place("red_cube", "red_cube", "small_red", 0.15),
    *_grasp_place("yellow_cube", "yellow_cube", "small_blue", 0.15),
    _node(
        "blue_cube_remains",
        "remain_on_desk",
        0.4,
        target="blue_cube",
        depends_on=("red_cube_place", "yellow_cube_place"),
        terminal_only=True,
    ),
]


def _toaster_task_21() -> list[dict[str, Any]]:
    front_transfer = _grasp_place(
        "front_to_right",
        "bread_front",
        "toaster_right_slot",
        0.125,
        order_start=0,
    )
    first = [
        *front_transfer,
        _node(
            "slider_down",
            "mechanism",
            0.125,
            target="slider",
            destination="down",
            order_index=2,
        ),
        _node(
            "black_button",
            "mechanism",
            0.125,
            target="switch",
            destination="black",
            order_index=3,
        ),
    ]
    left_transfer = _grasp_place(
        "left_to_rear",
        "bread_left_slot",
        "rear_container",
        0.125,
        order_start=2,
    )
    second = [
        _node(
            "white_button",
            "mechanism",
            0.125,
            target="switch",
            destination="white",
            order_index=0,
        ),
        _node(
            "slider_up",
            "mechanism",
            0.125,
            target="slider",
            destination="up",
            order_index=1,
        ),
        *left_transfer,
    ]
    return [
        _prompt(
            "toast_front",
            "Place the bread from the front box into the right toaster slot, then slide the gray lever on the left downward, and press the black button on the left",
            first,
            max_duration_s=180.0,
        ),
        _prompt(
            "recover_left",
            "Press the white button on the right, then lift the gray lever on the left upward, and finally place the bread from the left toaster slot into the back box",
            second,
            gate=[
                {"kind": "milestone_latched", "node_id": "slider_down"},
                {"kind": "milestone_latched", "node_id": "black_button"},
            ],
            max_duration_s=180.0,
        ),
    ]


def _toaster_task_22() -> list[dict[str, Any]]:
    left_transfer = _grasp_place(
        "left_to_rear", "bread_left_slot", "rear_container", 0.125
    )
    right_transfer = _grasp_place(
        "right_to_front", "bread_right_slot", "front_container", 0.125
    )
    front_transfer = _grasp_place(
        "front_to_right",
        "__bound_front_bread__",
        "toaster_right_slot",
        0.125,
        order_start=0,
    )
    return [
        _prompt(
            "unload_slots",
            "Place the bread slice on the left side of the bread machine into the back box, and the bread slice on the right side into the front box",
            [
                *left_transfer,
                *right_transfer,
            ],
            max_duration_s=180.0,
        ),
        _prompt(
            "toast_front",
            "Place the bread from the front box into the right toaster slot, then slide the gray lever on the left downward, and press the black button on the left",
            [
                *front_transfer,
                _node(
                    "slider_down",
                    "mechanism",
                    0.125,
                    target="slider",
                    destination="down",
                    order_index=2,
                ),
                _node(
                    "black_button",
                    "mechanism",
                    0.125,
                    target="switch",
                    destination="black",
                    order_index=3,
                ),
            ],
            gate=[
                {
                    "kind": "state_check",
                    "check": "front_container_has_bread",
                    "destination": "front_container",
                },
            ],
            max_duration_s=180.0,
            bind_target_nodes=("front_to_right_grasp", "front_to_right_place"),
        ),
    ]


def _toaster_task_23() -> list[dict[str, Any]]:
    transfer = _grasp_place(
        "rear_to_left",
        "bread_rear",
        "toaster_left_slot",
        0.25,
        order_start=0,
    )
    return [
        _prompt(
            "toast_rear",
            "Place the bread from the back box into the left toaster slot, then slide the gray lever on the left downward, and press the black button on the left",
            [
                *transfer,
                _node(
                    "slider_down",
                    "mechanism",
                    0.25,
                    target="slider",
                    destination="down",
                    order_index=2,
                ),
                _node(
                    "black_button",
                    "mechanism",
                    0.25,
                    target="switch",
                    destination="black",
                    order_index=3,
                ),
            ],
            max_duration_s=180.0,
        )
    ]


def _microwave_prompts(long_three: bool) -> list[dict[str, Any]]:
    prompt1_nodes = [
        _node("door_open_1", "mechanism", 0.1, target="door", destination="open"),
        _node(
            "drawer_open_1",
            "mechanism",
            0.1,
            target="drawer",
            destination="open",
        ),
    ]
    prompt2_nodes = [
        *_grasp_place(
            "tiramisu",
            "tiramisu",
            "drawer",
            0.1,
            scoring_window="trial",
        ),
        _node(
            "drawer_close",
            "mechanism",
            0.1,
            target="drawer",
            destination="closed",
        ),
        _node(
            "door_close",
            "mechanism",
            0.1,
            target="door",
            destination="closed",
        ),
        _node(
            "knob_right",
            "mechanism",
            0.1,
            target="knob",
            destination="right",
        ),
    ]
    prompts = [
        _prompt(
            "open",
            "Open the door of the microwave, then pull out the drawer",
            prompt1_nodes,
            max_duration_s=180.0,
        ),
        _prompt(
            "load",
            "Put the tiramisu in the drawer, push the drawer back, close the door of the microwave, then turn the knob clockwise from the left to the right",
            prompt2_nodes,
            gate=[
                {"kind": "milestone_latched", "node_id": "door_open_1"},
                {"kind": "milestone_latched", "node_id": "drawer_open_1"},
            ],
            max_duration_s=180.0,
        ),
    ]
    if long_three:
        prompts.append(
            _prompt(
                "reopen",
                "Turn the knob counterclockwise from the right to the left, open the door of the microwave, then pull out the drawer",
                [
                    _node(
                        "knob_left", "mechanism", 0.1, target="knob", destination="left"
                    ),
                    _node(
                        "door_open_2",
                        "mechanism",
                        0.1,
                        target="door",
                        destination="open",
                    ),
                    _node(
                        "drawer_open_2",
                        "mechanism",
                        0.1,
                        target="drawer",
                        destination="open",
                    ),
                ],
                gate=[
                    {"kind": "milestone_latched", "node_id": "drawer_close"},
                    {"kind": "milestone_latched", "node_id": "door_close"},
                    {"kind": "milestone_latched", "node_id": "knob_right"},
                ],
                max_duration_s=180.0,
            )
        )
    return prompts


def _microwave_33() -> list[dict[str, Any]]:
    return [
        _prompt(
            "pull_drawer",
            "Pull out the drawer",
            [
                _node(
                    "drawer_open", "mechanism", 0.2, target="drawer", destination="open"
                )
            ],
        ),
        _prompt(
            "load",
            "Put the tiramisu in the drawer, push the drawer back, close the door of the microwave, then turn the knob clockwise from the left to the right",
            [
                *_grasp_place(
                    "tiramisu",
                    "tiramisu",
                    "drawer",
                    0.1,
                    scoring_window="trial",
                ),
                _node(
                    "drawer_close",
                    "mechanism",
                    0.2,
                    target="drawer",
                    destination="closed",
                ),
                _node(
                    "door_close",
                    "mechanism",
                    0.2,
                    target="door",
                    destination="closed",
                ),
                _node(
                    "knob_right",
                    "mechanism",
                    0.2,
                    target="knob",
                    destination="right",
                ),
            ],
            gate=[{"kind": "milestone_latched", "node_id": "drawer_open"}],
            max_duration_s=180.0,
        ),
    ]


_TASKS: dict[str, dict[str, Any]] = {
    "1-1": {"scene_kind": "tic_tac_toe", "rounds": {r: _ttt_round(r) for r in ROUNDS}},
    "1-2": {
        "scene_kind": "desk",
        "rounds": {
            r: {
                "layout_kind": "desk",
                "prompts": [
                    _prompt(
                        "sort",
                        "Place red rectangular block and red L-shaped block into the medium red box, and blue rectangular block and green rectangular block into the small yellow box",
                        deepcopy(_DESK_12_NODES),
                        max_duration_s=180.0,
                    )
                ],
            }
            for r in ROUNDS
        },
    },
    "1-3": {
        "scene_kind": "desk",
        "rounds": {
            r: {
                "layout_kind": "desk",
                "prompts": [
                    _prompt(
                        "sort",
                        "Place red cube into the small red box and yellow cube into the small blue box, leave blue cube on the desk",
                        deepcopy(_DESK_13_NODES),
                    )
                ],
            }
            for r in ROUNDS
        },
    },
    "2-1": {
        "scene_kind": "toaster",
        "rounds": {
            r: {"layout_kind": "toaster", "prompts": _toaster_task_21()} for r in ROUNDS
        },
    },
    "2-2": {
        "scene_kind": "toaster",
        "rounds": {
            r: {"layout_kind": "toaster", "prompts": _toaster_task_22()} for r in ROUNDS
        },
    },
    "2-3": {
        "scene_kind": "toaster",
        "rounds": {
            r: {"layout_kind": "toaster", "prompts": _toaster_task_23()} for r in ROUNDS
        },
    },
    "3-1": {
        "scene_kind": "microwave",
        "rounds": {
            r: {"layout_kind": "microwave", "prompts": _microwave_prompts(True)}
            for r in ROUNDS
        },
    },
    "3-2": {
        "scene_kind": "microwave",
        "rounds": {
            r: {"layout_kind": "microwave", "prompts": _microwave_prompts(True)}
            for r in ROUNDS
        },
    },
    "3-3": {
        "scene_kind": "microwave",
        "rounds": {
            r: {"layout_kind": "microwave", "prompts": _microwave_33()} for r in ROUNDS
        },
    },
}


def rules_payload() -> dict[str, Any]:
    """Return a defensive copy of the frozen rules."""

    return {
        "schema": RULES_SCHEMA,
        "suite_id": SUITE_ID,
        "task_order": list(TASK_IDS),
        "round_order": list(ROUNDS),
        "tasks": deepcopy(_TASKS),
    }


def rule_for(task_id: str, round_id: int) -> dict[str, Any]:
    try:
        return deepcopy(_TASKS[task_id]["rounds"][round_id])
    except KeyError as error:
        raise ValueError(f"unknown PBench trial {task_id}/round{round_id}") from error


def validate_rules() -> None:
    for task_id in TASK_IDS:
        total_by_round = []
        for round_id in ROUNDS:
            rule = rule_for(task_id, round_id)
            nodes = [node for prompt in rule["prompts"] for node in prompt["nodes"]]
            node_ids = [node["id"] for node in nodes]
            if len(node_ids) != len(set(node_ids)):
                raise ValueError(f"duplicate milestone id in {task_id}/round{round_id}")
            for prompt in rule["prompts"]:
                ordered = [
                    node["order_index"]
                    for node in prompt["nodes"]
                    if "order_index" in node
                ]
                if ordered and sorted(ordered) != list(range(len(prompt["nodes"]))):
                    raise ValueError(
                        f"non-contiguous order_index in {task_id}/{prompt['id']}"
                    )
            total_by_round.append(sum(float(node["weight"]) for node in nodes))
        if any(abs(total - 1.0) > 1e-9 for total in total_by_round):
            raise ValueError(f"PBench task {task_id} must score exactly 1.0 per round")


validate_rules()

__all__ = [
    "DEFAULT_PROMPT_DURATION_S",
    "ROUNDS",
    "RULES_SCHEMA",
    "SUITE_ID",
    "TASK_IDS",
    "rule_for",
    "rules_payload",
    "validate_rules",
]
