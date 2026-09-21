from __future__ import annotations

import math

import pytest

pytest.importorskip("mujoco")

from so101_sim_robot.pbench.rules import TASK_IDS
from so101_sim_robot.pbench.scenes import (
    TABLE_RGBA_GRAY,
    TABLE_RGBA_ORANGE,
    TABLE_RGBA_WHITE,
    PBenchScene,
    _contained_without_rest,
    make_scene,
    table_rgba_for_task,
)
from tasks.common.scene_base import TABLE_RGBA


def _pose(position: list[float], yaw: float = 0.0) -> dict:
    return {
        "position_m": position,
        "quaternion_wxyz": [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)],
    }


@pytest.mark.parametrize(
    ("task_id", "layout", "expected_kind"),
    [
        (
            "1-1",
            {
                "board": _pose([0.0, 0.31, 0.0]),
                "pieces": [
                    {
                        "id": "black_piece",
                        "color": "black",
                        "initial_cell": None,
                        "pose": _pose([-0.15, 0.12, 0.015]),
                    },
                    {
                        "id": "white_fixed",
                        "color": "white",
                        "initial_cell": 0,
                        "pose": _pose([-0.0655, 0.3755, 0.02]),
                    },
                ],
            },
            "tic_tac_toe",
        ),
        (
            "1-2",
            {
                "boxes": [
                    {
                        "id": "medium_red",
                        "size": "medium",
                        "color": "red",
                        "pose": _pose([-0.12, 0.32, 0.0]),
                    },
                    {
                        "id": "small_yellow",
                        "size": "small",
                        "color": "yellow",
                        "pose": _pose([0.12, 0.32, 0.0]),
                    },
                ],
                "blocks": [
                    {
                        "id": "red_cuboid",
                        "shape": "cuboid",
                        "color": "red",
                        "pose": _pose([-0.12, 0.12, 0.015]),
                    },
                    {
                        "id": "red_l_block",
                        "shape": "l_block",
                        "color": "red",
                        "pose": _pose([-0.04, 0.12, 0.015]),
                    },
                    {
                        "id": "blue_cuboid",
                        "shape": "cuboid",
                        "color": "blue",
                        "pose": _pose([0.04, 0.12, 0.015]),
                    },
                    {
                        "id": "green_cuboid",
                        "shape": "cuboid",
                        "color": "green",
                        "pose": _pose([0.12, 0.12, 0.015]),
                    },
                ],
            },
            "desk",
        ),
        (
            "1-3",
            {
                "boxes": [
                    {
                        "id": "small_red",
                        "size": "small",
                        "color": "red",
                        "pose": _pose([-0.12, 0.32, 0.0]),
                    },
                    {
                        "id": "small_blue",
                        "size": "small",
                        "color": "blue",
                        "pose": _pose([0.12, 0.32, 0.0]),
                    },
                ],
                "blocks": [
                    {
                        "id": "red_cube",
                        "shape": "cube",
                        "color": "red",
                        "pose": _pose([-0.12, 0.12, 0.015]),
                    },
                    {
                        "id": "yellow_cube",
                        "shape": "cube",
                        "color": "yellow",
                        "pose": _pose([0.0, 0.12, 0.015]),
                    },
                    {
                        "id": "blue_cube",
                        "shape": "cube",
                        "color": "blue",
                        "pose": _pose([0.12, 0.12, 0.015]),
                    },
                ],
            },
            "desk",
        ),
        (
            "2-1",
            {
                "toaster": _pose([0.124, 0.331, 0.0]),
                "front_box": _pose([-0.14, 0.23, 0.005]),
                "rear_box": _pose([-0.14, 0.36, 0.005]),
                "breads": [
                    {
                        "id": "bread_front",
                        "model_id": "left",
                        "pose": _pose([-0.14, 0.23, 0.04]),
                    },
                    {
                        "id": "bread_left_slot",
                        "model_id": "right",
                        "pose": _pose([0.082, 0.331, 0.13]),
                    },
                ],
                "mechanisms": {"switch": "white", "slider": "up"},
            },
            "toaster",
        ),
        (
            "3-1",
            {
                "microwave": _pose([0.0564329698, 0.426, 0.0775231123]),
                "tiramisu": _pose([-0.12, 0.22, 0.01185142]),
                "mechanisms": {
                    "door_angle_rad": 0.0,
                    "drawer_extension_m": 0.0,
                    "knob_angle_rad": -math.pi / 2.0,
                },
            },
            "microwave",
        ),
    ],
)
def test_explicit_scene_instances_compile(
    task_id: str, layout: dict, expected_kind: str
) -> None:
    scene = make_scene(task_id, layout)
    try:
        assert scene.kind == expected_kind
        assert scene.model.nq > 0
        assert scene.model.opt.timestep == pytest.approx(0.001)
        assert scene.model.opt.noslip_iterations == 5
        geom = int(scene.model.geom("table").id)
        assert tuple(scene.model.geom_rgba[geom]) == pytest.approx(
            table_rgba_for_task(task_id)
        )
    finally:
        scene.close()


def test_table_rgba_follows_task_column() -> None:
    expected = {"1": TABLE_RGBA_ORANGE, "2": TABLE_RGBA_GRAY, "3": TABLE_RGBA_WHITE}
    assert TABLE_RGBA_ORANGE == tuple(float(part) for part in TABLE_RGBA.split())
    for task_id in TASK_IDS:
        assert table_rgba_for_task(task_id) == expected[task_id.split("-")[1]]


def test_tic_tac_toe_place_does_not_require_preplaced_pieces_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = PBenchScene("tic_tac_toe", None, None, {}, {"pieces": []})
    monkeypatch.setattr(
        scene,
        "_tic_tac_toe_piece_metrics",
        lambda _target, _destination: {
            "inside_cell": True,
            "board_contact": True,
            "released": True,
            "stable": True,
        },
    )
    monkeypatch.setattr(
        scene,
        "board_state_preserved",
        lambda _target: {
            "board_state_preserved": False,
            "preplaced_pieces": {"piece": {"preserved": False}},
        },
    )
    success, diagnostic = scene._tic_tac_toe_place("active", 1)
    assert success is True
    assert diagnostic["board_state_preserved"] is False


def test_tic_tac_toe_place_does_not_require_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = PBenchScene("tic_tac_toe", None, None, {}, {"pieces": []})
    monkeypatch.setattr(
        scene,
        "_tic_tac_toe_piece_metrics",
        lambda _target, _destination: {
            "inside_cell": True,
            "board_contact": True,
            "released": True,
            "stable": False,
        },
    )
    monkeypatch.setattr(
        scene,
        "board_state_preserved",
        lambda _target: {"board_state_preserved": True, "preplaced_pieces": {}},
    )
    success, diagnostic = scene._tic_tac_toe_place("active", 1)
    assert success is True
    assert diagnostic["active_piece"]["stable"] is False


def test_contained_without_rest_ignores_motion() -> None:
    toaster = {
        "supported_by_floor": True,
        "released": True,
        "stable": False,
    }
    desk = {
        "center_xy_inside": True,
        "solid_xy_fraction": 0.8,
        "minimum_solid_xy_fraction": 0.5,
        "supported_by_box": True,
        "table_contact": False,
        "released": True,
        "stable": False,
    }
    drawer = {
        "center_xy_inside": True,
        "solid_xy_fraction": 0.95,
        "minimum_solid_xy_fraction": 0.9,
        "supported_by_container": True,
        "support_geom_contact": False,
        "released": True,
        "stable": False,
    }
    assert _contained_without_rest(toaster) is True
    assert _contained_without_rest({**toaster, "supported_by_floor": False}) is False
    assert _contained_without_rest(desk) is True
    assert _contained_without_rest({**desk, "table_contact": True}) is False
    assert _contained_without_rest(drawer) is True
    assert _contained_without_rest({**drawer, "released": False}) is False
