from __future__ import annotations

import math

import pytest

pytest.importorskip("mujoco")

from so101_sim_robot.pbench.scenes import make_scene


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
    finally:
        scene.close()
