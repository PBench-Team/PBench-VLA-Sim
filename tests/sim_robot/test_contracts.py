from __future__ import annotations

import copy

import numpy as np
import pytest

from so101_sim_robot.contracts import validate_actions, validate_handshake


def handshake() -> dict:
    return {
        "protocol_version": "so101-sim-policy-v1",
        "provider_id": "test_provider",
        "adapter_version": "test-v1",
        "model_path": "/tmp/model.json",
        "robot_type": "so101",
        "observation_spec": {
            "images": [
                {
                    "role": role,
                    "target_size": [64, 64],
                    "geometry": "resize",
                    "color_space": "RGB",
                    "encoding": {"format": "png"},
                }
                for role in ("wrist", "left_rear", "right_rear")
            ],
            "states": ["joint_position"],
            "prompt": True,
        },
        "action_spec": {
            "representation": "joint_position",
            "kind": "absolute",
            "dim": 6,
            "units": "mujoco_radians",
        },
        "chunk_size": 8,
        "control_hz": 25,
        "capabilities": {
            "reset": True,
            "inference_seed": True,
            "multiplex_sessions": True,
        },
        "training_data": {
            "data_mix": "test_mix",
            "datasets": [
                {"name": "dataset", "weight": 1.0, "robot_type": "desk01_joint"}
            ],
        },
    }


def test_valid_handshake_and_actions() -> None:
    value = validate_handshake(handshake())
    assert value["chunk_size"] == 8
    assert value["training_data"]["datasets"][0]["name"] == "dataset"
    actions = validate_actions(np.zeros((8, 6)), 8)
    assert actions.shape == (8, 6)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("control_hz",), 30, "control_hz"),
        (("action_spec", "units"), "normalized_-100_100", "action_spec"),
        (("observation_spec", "states"), ["eef_pose"], "states"),
    ],
)
def test_rejects_incompatible_contract(path, value, message) -> None:
    data = copy.deepcopy(handshake())
    cursor = data
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_handshake(data)


def test_handshake_can_declare_no_multiplex_support() -> None:
    data = handshake()
    data["capabilities"]["multiplex_sessions"] = False
    assert validate_handshake(data)["capabilities"]["multiplex_sessions"] is False


def test_rejects_bad_actions() -> None:
    with pytest.raises(ValueError, match="shape"):
        validate_actions(np.zeros((7, 6)), 8)
    actions = np.zeros((8, 6))
    actions[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_actions(actions, 8)
