from __future__ import annotations

import mujoco
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.assets.toaster.model import ARM_ACTUATOR_KV, ARM_JOINT_DAMPING
from tasks.toaster.catalog import layouts_for_task
from tasks.common.scene_base import ROBOT_JOINT_NAMES
from tasks.toaster.environment import arm_dynamics_snapshot, make_env
from tasks.toaster.expert.probe import run_task_probe


def test_toaster_keeps_the_menagerie_arm_dynamics() -> None:
    env = make_env()
    try:
        for name in ROBOT_JOINT_NAMES[:5]:
            joint_id = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            actuator_id = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            assert env.model.dof_damping[env.model.jnt_dofadr[joint_id]] == (
                ARM_JOINT_DAMPING
            )
            assert env.model.actuator_biasprm[actuator_id, 2] == -ARM_ACTUATOR_KV
        snapshot = arm_dynamics_snapshot(env.model)
        assert snapshot["source"] == "SO101_menagerie_asset"
        assert set(snapshot["joints"]) == set(ROBOT_JOINT_NAMES[:5])
    finally:
        env.close()


@pytest.mark.parametrize(
    ("task_id", "initial_endpoint", "final_endpoint"),
    [
        ("task2", "white", "black"),
        ("task3", "black", "white"),
        ("task4", "up", "down"),
        ("task5", "down", "up"),
    ],
)
def test_mechanism_replays_cross_their_endpoints(
    task_id: str,
    initial_endpoint: str,
    final_endpoint: str,
) -> None:
    # task5 was never recorded on layout0, so take the first covered layout.
    result = run_task_probe(task_id, layout_id=layouts_for_task(task_id)[0])

    assert result["success"] is True, result.get("replay", result)
    replay = result["replay"]
    assert replay["failure_reason"] is None
    evaluation = replay["evaluation"]
    assert evaluation["preservation"]["success"] is True
    assert evaluation["robot_home"]["success"] is True
    step = evaluation["step_results"][0]
    assert step["initial_endpoint"] == initial_endpoint
    assert step["final_endpoint"] == final_endpoint


def test_the_replay_stays_faithful_to_the_real_clip() -> None:
    result = run_task_probe("task2", layout_id=0)

    diagnostics = result["replay"]["diagnostics"]
    assert diagnostics["worst_position_error_mm"] < 5.0
    assert diagnostics["worst_wrist_error_mrad"] < 100.0
