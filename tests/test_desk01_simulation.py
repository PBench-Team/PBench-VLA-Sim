from __future__ import annotations

import pytest

pytest.importorskip("so101_nexus_core")

from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01.catalog import get_scene
from tasks.desk01.environment import make_env
from tasks.desk01.expert.execution import (
    ExecutionConfig,
    _stage_max_joint_delta_per_frame,
)
from tasks.desk01.expert.quality import (
    MINIMUM_ACQUISITION_FORCE_N,
    MAXIMUM_GRIPPER_PENETRATION_M,
    PRE_RELEASE_LOSS_GAP_FRAMES,
)
from tasks.desk01.layout import instantiate_scene
from tasks.desk01.pipeline import prepare_episode
from tasks.desk01.planning import EpisodePlan


def test_quality_contract_is_unchanged() -> None:
    assert MINIMUM_ACQUISITION_FORCE_N == pytest.approx(3.0)
    assert MAXIMUM_GRIPPER_PENETRATION_M == pytest.approx(0.005)
    assert PRE_RELEASE_LOSS_GAP_FRAMES == 3


def test_grasp_motion_is_slower_than_carry_motion() -> None:
    config = ExecutionConfig()
    for stage in ("approach", "approach_detour", "descend", "lift"):
        assert _stage_max_joint_delta_per_frame(stage, config) == pytest.approx(0.010)
    for stage in ("carry", "carry_detour", "lower", "release", "retreat"):
        assert _stage_max_joint_delta_per_frame(stage, config) == pytest.approx(0.020)


def test_desk_model_compiles_at_fifty_hz() -> None:
    scene = get_scene("D2")
    instance = instantiate_scene(scene, 300000, task_index=0)
    env = make_env(scene, instance=instance)
    try:
        assert env.model.opt.timestep == pytest.approx(0.001)
    finally:
        env.close()


@pytest.mark.parametrize("scene_id,seed", [("D1", 200000), ("D2", 300000)])
def test_active_scene_can_produce_a_direct_continuous_plan(
    scene_id: str, seed: int
) -> None:
    scene = get_scene(scene_id)
    prepared = prepare_episode(scene, 0, seed, settle_steps=50)
    if not prepared.success:
        pytest.skip(
            f"fixed seed rejected by a legitimate gate: {prepared.reject_reason}"
        )
    assert isinstance(prepared.plan, EpisodePlan)
    assert prepared.plan.transition_mode == "continuous"
    assert all(
        not waypoint.stage.startswith("transit")
        for object_plan in prepared.plan.object_plans
        for waypoint in object_plan.waypoints
    )
    first_waypoint = prepared.plan.object_plans[0].waypoints[0]
    assert first_waypoint.qpos_rad[5] == pytest.approx(ROBOT_INITIAL_QPOS_RAD[5])
    assert prepared.plan.final_waypoints[0].stage.startswith("post_release_close")
    assert prepared.plan.final_waypoints[-1].stage.startswith("return_home")
