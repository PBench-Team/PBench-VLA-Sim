import mujoco
import numpy as np
import pytest

from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.collection.prepare import prepare_episode
from tasks.desk01_v2.environment import make_env
from tasks.desk01_v2.expert.planner import (
    _placement_candidates_for_block,
    generate_grasp_candidates,
)
from tasks.desk01_v2.layout import (
    CUBOID_UPRIGHT_PROBABILITY,
    block_quaternion_wxyz,
    block_rotation_matrix,
    instantiate_scene,
    placement_corners,
)
from tasks.desk01_v2.validation import validate_instance_physics


def _upright_d2_instance():
    scene = get_scene("D2")
    instance = instantiate_scene(scene, 0, task_index=0)
    assert instance.placement("cuboid_yellow").orientation == "upright"
    return scene, instance


def test_cuboids_are_sampled_upright_with_forty_percent_probability() -> None:
    scene = get_scene("D2")
    instances = [instantiate_scene(scene, seed, task_index=0) for seed in range(500)]
    upright = sum(
        instance.placement("cuboid_yellow").orientation == "upright"
        for instance in instances
    )

    assert upright / len(instances) == pytest.approx(
        CUBOID_UPRIGHT_PROBABILITY,
        abs=0.05,
    )
    assert all(
        instance.placement("l_block_blue").orientation == "flat"
        for instance in instances
    )


def test_upright_cuboid_rotation_puts_the_visual_hole_on_the_table() -> None:
    half = float(np.sqrt(0.5))
    np.testing.assert_allclose(
        block_quaternion_wxyz(0.0, "upright"),
        (half, -half, 0.0, 0.0),
        atol=1e-12,
    )
    for yaw in (0.0, 0.7, -1.2):
        rotation = block_rotation_matrix(yaw, "upright")
        np.testing.assert_allclose(rotation[:, 1], [0.0, 0.0, -1.0], atol=1e-12)
        np.testing.assert_allclose(
            rotation @ np.array([0.0, 0.025, 0.0]),
            [0.0, 0.0, -0.025],
            atol=1e-12,
        )


def test_upright_cuboid_uses_a_square_footprint_and_fifty_mm_height() -> None:
    scene, instance = _upright_d2_instance()
    placement = instance.placement("cuboid_yellow")
    (corners,) = placement_corners(
        placement,
        {"id": "cuboid_yellow", "shape": "cuboid"},
    )

    edge_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    np.testing.assert_allclose(edge_lengths, 0.030, atol=1e-12)
    assert placement.center_m[2] == pytest.approx(0.025)
    assert validate_instance_physics(
        instance,
        scene=scene,
        settle_steps=250,
    ).passed


def test_upright_cuboid_uses_cube_style_top_grasps_and_stays_upright_on_place() -> None:
    scene, instance = _upright_d2_instance()
    env = make_env(scene, instance=instance)
    try:
        block_id = "cuboid_yellow"
        body = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, block_id)
        rotation = np.asarray(env.data.xmat[body], dtype=float).reshape(3, 3)
        # Local +Y is the visual-hole face; Rx(-pi/2) puts it against the table.
        np.testing.assert_allclose(rotation[:, 1], [0.0, 0.0, -1.0], atol=1e-8)

        grasps = generate_grasp_candidates(env, block_id)
        assert len(grasps) == 12
        assert {grasp.candidate_id.rsplit("_", 1)[0] for grasp in grasps} == {
            f"upright_axis_{axis}_offset_{offset_mm:+d}mm"
            for axis in ("x", "z")
            for offset_mm in (-6, 0, 6)
        }
        assert all(grasp.required_opening_m == pytest.approx(0.030) for grasp in grasps)
        assert all(abs(grasp.world_pinch_axis[2]) < 1e-8 for grasp in grasps)
        assert all(
            grasp.world_point_m[2]
            == pytest.approx(float(env.data.xpos[body][2]) + 0.004)
            for grasp in grasps
        )

        placements = _placement_candidates_for_block(env, block_id, "medium_red")
        assert placements
        assert all(placement.orientation == "upright" for placement in placements)
        assert all(
            placement.center_m[2] == pytest.approx(0.030) for placement in placements
        )
    finally:
        env.close()


def test_upright_cuboid_has_a_complete_collision_checked_plan() -> None:
    # Seed 0 puts the upright cuboid at the far reach corner (0.43 m from the base),
    # where no grasp meets the 0.96 pinch-axis score; seed 5 is the first upright
    # D2 seed that plans.
    scene = get_scene("D2")
    assert instantiate_scene(scene, 5, task_index=0).placement(
        "cuboid_yellow"
    ).orientation == "upright"
    prepared = prepare_episode(scene, 0, 5, settle_steps=250)

    assert prepared.success
    assert prepared.plan is not None
    cuboid_plan = next(
        plan for plan in prepared.plan.object_plans if plan.block_id == "cuboid_yellow"
    )
    assert cuboid_plan.grasp.candidate_id.startswith("upright_axis_")
    assert cuboid_plan.placement.orientation == "upright"
