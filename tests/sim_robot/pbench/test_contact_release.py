"""Regressions for the task-local contact release rules."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from so101_sim_robot.pbench.scenes import _set_free_body_pose, make_scene
from so101_sim_robot.pbench.scoring import auto_home
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tools.sim_robot.check_toaster_contact_release import hold_snapshot

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/pbench/red_box_contact.json"
MICROWAVE_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures/pbench/microwave_contact_release.json"
)
TOASTER_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures/pbench/toaster_contact_stall.json"
)


def blocked_red_box():
    case = json.loads(FIXTURE.read_text())
    scene = make_scene(case["task_id"], case["initial_layout"])
    scene.data.qpos[scene.arm.qadr] = case["final_state"]["robot_qpos_rad"]
    for logical, pose in case["final_state"]["bodies"].items():
        _set_free_body_pose(scene.env, scene.logical_bodies[logical], pose)
    mujoco.mj_forward(scene.model, scene.data)
    return scene


@pytest.mark.parametrize("local_wall_pair,expected", [(False, False), (True, True)])
def test_red_box_withdrawal_with_local_wall_pair(local_wall_pair, expected):
    scene = blocked_red_box()
    try:
        assert scene.model.opt.noslip_iterations == 5
        if not local_wall_pair:
            scene.model.pair_dim[:] = 6
            mujoco.mj_forward(scene.model, scene.data)
        target = np.asarray(ROBOT_INITIAL_QPOS_RAD)
        worst_depth = []

        def capture():
            worst_depth.append(
                max((max(0.0, -c.dist) for c in scene.data.contact), default=0)
            )

        result = auto_home(
            scene, target, np.full(6, 0.04), control_hz=50, capture=capture
        )
        assert result["success"] is expected
        assert np.max(worst_depth) < 0.003
        if expected:
            assert np.max(np.abs(scene.arm.qpos() - target)) < 0.04
            # Releasing the robot must not throw the previously placed cube out.
            assert scene.data.xpos[scene.model.body("red_cube").id, 2] < 0.03
        else:
            assert np.max(np.abs(scene.arm.qpos() - target)) > 2.0
    finally:
        scene.close()


def test_local_pair_parameters_leave_grasps_and_geoms_unchanged():
    scene = blocked_red_box()
    try:
        model = scene.model
        fixed = model.geom("fixed_jaw_mesh0").id
        wall = model.geom("small_red_front").id
        block = model.geom("red_cube_collision").id
        matches = np.flatnonzero(
            ((model.pair_geom1 == fixed) & (model.pair_geom2 == wall))
            | ((model.pair_geom1 == wall) & (model.pair_geom2 == fixed))
        )
        assert matches.size == 1
        pair = int(matches[0])
        assert model.pair_dim[pair] == 3
        np.testing.assert_allclose(
            model.pair_friction[pair], [0.6, 0.6, 0.005, 0.0005, 0.0005]
        )
        np.testing.assert_allclose(model.pair_solref[pair], [0.01, 1.0])
        np.testing.assert_allclose(
            model.pair_solimp[pair], [0.9, 0.95, 0.001, 0.5, 2.0]
        )

        # The pinned robot geometry and object grasp contact remain six-dimensional.
        assert model.geom_condim[fixed] == 6
        assert model.geom_condim[block] == 6
        assert not np.any(
            ((model.pair_geom1 == fixed) & (model.pair_geom2 == block))
            | ((model.pair_geom1 == block) & (model.pair_geom2 == fixed))
        )

        initial = [
            contact
            for contact in scene.data.contact
            if {int(contact.geom1), int(contact.geom2)} == {fixed, wall}
        ]
        assert initial and all(contact.dim == 3 for contact in initial)
    finally:
        scene.close()


def blocked_microwave(case_id: str):
    fixture = json.loads(MICROWAVE_FIXTURE.read_text())
    case = next(row for row in fixture["terminal_cases"] if row["id"] == case_id)
    scene = make_scene(case["task_id"], case["initial_layout"])
    state = case["terminal_state"]
    scene.data.qpos[scene.arm.qadr] = state["robot_qpos_rad"]
    _set_free_body_pose(scene.env, "tiramisu", state["tiramisu"])
    for key, name in {
        "door_angle_rad": "microwave_right_door_joint",
        "drawer_extension_m": "microwave_drawer_joint",
        "knob_angle_rad": "microwave_lever_joint",
    }.items():
        scene.data.qpos[scene.model.joint(name).qposadr[0]] = state["mechanisms"][key]
    scene.data.qvel[:] = 0.0
    scene.data.ctrl[scene.arm.aids] = scene.arm.qpos()
    # The fixture was recorded before camera_box2 was shifted (robotstudio_so101
    # PROVENANCE.md); restore its upstream pose so the recorded blocking contact exists.
    scene.model.geom("camera_box2").pos[:] = (-0.001, 0.06, -0.04)
    mujoco.mj_forward(scene.model, scene.data)
    return scene


@pytest.mark.parametrize("case_id", ["3-2_round2", "3-3_round3"])
@pytest.mark.parametrize("local_surface_pair,expected", [(False, False), (True, True)])
def test_microwave_withdrawal_with_local_surface_pair(
    case_id, local_surface_pair, expected
):
    scene = blocked_microwave(case_id)
    try:
        assert scene.model.opt.noslip_iterations == 5
        if not local_surface_pair:
            scene.model.pair_dim[:] = 6
            scene.model.pair_solref[:] = [0.01, 1.0]
            mujoco.mj_forward(scene.model, scene.data)
        initial_robot_contacts = [
            contact
            for contact in scene.data.contact
            if (
                (
                    mujoco.mj_id2name(
                        scene.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)
                    )
                    or ""
                ).startswith(("fixed_jaw", "moving_jaw", "camera_"))
                or (
                    mujoco.mj_id2name(
                        scene.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)
                    )
                    or ""
                ).startswith(("fixed_jaw", "moving_jaw", "camera_"))
            )
        ]
        assert initial_robot_contacts
        expected_dim = 3 if local_surface_pair else 6
        assert all(contact.dim == expected_dim for contact in initial_robot_contacts)

        target = np.asarray(ROBOT_INITIAL_QPOS_RAD)
        result = auto_home(scene, target, np.full(6, 0.04), control_hz=50)
        assert result["success"] is expected
        if expected:
            assert np.max(np.abs(scene.arm.qpos() - target)) < 0.04
        else:
            assert np.max(np.abs(scene.arm.qpos() - target)) > 0.4
    finally:
        scene.close()


def test_toaster_slider_retains_legacy_joint_friction():
    from tasks.toaster_v2.environment import make_env

    env = make_env()
    try:
        model, data = env.model, env.data
        joint = model.joint("toaster_slider_joint")
        qadr, dadr = int(joint.qposadr[0]), int(joint.dofadr[0])
        np.testing.assert_allclose(model.dof_solref[dadr], [0.02, 1.0])
        np.testing.assert_allclose(model.dof_solimp[dadr], [0.9, 0.95, 0.001, 0.5, 2.0])
        start = float(data.qpos[qadr])
        for _ in range(10000):
            mujoco.mj_step(model, data)
        assert abs(float(data.qpos[qadr]) - start) < 0.0001
        # Applied force plus gravity exceeds the unchanged 0.8 N friction limit.
        data.qfrc_applied[dadr] = -0.8
        for _ in range(1000):
            mujoco.mj_step(model, data)
        assert float(data.qpos[qadr]) < start - 0.01
    finally:
        env.close()


def test_toaster_release_pairs_are_local_to_gripper_and_entire_top_cover():
    from tasks.assets.toaster.model import (
        TOASTER_RELEASE_ASSETS,
        TOASTER_RELEASE_ROBOT_GEOMS,
        toaster_static_collision_geom_names,
    )
    from tasks.toaster_v2.environment import make_env

    env = make_env()
    try:
        model = env.model
        targets = {
            name
            for asset_name in TOASTER_RELEASE_ASSETS
            for name in toaster_static_collision_geom_names(asset_name)
        }
        expected = {
            (robot, target)
            for robot in TOASTER_RELEASE_ROBOT_GEOMS
            for target in targets
        }
        actual = set()
        for pair in range(model.npair):
            names = {
                mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, int(model.pair_geom1[pair])
                ),
                mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, int(model.pair_geom2[pair])
                ),
            }
            robot = (names & set(TOASTER_RELEASE_ROBOT_GEOMS)).pop()
            target = (names & targets).pop()
            actual.add((robot, target))
            assert model.pair_dim[pair] == 3
            np.testing.assert_allclose(
                model.pair_friction[pair], [0.6, 0.6, 0.005, 0.0005, 0.0005]
            )
            np.testing.assert_allclose(model.pair_solref[pair], [0.01, 1.0])
            np.testing.assert_allclose(
                model.pair_solimp[pair], [0.9, 0.95, 0.001, 0.5, 2.0]
            )
        assert actual == expected

        # Grasp and mechanism contacts keep the legacy six-dimensional model.
        assert model.geom_condim[model.geom("fixed_jaw_mesh0").id] == 6
        assert model.geom_condim[model.geom("toaster_bread_left_collision").id] == 6
        assert model.geom_condim[model.geom("toaster_slider_handle_collision").id] == 6
        assert model.geom_condim[
            model.geom("toaster_bread_slot_guide_part_000_collision").id
        ] == 3
    finally:
        env.close()


def test_real_toaster_stall_state_releases_with_local_top_cover_pair():
    fixture = json.loads(TOASTER_FIXTURE.read_text(encoding="utf-8"))

    current = make_scene("2-1", fixture["layout"])
    try:
        assert current.model.opt.noslip_iterations == 5
        released = hold_snapshot(current.model, fixture, physics_steps=250)
        assert released["max_arm_motion_rad"] > fixture["acceptance"][
            "v5_min_arm_motion_rad"
        ]
        actual_contacts = {
            frozenset(contact["geoms"])
            for contact in released["initial_contacts"]
        }
        assert {
            frozenset(pair) for pair in fixture["expected_contacts"]
        }.issubset(actual_contacts)
        assert all(contact["dim"] == 3 for contact in released["initial_contacts"])
    finally:
        current.close()

    legacy = make_scene("2-1", fixture["layout"])
    try:
        legacy.model.pair_dim[:] = 6
        blocked = hold_snapshot(legacy.model, fixture, physics_steps=250)
        assert blocked["max_arm_motion_rad"] < fixture["acceptance"][
            "legacy_max_arm_motion_rad"
        ]
        assert all(contact["dim"] == 6 for contact in blocked["initial_contacts"])
    finally:
        legacy.close()
