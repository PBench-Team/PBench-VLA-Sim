from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tasks.assets.toaster.model import (
    BREAD_TILT_ANGLE_RAD,
    BUTTON_TRAVEL_M,
    COLLISION,
    MUJOCO_ARENA_MEMORY,
    ROCKER_RANGE_RAD,
    SLIDER_RANGE_M,
    SLIDER_RECESS_Z_M,
    TOASTER_STATIC_COLLISION_ASSETS,
    TOASTER_UPPER_ASSEMBLY_OFFSET_Z_M,
    TILTED_TOASTER_BREAD_Z_M,
    bread_box_collision_geom_names,
    scene_xml,
    toaster_slot_collision_geom_names,
    toaster_static_collision_geom_names,
)
from tasks.common.scene_base import (
    ROBOT_INITIAL_QPOS_RAD,
    ROBOT_JOINT_NAMES,
)
from tasks.toaster.environment import make_env
from tasks.toaster.instance import BREAD_FREE_JOINT_BY_ID, instance_for_task
from tasks.toaster.layout import scene_for_layout

ASSET_DIR = Path("tasks/assets/toaster")


def test_toaster_scene_reserves_contact_constraint_arena() -> None:
    assert MUJOCO_ARENA_MEMORY == "32M"
    assert '<size memory="32M"/>' in scene_xml("toaster_test", scene_for_layout(0))


def _joint_qpos(env, name: str) -> float:
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
    assert joint >= 0
    return float(env.data.qpos[env.model.jnt_qposadr[joint]])


def _geom_min_world_y(env, name: str) -> float:
    geom = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert geom >= 0
    return float(env.data.geom_xpos[geom, 1] - env.model.geom_size[geom, 1])


def test_toaster_asset_manifest_matches_imported_meshes() -> None:
    manifest = json.loads((ASSET_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["units"] == "meter"
    assert manifest["stl_format"] == "binary"
    assert len(manifest["files"]) == 15
    for entry in manifest["files"]:
        path = ASSET_DIR / "raw" / entry["file"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]

    collision_manifest = json.loads(
        (COLLISION / "manifest.json").read_text(encoding="utf-8")
    )
    collision_spec = ASSET_DIR / "collision_spec.json"
    assert collision_manifest["backend"] == "CoACD"
    assert collision_manifest["backend_version"] == "1.0.11"
    assert collision_manifest["spec_sha256"] == hashlib.sha256(
        collision_spec.read_bytes()
    ).hexdigest()
    for asset in collision_manifest["assets"]:
        source = ASSET_DIR / asset["source"]
        assert asset["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert asset["part_count"] == len(asset["parts"])
        assert all(
            region["false_positive_count"] == 0
            and region["false_negative_count"] == 0
            for region in asset["protected_regions"]
        )
        for part in asset["parts"]:
            path = COLLISION / part["file"]
            assert path.is_file()
            assert part["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_toaster_scene_compiles_with_operable_mechanisms() -> None:
    env = make_env()
    try:
        assert env.model.neq == 2
        assert np.isclose(_joint_qpos(env, "toaster_slider_joint"), 0.0)
        assert np.isclose(_joint_qpos(env, "toaster_left_button_joint"), 0.0)
        assert np.isclose(_joint_qpos(env, "toaster_right_button_joint"), 0.0)
        assert np.isclose(_joint_qpos(env, "toaster_interlock_rocker_joint"), 0.0)
        body_visual = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_body_visual"
        )
        base_visual = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_base_plate_visual"
        )
        body_mesh = env.model.geom_dataid[body_visual]
        base_mesh = env.model.geom_dataid[base_visual]
        assert np.isclose(
            env.model.geom_pos[body_visual, 2] - env.model.mesh_pos[body_mesh, 2],
            0.030,
        )
        assert np.isclose(
            env.model.geom_pos[base_visual, 2] - env.model.mesh_pos[base_mesh, 2],
            0.0,
        )
        for side in ("left", "right"):
            bread_joint = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                f"toaster_bread_{side}_free",
            )
            bread_z = env.data.qpos[env.model.jnt_qposadr[bread_joint] + 2]
            assert np.isclose(bread_z, TILTED_TOASTER_BREAD_Z_M)
            bread_qpos = env.data.qpos[
                env.model.jnt_qposadr[bread_joint]
                + 3 : env.model.jnt_qposadr[bread_joint]
                + 7
            ]
            assert np.isclose(bread_qpos[0], np.cos(BREAD_TILT_ANGLE_RAD / 2.0))
            assert np.isclose(bread_qpos[1], np.sin(BREAD_TILT_ANGLE_RAD / 2.0))
        # The black button starts pressed and flush with the y=-67.5 mm front
        # plane; the released white button protrudes 8 mm farther outward.
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            env.scene.toaster_center_xy_m[1] - 0.0675,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            env.scene.toaster_center_xy_m[1] - 0.0755,
        )
        white = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_left_button_collision"
        )
        black = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_right_button_collision"
        )
        assert np.isclose(
            env.data.geom_xpos[white, 0], env.scene.toaster_center_xy_m[0] + 0.036
        )
        assert np.isclose(
            env.data.geom_xpos[black, 0], env.scene.toaster_center_xy_m[0] - 0.036
        )

        slider = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_slider_joint"
        )
        rocker = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "toaster_interlock_rocker_joint",
        )
        assert np.allclose(env.model.jnt_range[slider], SLIDER_RANGE_M)
        assert np.allclose(env.model.jnt_range[rocker], ROCKER_RANGE_RAD)

        actual_robot_qpos = []
        for name in ROBOT_JOINT_NAMES:
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            actual_robot_qpos.append(env.data.qpos[env.model.jnt_qposadr[joint]])
        assert np.allclose(actual_robot_qpos, ROBOT_INITIAL_QPOS_RAD)
    finally:
        env.close()


def test_toaster_camera_mount_keeps_the_original_render_groups() -> None:
    env = make_env()
    try:
        mount = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "camera_mount")
        groups = sorted(
            int(env.model.geom_group[geom])
            for geom in range(env.model.ngeom)
            if int(env.model.geom_bodyid[geom]) == mount
        )
        assert groups == [2, 3, 3]
        for name in ("fixed_jaw_mesh0", "moving_jaw_mesh0", "moving_jaw_mesh1"):
            geom = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert int(env.model.geom_group[geom]) == 4
    finally:
        env.close()


def test_the_slider_travels_exactly_the_rail_recess_the_shoe_does_not_fill() -> None:
    """Both endpoints are hard stops in the printed rail, not chosen numbers."""

    env = make_env()
    try:
        joint = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_slider_joint"
        )
        address = int(env.model.jnt_qposadr[joint])
        geom = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_slider_shoe_visual"
        )
        mesh = int(env.model.geom_dataid[geom])
        start = int(env.model.mesh_vertadr[mesh])
        vertices = env.model.mesh_vert[start : start + int(env.model.mesh_vertnum[mesh])]

        def shoe_span_z() -> tuple[float, float]:
            mujoco.mj_forward(env.model, env.data)
            rotation = np.asarray(env.data.geom_xmat[geom]).reshape(3, 3)
            world = vertices @ rotation.T + env.data.geom_xpos[geom]
            return float(world[:, 2].min()), float(world[:, 2].max())

        # At home the shoe is against the top of the recess; at the down
        # endpoint it is against the bottom.  Nothing is left over at either end.
        env.data.qpos[address] = SLIDER_RANGE_M[1]
        assert shoe_span_z()[1] == pytest.approx(SLIDER_RECESS_Z_M[1], abs=1e-6)
        env.data.qpos[address] = SLIDER_RANGE_M[0]
        assert shoe_span_z()[0] == pytest.approx(SLIDER_RECESS_Z_M[0], abs=1e-6)
    finally:
        env.close()


def test_task_instance_is_reapplied_on_every_reset() -> None:
    instance = instance_for_task("task5")
    env = make_env(instance=instance)
    try:
        slider = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_slider_joint"
        )
        slider_qpos = env.model.jnt_qposadr[slider]
        assert np.isclose(env.data.qpos[slider_qpos], SLIDER_RANGE_M[0])
        env.data.qpos[slider_qpos] = SLIDER_RANGE_M[1]
        for joint_name in BREAD_FREE_JOINT_BY_ID.values():
            joint = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            env.data.qpos[env.model.jnt_qposadr[joint] :][:3] = 0.0
        env.reset()
        assert np.isclose(env.data.qpos[slider_qpos], SLIDER_RANGE_M[0])
        for bread, joint_name in BREAD_FREE_JOINT_BY_ID.items():
            joint = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            address = env.model.jnt_qposadr[joint]
            assert np.allclose(
                env.data.qpos[address : address + 7],
                (
                    *instance.bread_poses[bread].position_m,
                    *instance.bread_poses[bread].quaternion_wxyz,
                ),
            )
    finally:
        env.close()


def test_toaster_slots_have_semantic_sites_without_hidden_collision_proxies() -> None:
    env = make_env()
    try:
        for side in ("left", "right"):
            reference = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_SITE,
                f"toaster_bread_slot_{side}_reference",
            )
            assert reference >= 0
            for geom_name in (
                f"toaster_collision_bread_support_{side}",
                f"toaster_collision_bread_tilt_guide_{side}_x_minus",
                f"toaster_collision_bread_tilt_guide_{side}_x_plus",
            ):
                assert mujoco.mj_name2id(
                    env.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom_name,
                ) < 0
    finally:
        env.close()


def test_bread_containers_are_separate_and_rotated_counterclockwise_90_deg() -> None:
    env = make_env()
    try:
        centers = {
            "left": env.scene.bread_box_left_center_m,
            "right": env.scene.bread_box_right_center_m,
        }
        bodies = []
        for side, expected_center in centers.items():
            body = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"toaster_bread_box_{side}",
            )
            assert body >= 0
            assert env.model.body_jntnum[body] == 0
            assert np.allclose(env.data.xpos[body], expected_center)
            bodies.append(body)

            rotation = env.data.xmat[body].reshape(3, 3)
            slot_front = rotation @ np.array([0.0, -1.0, 0.0])
            assert np.dot(slot_front, np.array([1.0, 0.0, 0.0])) > 0.999

            collision_geoms = [
                mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in bread_box_collision_geom_names(side)
            ]
            assert all(geom >= 0 for geom in collision_geoms)
            assert all(
                int(env.model.geom_bodyid[geom]) == body for geom in collision_geoms
            )
            assert all(
                env.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                for geom in collision_geoms
            )

        assert bodies[0] != bodies[1]
        assert env.data.xpos[bodies[0], 1] < env.data.xpos[bodies[1], 1]
    finally:
        env.close()


def test_bread_container_collisions_are_generated_convex_meshes() -> None:
    env = make_env()
    try:
        manifest = json.loads((COLLISION / "manifest.json").read_text(encoding="utf-8"))
        counts = {asset["name"]: asset["part_count"] for asset in manifest["assets"]}
        for side, source in (
            ("left", "bread_box_part_1"),
            ("right", "bread_box_part_2"),
        ):
            names = bread_box_collision_geom_names(side)
            assert len(names) == counts[source]
            assert all(
                mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0
                for name in names
            )
            assert (
                mujoco.mj_name2id(
                    env.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    f"toaster_bread_box_{side}_floor_collision",
                )
                < 0
            )
    finally:
        env.close()


def test_static_toaster_collisions_are_generated_from_each_cad_mesh() -> None:
    env = make_env()
    try:
        toaster_body = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster"
        )
        assert toaster_body >= 0
        for asset_name in TOASTER_STATIC_COLLISION_ASSETS:
            names = toaster_static_collision_geom_names(asset_name)
            assert names
            expected_z = (
                0.0
                if asset_name == "base_plate"
                else TOASTER_UPPER_ASSEMBLY_OFFSET_Z_M
            )
            for name in names:
                geom = mujoco.mj_name2id(
                    env.model, mujoco.mjtObj.mjOBJ_GEOM, name
                )
                assert geom >= 0
                assert env.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                assert int(env.model.geom_bodyid[geom]) == toaster_body
                mesh = env.model.geom_dataid[geom]
                assert np.isclose(
                    env.model.geom_pos[geom, 2] - env.model.mesh_pos[mesh, 2],
                    expected_z,
                )

        for old_proxy in (
            "toaster_collision_left_side_front",
            "toaster_collision_right_side",
            "toaster_collision_top_front",
            "toaster_collision_top_back",
            "toaster_collision_top_left",
            "toaster_collision_top_right",
        ):
            assert (
                mujoco.mj_name2id(
                    env.model, mujoco.mjtObj.mjOBJ_GEOM, old_proxy
                )
                < 0
            )
    finally:
        env.close()


def test_bread_slot_side_contact_generates_a_blocking_normal_force() -> None:
    env = make_env()
    try:
        joint = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "toaster_bread_left_free",
        )
        address = env.model.jnt_qposadr[joint]
        toaster_x, toaster_y = env.scene.toaster_center_xy_m
        env.data.qpos[address : address + 7] = (
            toaster_x - 0.042,
            toaster_y,
            0.13069,
            1.0,
            0.0,
            0.0,
            0.0,
        )
        env.data.qvel[env.model.jnt_dofadr[joint] :][:6] = 0.0
        bread_geom = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "toaster_bread_left_collision",
        )
        slot_geoms = {
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in toaster_slot_collision_geom_names("left")
        }
        bread_body = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "toaster_bread_left",
        )
        mujoco.mj_forward(env.model, env.data)
        env.data.xfrc_applied[bread_body, 1] = 0.1
        force = np.zeros(6, dtype=float)
        normal_forces = []
        lateral_positions = []
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
            lateral_positions.append(float(env.data.qpos[address + 1]))
            for index, contact in enumerate(env.data.contact[: env.data.ncon]):
                if bread_geom not in (contact.geom1, contact.geom2) or not bool(
                    slot_geoms & {contact.geom1, contact.geom2}
                ):
                    continue
                mujoco.mj_contactForce(env.model, env.data, index, force)
                normal_forces.append(float(force[0]))

        assert normal_forces
        assert max(normal_forces) > 0.0
        assert max(lateral_positions) < toaster_y + 0.018
    finally:
        env.close()


def test_interlock_end_states_keep_buttons_opposed() -> None:
    env = make_env()
    try:
        initial_positions = {
            name: env.data.xpos[
                mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
            ].copy()
            for name in ("toaster_left_button", "toaster_right_button")
        }
        values = {
            "toaster_interlock_rocker_joint": ROCKER_RANGE_RAD[1],
            "toaster_left_button_joint": BUTTON_TRAVEL_M,
            "toaster_right_button_joint": BUTTON_TRAVEL_M,
        }
        for name, value in values.items():
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            env.data.qpos[env.model.jnt_qposadr[joint]] = value
        mujoco.mj_forward(env.model, env.data)

        assert np.isclose(
            _joint_qpos(env, "toaster_left_button_joint"), BUTTON_TRAVEL_M
        )
        assert np.isclose(
            _joint_qpos(env, "toaster_right_button_joint"), BUTTON_TRAVEL_M
        )
        left = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster_left_button"
        )
        right = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster_right_button"
        )
        assert env.data.xpos[left, 1] > initial_positions["toaster_left_button"][1]
        assert env.data.xpos[right, 1] < initial_positions["toaster_right_button"][1]
        assert np.max(np.abs(env.data.efc_pos[: env.model.neq])) < 1e-9
    finally:
        env.close()


def test_pressing_either_button_drives_the_rocker_and_opposite_button() -> None:
    env = make_env()
    try:
        front_plane_y = env.scene.toaster_center_xy_m[1] - 0.0675
        released_face_y = front_plane_y - BUTTON_TRAVEL_M
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            released_face_y,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            front_plane_y,
        )
        left = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_left_button_joint"
        )
        env.data.qfrc_applied[env.model.jnt_dofadr[left]] = 0.1
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)

        assert _joint_qpos(env, "toaster_left_button_joint") > 0.0075
        assert _joint_qpos(env, "toaster_right_button_joint") > 0.0075
        assert _joint_qpos(env, "toaster_interlock_rocker_joint") > 0.15
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            front_plane_y,
            atol=5e-4,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            released_face_y,
            atol=5e-4,
        )
        assert np.max(np.abs(env.data.efc_pos[: env.model.neq])) < 3e-5

        right = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_right_button_joint"
        )
        env.data.qfrc_applied[:] = 0.0
        env.data.qfrc_applied[env.model.jnt_dofadr[right]] = -0.1
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)

        assert abs(_joint_qpos(env, "toaster_left_button_joint")) < 1e-5
        assert abs(_joint_qpos(env, "toaster_right_button_joint")) < 1e-5
        assert _joint_qpos(env, "toaster_interlock_rocker_joint") < 0.001
        assert np.isclose(
            _geom_min_world_y(env, "toaster_left_button_collision"),
            released_face_y,
            atol=5e-5,
        )
        assert np.isclose(
            _geom_min_world_y(env, "toaster_right_button_collision"),
            front_plane_y,
            atol=5e-5,
        )
    finally:
        env.close()


def test_toaster_initial_assembly_remains_finite_while_settling() -> None:
    env = make_env()
    try:
        initial_bread_qpos = {
            name: env.data.qpos[
                env.model.jnt_qposadr[
                    mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                ] : env.model.jnt_qposadr[
                    mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                ]
                + 7
            ].copy()
            for name in ("toaster_bread_left_free", "toaster_bread_right_free")
        }
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        assert np.all(np.isfinite(env.data.qpos))
        assert np.all(np.isfinite(env.data.qvel))
        assert SLIDER_RANGE_M[0] - 1e-6 <= _joint_qpos(
            env, "toaster_slider_joint"
        ) <= SLIDER_RANGE_M[1] + 1e-6
        for name, initial in initial_bread_qpos.items():
            joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos = env.data.qpos[
                env.model.jnt_qposadr[joint] : env.model.jnt_qposadr[joint] + 7
            ]
            assert np.linalg.norm(qpos[:3] - initial[:3]) <= 0.002
            quaternion_dot = abs(float(np.dot(qpos[3:], initial[3:])))
            angular_drift = 2.0 * np.arccos(np.clip(quaternion_dot, -1.0, 1.0))
            assert angular_drift <= np.deg2rad(2.0)
    finally:
        env.close()


def test_slider_can_be_pushed_through_its_full_vertical_travel() -> None:
    env = make_env()
    try:
        handle = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "toaster_slider_handle_collision",
        )
        assert np.allclose(
            [
                env.model.geom_pos[handle, 0] - env.model.geom_size[handle, 0],
                env.model.geom_pos[handle, 0] + env.model.geom_size[handle, 0],
            ],
            [-0.123, -0.087],
        )
        joint = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_slider_joint"
        )
        qpos_address = env.model.jnt_qposadr[joint]
        dof_address = env.model.jnt_dofadr[joint]

        env.data.qfrc_applied[dof_address] = -2.0
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)
        assert np.isclose(env.data.qpos[qpos_address], SLIDER_RANGE_M[0], atol=5e-5)

        env.data.qfrc_applied[dof_address] = 0.0
        held_down = float(env.data.qpos[qpos_address])
        for _ in range(250):
            mujoco.mj_step(env.model, env.data)
        assert np.isclose(env.data.qpos[qpos_address], held_down, atol=1e-4)

        env.data.qfrc_applied[dof_address] = 2.0
        for _ in range(500):
            mujoco.mj_step(env.model, env.data)
        assert np.isclose(env.data.qpos[qpos_address], SLIDER_RANGE_M[1], atol=5e-5)
    finally:
        env.close()


def test_bread_is_a_dynamic_graspable_body_and_toaster_stays_fixed() -> None:
    env = make_env()
    try:
        toaster = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "toaster"
        )
        toaster_position = env.data.xpos[toaster].copy()
        assert env.model.body_jntnum[toaster] == 0
        assert env.model.body_mocapid[toaster] == -1

        bread_joint = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_JOINT, "toaster_bread_left_free"
        )
        assert env.model.jnt_type[bread_joint] == mujoco.mjtJoint.mjJNT_FREE
        bread_body = env.model.jnt_bodyid[bread_joint]
        assert env.model.body_mass[bread_body] > 0.0
        bread_geom = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, "toaster_bread_left_collision"
        )
        assert env.model.geom_contype[bread_geom] != 0
        assert env.model.geom_conaffinity[bread_geom] != 0

        qpos_address = env.model.jnt_qposadr[bread_joint]
        dof_address = env.model.jnt_dofadr[bread_joint]
        start = env.data.qpos[qpos_address : qpos_address + 3].copy()
        env.data.qfrc_applied[dof_address + 2] = 0.5
        for _ in range(100):
            mujoco.mj_step(env.model, env.data)
        lifted = env.data.qpos[qpos_address : qpos_address + 3].copy()

        assert lifted[2] > start[2] + 0.010
        assert np.allclose(env.data.xpos[toaster], toaster_position, atol=1e-12)
    finally:
        env.close()
