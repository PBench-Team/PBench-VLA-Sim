from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from tasks.assets.microwave.model import (
    ASSEMBLY_ORIGIN_M,
    COLLISION,
    COLLISION_PARTS,
    DRAWER_RANGE_M,
    LEVER_PIVOT_M,
    LEVER_RANGE_RAD,
    RIGHT_DOOR_PIVOT_M,
    RIGHT_DOOR_RANGE_RAD,
    MicrowavePose,
    collision_geom_names,
    compile_model,
)
from tasks.common.scene_base import reset_task_data

ASSET_DIR = Path("tasks/assets/microwave")


def test_microwave_manifest_matches_imported_meshes() -> None:
    manifest = json.loads((ASSET_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["units"] == "meter"
    assert manifest["stl_format"] == "binary"
    assert len(manifest["files"]) == 9
    assert sum(entry["triangles"] for entry in manifest["files"]) == 10846

    for entry in manifest["files"]:
        path = ASSET_DIR / "raw" / entry["file"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]


def test_microwave_collision_manifest_matches_generated_assets() -> None:
    spec = ASSET_DIR / "collision_spec.json"
    manifest = json.loads((COLLISION / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["backend"] == "CoACD"
    assert manifest["backend_version"] == "1.0.11"
    assert manifest["spec_sha256"] == hashlib.sha256(spec.read_bytes()).hexdigest()
    assert {entry["name"] for entry in manifest["assets"]} == set(COLLISION_PARTS)

    for asset in manifest["assets"]:
        source = ASSET_DIR / asset["source"]
        assert asset["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert asset["part_count"] == len(asset["parts"])
        assert all(
            region["false_positive_count"] == 0 and region["false_negative_count"] == 0
            for region in asset["protected_regions"]
        )
        for part in asset["parts"]:
            path = COLLISION / part["file"]
            assert path.is_file()
            assert part["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def _joint_qpos(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return float(data.qpos[model.jnt_qposadr[joint]])


def _microwave_self_contacts(
    model: mujoco.MjModel, data: mujoco.MjData
) -> list[tuple[str, str, float]]:
    contacts = []
    for contact in data.contact[: data.ncon]:
        first = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or ""
        second = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or ""
        if first.startswith("microwave_") and second.startswith("microwave_"):
            contacts.append((first, second, float(contact.dist)))
    return contacts


def test_microwave_scene_compiles_with_articulated_collision_groups() -> None:
    pose = MicrowavePose(
        drawer_extension_m=0.075,
        right_door_angle_rad=np.deg2rad(90.0),
        lever_angle_rad=np.deg2rad(-88.0),
    )
    model = compile_model(pose=pose)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    drawer = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "microwave_drawer")
    door = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "microwave_right_door")
    lever = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "microwave_lever")
    assert np.allclose(model.body_pos[drawer], (0.0, 0.0, 0.0))
    assert np.allclose(
        model.body_pos[door], np.subtract(RIGHT_DOOR_PIVOT_M, ASSEMBLY_ORIGIN_M)
    )
    assert np.allclose(
        model.body_pos[lever], np.subtract(LEVER_PIVOT_M, ASSEMBLY_ORIGIN_M)
    )
    assert np.isclose(
        _joint_qpos(model, data, "microwave_drawer_joint"),
        pose.drawer_extension_m,
    )
    assert np.isclose(
        _joint_qpos(model, data, "microwave_right_door_joint"),
        pose.right_door_angle_rad,
    )
    assert np.isclose(
        _joint_qpos(model, data, "microwave_lever_joint"), pose.lever_angle_rad
    )
    assert not _microwave_self_contacts(model, data)

    expected_ranges = {
        "microwave_drawer_joint": DRAWER_RANGE_M,
        "microwave_right_door_joint": RIGHT_DOOR_RANGE_RAD,
        "microwave_lever_joint": LEVER_RANGE_RAD,
    }
    for name, expected in expected_ranges.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert np.allclose(model.jnt_range[joint], expected)
        assert model.body_mass[model.jnt_bodyid[joint]] > 0.0

    for entry in json.loads((ASSET_DIR / "manifest.json").read_text(encoding="utf-8"))[
        "files"
    ]:
        name = Path(entry["file"]).stem
        geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"microwave_{name}_visual"
        )
        assert geom >= 0
        assert model.geom_contype[geom] == 0
        assert model.geom_conaffinity[geom] == 0

    for asset_name in COLLISION_PARTS:
        for name in collision_geom_names(asset_name):
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert geom >= 0
            assert model.geom_contype[geom] == 1
            assert model.geom_conaffinity[geom] == 1

    for name in (
        "microwave_drawer_handle_site",
        "microwave_drawer_hook_site",
        "microwave_drawer_inner_handle_site",
        "microwave_door_handle_site",
        "microwave_door_handle_slot_site",
        "microwave_door_handle_upper_hook_site",
        "microwave_door_upper_left_frame_site",
        "microwave_door_upper_site",
        "microwave_lever_grasp_site",
    ):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) >= 0

    assert (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "microwave_drawer_inner_handle_collision",
        )
        >= 0
    )


def test_microwave_default_pose_centers_lever_grasp() -> None:
    model = compile_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    site = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "microwave_lever_grasp_site"
    )
    assert np.isclose(data.site_xpos[site, 0], 0.0, atol=1e-6)


def test_door_upper_left_frame_site_uses_white_door_top_edge() -> None:
    model = compile_model()
    site = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "microwave_door_upper_left_frame_site",
    )
    assembly_position = model.site_pos[site] + np.array(RIGHT_DOOR_PIVOT_M)

    assert np.isclose(assembly_position[2], 0.1445)
    assert assembly_position[1] > -0.002
    assert assembly_position[0] < 0.110


def test_closed_door_blocks_drawer_and_open_door_clears_full_range() -> None:
    model = compile_model()
    data = mujoco.MjData(model)
    drawer = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_drawer_joint"
    )
    door = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_right_door_joint"
    )

    data.qpos[model.jnt_qposadr[drawer]] = DRAWER_RANGE_M[1]
    data.qpos[model.jnt_qposadr[door]] = RIGHT_DOOR_RANGE_RAD[0]
    mujoco.mj_forward(model, data)
    assert _microwave_self_contacts(model, data)

    data.qpos[model.jnt_qposadr[door]] = np.deg2rad(90.0)
    mujoco.mj_forward(model, data)
    assert not _microwave_self_contacts(model, data)


def test_microwave_home_state_remains_finite_while_settling() -> None:
    model = compile_model()
    data = mujoco.MjData(model)
    reset_task_data(model, data)
    for _ in range(2_000):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert not _microwave_self_contacts(model, data)
    assert abs(_joint_qpos(model, data, "microwave_drawer_joint")) < 1e-6
    assert abs(_joint_qpos(model, data, "microwave_right_door_joint")) < 1e-6
    assert abs(_joint_qpos(model, data, "microwave_lever_joint")) < 1e-6
