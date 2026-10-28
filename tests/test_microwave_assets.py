from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tasks.assets.microwave.model import (
    ASSEMBLY_BOUNDS_M,
    COLLISION,
    COLLISION_PARTS,
    DOOR_PIVOT_M,
    DOOR_RANGE_RAD,
    DRAWER_RANGE_M,
    LEVER_PIVOT_M,
    LEVER_RANGE_RAD,
    LEVER_VERTICAL_RAD,
    MICROWAVE_RELEASE_ASSETS,
    MICROWAVE_RELEASE_ROBOT_GEOMS,
    MICROWAVE_ROOT_POSITION_M,
    MicrowavePose,
    collision_geom_names,
    compile_model,
    set_initial_joint_positions,
)
from tasks.microwave.environment import make_env
from tasks.microwave.probe import ProbeRecorder

ASSET_DIR = Path("tasks/assets/microwave")


def test_microwave_manifest_matches_latest_step_and_tiramisu_meshes() -> None:
    manifest = json.loads((ASSET_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["asset_id"] == "microwave_assembly_20260823"
    assert manifest["source"]["assembly_sha256"] == (
        "d130f88858ca1f00ad33ceffa365683a08f3afa2409fdd888b543e68b14fa649"
    )
    assert manifest["tiramisu"]["source_sha256"] == (
        "4971aa5dcb9c361ea1d0710f4d652b009c9be20a1cbe55cccc1db9bf943b1e05f"
    )
    assert manifest["units"] == "meter"
    assert manifest["stl_format"] == "binary"
    assert manifest["palette"]["green_10501"] == "#00AE42"
    assert len(manifest["files"]) == 10
    assert sum(entry["triangles"] for entry in manifest["files"]) == 67724

    for entry in manifest["files"]:
        path = ASSET_DIR / "raw" / entry["file"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]

    expected_rgba = {
        "back.stl": [0.0, 0.0, 0.0, 1.0],
        "drawer.stl": [1.0, 0.415686275, 0.074509804, 1.0],
        "body.stl": [0.0, 0.682352941, 0.258823529, 1.0],
        "left.stl": [0.0, 0.682352941, 0.258823529, 1.0],
        "limit_block.stl": [0.0, 0.525490196, 0.839215686, 1.0],
        "knob_bg.stl": [0.0, 0.0, 0.0, 1.0],
        "door.stl": [0.756862745, 0.180392157, 0.121568627, 1.0],
        "top.stl": [0.0, 0.682352941, 0.258823529, 1.0],
        "lever_knob.stl": [0.956862745, 0.933333333, 0.164705882, 1.0],
        "tiramisu.stl": [0.956862745, 0.933333333, 0.164705882, 1.0],
    }
    assert {entry["file"]: entry["rgba"] for entry in manifest["files"]} == (
        expected_rgba
    )


def test_microwave_collision_manifest_matches_generated_assets() -> None:
    spec = ASSET_DIR / "collision_spec.json"
    manifest = json.loads((COLLISION / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["backend"] == "CoACD"
    assert manifest["backend_version"] == "1.0.11"
    assert manifest["spec_sha256"] == hashlib.sha256(spec.read_bytes()).hexdigest()
    assert {entry["name"] for entry in manifest["assets"]} == set(COLLISION_PARTS)
    assert sum(entry["part_count"] for entry in manifest["assets"]) == 533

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


def test_microwave_scene_compiles_with_latest_articulation_and_tiramisu() -> None:
    assert np.isclose(DOOR_RANGE_RAD[1], np.deg2rad(150.0))
    pose = MicrowavePose(
        drawer_extension_m=0.075,
        door_angle_rad=np.deg2rad(90.0),
        lever_angle_rad=LEVER_RANGE_RAD[0],
    )
    model = compile_model(pose=pose)
    data = mujoco.MjData(model)
    set_initial_joint_positions(model, data, pose)

    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "microwave")
    drawer = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "microwave_drawer")
    door = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "microwave_right_door")
    lever = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "microwave_lever")
    assert np.allclose(model.body_pos[root], MICROWAVE_ROOT_POSITION_M)
    assert np.allclose(model.body_pos[drawer], (0.0, 0.0, 0.0))
    assert np.allclose(model.body_pos[door], DOOR_PIVOT_M)
    assert np.allclose(model.body_pos[lever], LEVER_PIVOT_M)
    assert np.isclose(
        _joint_qpos(model, data, "microwave_drawer_joint"),
        pose.drawer_extension_m,
    )
    assert np.isclose(
        _joint_qpos(model, data, "microwave_right_door_joint"),
        pose.door_angle_rad,
    )
    assert np.isclose(
        _joint_qpos(model, data, "microwave_lever_joint"), pose.lever_angle_rad
    )
    assert not _microwave_self_contacts(model, data)

    expected_ranges = {
        "microwave_drawer_joint": DRAWER_RANGE_M,
        "microwave_right_door_joint": DOOR_RANGE_RAD,
        "microwave_lever_joint": LEVER_RANGE_RAD,
    }
    for name, expected in expected_ranges.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert np.allclose(model.jnt_range[joint], expected)
        assert model.body_mass[model.jnt_bodyid[joint]] > 0.0

    drawer = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_drawer_joint"
    )
    lever = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_lever_joint")
    door = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_right_door_joint")
    assert model.dof_frictionloss[model.jnt_dofadr[drawer]] == pytest.approx(0.20)
    assert model.dof_frictionloss[model.jnt_dofadr[lever]] == pytest.approx(0.02)
    assert model.dof_damping[model.jnt_dofadr[lever]] == pytest.approx(0.064)
    assert model.dof_damping[model.jnt_dofadr[door]] == pytest.approx(0.02)

    for entry in json.loads((ASSET_DIR / "manifest.json").read_text(encoding="utf-8"))[
        "files"
    ]:
        name = Path(entry["file"]).stem
        geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"microwave_{name}_visual"
        )
        if name == "tiramisu":
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tiramisu_visual")
        assert geom >= 0
        assert model.geom_contype[geom] == 0
        assert model.geom_conaffinity[geom] == 0

    for asset_name in COLLISION_PARTS:
        for name in collision_geom_names(asset_name):
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert geom >= 0
            assert model.geom_contype[geom] == 1
            assert model.geom_conaffinity[geom] == 1

    tiramisu = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tiramisu_collision")
    assert model.geom_type[tiramisu] == mujoco.mjtGeom.mjGEOM_BOX
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tiramisu_free") >= 0


def test_microwave_release_pairs_are_local_to_robot_top_and_door() -> None:
    model = compile_model()
    target_names = {
        name
        for asset_name in MICROWAVE_RELEASE_ASSETS
        for name in collision_geom_names(asset_name)
    }
    assert model.npair == len(MICROWAVE_RELEASE_ROBOT_GEOMS) * len(target_names)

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
        robot = (names & set(MICROWAVE_RELEASE_ROBOT_GEOMS)).pop()
        target = (names & target_names).pop()
        actual.add((robot, target))
        assert model.pair_dim[pair] == 3
        np.testing.assert_allclose(
            model.pair_friction[pair], [0.6, 0.6, 0.005, 0.0005, 0.0005]
        )
        np.testing.assert_allclose(model.pair_solref[pair], [0.005, 1.0])
        np.testing.assert_allclose(
            model.pair_solimp[pair], [0.9, 0.95, 0.001, 0.5, 2.0]
        )
    assert actual == {
        (robot, target)
        for robot in MICROWAVE_RELEASE_ROBOT_GEOMS
        for target in target_names
    }

    # Geom defaults and contacts outside the top/door rule stay six-dimensional.
    assert model.geom_condim[model.geom("fixed_jaw_mesh0").id] == 6
    assert model.geom_condim[model.geom("tiramisu_collision").id] == 6
    assert model.geom_condim[model.geom("microwave_drawer_part_000_collision").id] == 6
    assert (
        model.geom_condim[model.geom("microwave_lever_knob_part_000_collision").id] == 6
    )


def test_task_scene_can_omit_tiramisu_and_probe_handles_missing_geom() -> None:
    model = compile_model(include_tiramisu=False)

    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tiramisu") == -1
    assert (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tiramisu_collision") == -1
    )
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tiramisu_free") == -1

    recorder = ProbeRecorder(model, None)
    assert recorder.tiramisu_geom is None
    recorder.close()


def test_fixed_layout_places_knob_center_on_world_x_zero_at_rear_right() -> None:
    model = compile_model()
    data = mujoco.MjData(model)
    set_initial_joint_positions(model, data, MicrowavePose())

    lever_joint = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_lever_joint"
    )
    assert np.isclose(data.xanchor[lever_joint, 0], -0.010, atol=1e-9)

    low = np.asarray(ASSEMBLY_BOUNDS_M[0]) + MICROWAVE_ROOT_POSITION_M
    high = np.asarray(ASSEMBLY_BOUNDS_M[1]) + MICROWAVE_ROOT_POSITION_M
    assert low[0] >= -0.225 and high[0] <= 0.225
    assert low[1] >= 0.0 and high[1] <= 0.450
    assert np.isclose(0.450 - high[1], 0.016, atol=1e-9)
    assert np.isclose(low[2], 0.0, atol=1e-8)
    assert low[1] > 0.18


def test_lever_is_symmetric_and_never_more_than_45_degrees_from_positive_z() -> None:
    model = compile_model()
    data = mujoco.MjData(model)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "microwave_lever_joint")
    site = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "microwave_lever_upper_site"
    )
    address = model.jnt_qposadr[joint]

    samples = (
        (LEVER_RANGE_RAD[0], -1.0, 45.0),
        (LEVER_VERTICAL_RAD, 0.0, 0.0),
        (LEVER_RANGE_RAD[1], 1.0, 45.0),
    )
    for angle, expected_x_sign, expected_z_angle_deg in samples:
        data.qpos[address] = angle
        mujoco.mj_forward(model, data)
        upper = data.site_xpos[site] - data.xanchor[joint]
        projected = upper[[0, 2]] / np.linalg.norm(upper[[0, 2]])
        z_angle_deg = np.degrees(np.arccos(np.clip(projected[1], -1.0, 1.0)))
        assert np.isclose(z_angle_deg, expected_z_angle_deg, atol=1e-6)
        if expected_x_sign == 0.0:
            assert np.isclose(projected[0], 0.0, atol=1e-9)
        else:
            assert np.sign(projected[0]) == expected_x_sign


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
    data.qpos[model.jnt_qposadr[door]] = DOOR_RANGE_RAD[0]
    mujoco.mj_forward(model, data)
    assert _microwave_self_contacts(model, data)

    data.qpos[model.jnt_qposadr[door]] = np.deg2rad(90.0)
    mujoco.mj_forward(model, data)
    assert not _microwave_self_contacts(model, data)


def test_microwave_default_layout_remains_finite_while_settling() -> None:
    env = make_env()
    try:
        for _ in range(2_000):
            mujoco.mj_step(env.model, env.data)
        assert np.all(np.isfinite(env.data.qpos))
        assert np.all(np.isfinite(env.data.qvel))
        assert not _microwave_self_contacts(env.model, env.data)
        assert abs(_joint_qpos(env.model, env.data, "microwave_drawer_joint")) < 1e-6
        assert (
            abs(_joint_qpos(env.model, env.data, "microwave_right_door_joint")) < 1e-6
        )
        assert np.isclose(
            _joint_qpos(env.model, env.data, "microwave_lever_joint"),
            LEVER_VERTICAL_RAD,
            atol=1e-5,
        )
    finally:
        env.close()
