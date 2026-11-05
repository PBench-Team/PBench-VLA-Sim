from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from tasks.common.robot_asset import SO101_MODEL_DIR, SO101_MODEL_XML

UPSTREAM_COMMIT = "4c358ef9d9d7f32ca58b40b490884a0c1726a440"
FIXED_FINGER_GEOMS = {
    "fixed_jaw_box1",
    "fixed_jaw_box2",
    "fixed_jaw_box3",
    "fixed_jaw_box4",
    "fixed_jaw_box5",
    "fixed_jaw_box6",
    "fixed_jaw_box7",
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
    "fixed_jaw_mesh0",
}
MOVING_FINGER_GEOMS = {
    "moving_jaw_box1",
    "moving_jaw_box2",
    "moving_jaw_box3",
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
    "moving_jaw_mesh0",
    "moving_jaw_mesh1",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SO101_MODEL_XML))


def _id(model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str) -> int:
    identifier = mujoco.mj_name2id(model, object_type, name)
    assert identifier >= 0, name
    return identifier


def test_asset_manifest_covers_every_vendored_file() -> None:
    manifest_path = SO101_MODEL_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {entry["file"]: entry["sha256"] for entry in manifest["files"]}
    actual = {
        path.relative_to(SO101_MODEL_DIR).as_posix()
        for path in SO101_MODEL_DIR.rglob("*")
        if path.is_file() and path != manifest_path
    }
    assert set(entries) == actual
    assert len(entries) == 26
    assert not list(SO101_MODEL_DIR.rglob("tmp*.xml"))
    for relative, expected in entries.items():
        assert _sha256(SO101_MODEL_DIR / relative) == expected
    assert manifest["source"] == {
        "repository": "https://github.com/google-deepmind/mujoco_menagerie.git",
        "commit": UPSTREAM_COMMIT,
        "model": "robotstudio_so101",
    }


def test_stack_lock_pins_the_asset_manifest() -> None:
    root = Path(__file__).resolve().parents[1]
    lock = yaml.safe_load((root / "stack.lock.yaml").read_text(encoding="utf-8"))
    assert lock["schema"] == "so101_stack_lock_v5"
    simulation = lock["simulation"]
    assert simulation["engine"] == simulation["python_package"] == "mujoco"
    assert simulation["version"] == "3.5.0"
    assert simulation["robot_model"]["upstream_commit"] == UPSTREAM_COMMIT
    assert simulation["robot_model"]["manifest_sha256"] == _sha256(
        SO101_MODEL_DIR / "manifest.json"
    )


def test_robot_model_keeps_physics_camera_tcp_and_material_contracts() -> None:
    model = _model()
    # STS3215-C018 at 12 V; the gripper runs at half torque (Max_Torque_Limit 500).
    stall = np.full(model.nu, 2.94)
    stall[_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")] = 1.47
    np.testing.assert_allclose(model.actuator_forcerange, np.c_[-stall, stall])
    # The elbow is softer (real gravity sag); see PROVENANCE.md.
    elbow = _id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "elbow_flex")
    kp, kv, friction = np.full(model.nu, 19.0), np.full(model.nu, 0.7), np.full(model.nu, 0.14)
    kp[elbow], kv[elbow], friction[elbow] = 14.0, 0.3, 0.23
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], kp)
    np.testing.assert_allclose(model.actuator_biasprm[:, 1:3], np.c_[-kp, -kv])
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    np.testing.assert_allclose(model.dof_frictionloss[dofs], friction)
    np.testing.assert_allclose(model.dof_damping[dofs], 0.6)
    # Printed-part hard stops (deg); wrist_roll has none.
    stops = {"shoulder_pan": (-116.0, 123.5), "shoulder_lift": (-109.0, 104.5),
             "elbow_flex": (-104.5, 90.5), "wrist_flex": (-106.5, 104.0), "gripper": (-12.0, 119.5)}
    for name, stop in stops.items():
        joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        np.testing.assert_allclose(np.degrees(model.jnt_range[joint]), stop, atol=1e-4)

    camera = _id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    np.testing.assert_allclose(model.cam_pos[camera], [0.0, 0.055, -0.045])
    assert model.cam_fovy[camera] == 48.5
    camera_mount = _id(model, mujoco.mjtObj.mjOBJ_BODY, "camera_mount")
    assert model.body_mass[camera_mount] == 0.012

    tcp = _id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    np.testing.assert_allclose(model.site_pos[tcp], [0.012, -0.000218, -0.098127])
    np.testing.assert_allclose(model.site_quat[tcp], [0.0, 0.0, 1.0, 0.0])

    white_materials = (
        "base_motor_holder_so101_v1_material",
        "base_so101_v2_material",
        "waveshare_mounting_plate_so101_v2_material",
        "motor_holder_so101_base_v1_material",
        "rotation_pitch_so101_v1_material",
        "upper_arm_so101_v1_material",
        "under_arm_so101_v1_material",
        "motor_holder_so101_wrist_v1_material",
        "wrist_roll_pitch_so101_v2_material",
        "wrist_roll_follower_so101_v1_material",
        "moving_jaw_so101_v1_material",
    )
    for name in white_materials:
        material = _id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
        np.testing.assert_allclose(model.mat_rgba[material], [0.92, 0.92, 0.92, 1])
    for name in ("sts3215_03a_v1_material", "sts3215_03a_no_horn_v1_material"):
        material = _id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
        np.testing.assert_allclose(model.mat_rgba[material], [0.1, 0.1, 0.1, 1])


def test_gripper_collision_contract_is_11_fixed_plus_8_moving() -> None:
    model = _model()
    expected = FIXED_FINGER_GEOMS | MOVING_FINGER_GEOMS
    geom_ids = {
        name: _id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in expected
    }
    assert len(FIXED_FINGER_GEOMS) == 11
    assert len(MOVING_FINGER_GEOMS) == 8
    for geom_id in geom_ids.values():
        assert model.geom_contype[geom_id] != 0
        assert model.geom_condim[geom_id] == 6
        assert model.geom_priority[geom_id] == 1
        np.testing.assert_allclose(model.geom_friction[geom_id], [1.0, 0.005, 0.0005])
        np.testing.assert_allclose(model.geom_solref[geom_id], [0.01, 1.0])

    fixed_types = [int(model.geom_type[geom_ids[name]]) for name in FIXED_FINGER_GEOMS]
    moving_types = [int(model.geom_type[geom_ids[name]]) for name in MOVING_FINGER_GEOMS]
    assert fixed_types.count(mujoco.mjtGeom.mjGEOM_BOX) == 6
    assert fixed_types.count(mujoco.mjtGeom.mjGEOM_SPHERE) == 3
    assert fixed_types.count(mujoco.mjtGeom.mjGEOM_CAPSULE) == 1
    assert fixed_types.count(mujoco.mjtGeom.mjGEOM_MESH) == 1
    assert moving_types.count(mujoco.mjtGeom.mjGEOM_BOX) == 3
    assert moving_types.count(mujoco.mjtGeom.mjGEOM_SPHERE) == 3
    assert moving_types.count(mujoco.mjtGeom.mjGEOM_MESH) == 2
