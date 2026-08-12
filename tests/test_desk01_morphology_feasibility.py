from __future__ import annotations

import hashlib
import json

import mujoco
import numpy as np
import pytest
from so101_nexus_core import get_so101_menagerie_model_path

from tasks.assets.desk import model as desk_model
from tasks.common.arm import JOINTS
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01.morphology_feasibility import (
    MODELING_MODE,
    VARIANTS,
    _build_parser,
    _record_failure,
    _require_model_identity,
    _require_variant_visual_evidence,
    _require_visual_review,
    approve_visual_review,
    generate_variant_model,
    init_experiment,
    use_desk_robot_xml,
)


@pytest.fixture(scope="module")
def generated_models(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("so101_morphology_models")
    generated = {}
    for variant in VARIANTS:
        output = root / variant.variant_id
        manifest = generate_variant_model(variant, output)
        generated[variant.variant_id] = {
            "variant": variant,
            "manifest": manifest,
            "xml": output / "so101.xml",
        }
    return generated


def _named_ids(model: mujoco.MjModel, obj: mujoco.mjtObj, names: tuple[str, ...]):
    ids = [mujoco.mj_name2id(model, obj, name) for name in names]
    assert all(identifier >= 0 for identifier in ids)
    return np.asarray(ids, dtype=int)


def test_variant_catalog_matches_locked_design():
    actual = [
        (
            variant.variant_id,
            variant.link_scale,
            variant.wrist_offset_local_x_m,
            variant.joint_range_scale,
            variant.role,
        )
        for variant in VARIANTS
    ]
    assert actual == [
        ("so101_ref", 1.00, 0.000, 1.000, "reference"),
        ("link_short", 0.90, 0.000, 1.000, "ofat_train"),
        ("link_long", 1.10, 0.000, 1.000, "ofat_train"),
        ("wrist_left", 1.00, -0.010, 1.000, "ofat_train"),
        ("wrist_right", 1.00, 0.010, 1.000, "ofat_train"),
        ("range_narrow", 1.00, 0.000, 0.850, "ofat_train"),
        ("range_wide", 1.00, 0.000, 1.150, "ofat_train"),
        ("combo_interp", 1.03, 0.003, 0.955, "heldout_interp"),
        ("combo_extra", 1.15, 0.015, 0.800, "heldout_extra"),
    ]
    assert len({variant.variant_id for variant in VARIANTS}) == 9
    assert all(variant.to_dict()["modeling_mode"] == MODELING_MODE for variant in VARIANTS)

    interpolation = next(item for item in VARIANTS if item.variant_id == "combo_interp")
    normalized_l1 = (
        abs((interpolation.link_scale - 1.0) / 0.10)
        + abs(interpolation.wrist_offset_local_x_m / 0.010)
        + abs((interpolation.joint_range_scale - 1.0) / 0.15)
    )
    assert normalized_l1 < 1.0
    extrapolation = next(item for item in VARIANTS if item.variant_id == "combo_extra")
    assert extrapolation.link_scale > 1.10
    assert extrapolation.wrist_offset_local_x_m > 0.010
    assert extrapolation.joint_range_scale < 0.850


@pytest.mark.parametrize("variant_id", [variant.variant_id for variant in VARIANTS])
def test_generated_variants_compile_and_match_parameters(generated_models, variant_id):
    generated = generated_models[variant_id]
    variant = generated["variant"]
    manifest = generated["manifest"]
    model = mujoco.MjModel.from_xml_path(str(generated["xml"]))
    assert (model.nq, model.nv, model.nu) == (6, 6, 6)
    assert manifest["compiled_inspection"]["passed"]
    assert manifest["wrist_offset_frame"] == "wrist_parent_local_x"
    assert manifest["physics_fidelity"]["publication_ready"] is False
    assert manifest["compiled_inspection"][
        "mass_inertia_gains_force_limits_unchanged"
    ]

    joint_ids = _named_ids(model, mujoco.mjtObj.mjOBJ_JOINT, JOINTS)
    actuator_ids = _named_ids(model, mujoco.mjtObj.mjOBJ_ACTUATOR, JOINTS)
    assert np.all(ROBOT_INITIAL_QPOS_RAD >= model.jnt_range[joint_ids, 0])
    assert np.all(ROBOT_INITIAL_QPOS_RAD <= model.jnt_range[joint_ids, 1])
    assert np.all(ROBOT_INITIAL_QPOS_RAD >= model.actuator_ctrlrange[actuator_ids, 0])
    assert np.all(ROBOT_INITIAL_QPOS_RAD <= model.actuator_ctrlrange[actuator_ids, 1])

    source = mujoco.MjModel.from_xml_path(str(get_so101_menagerie_model_path()))
    source_joint_ids = _named_ids(source, mujoco.mjtObj.mjOBJ_JOINT, JOINTS)
    source_actuator_ids = _named_ids(source, mujoco.mjtObj.mjOBJ_ACTUATOR, JOINTS)
    for body_name in ("lower_arm", "wrist"):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        source_body = mujoco.mj_name2id(
            source, mujoco.mjtObj.mjOBJ_BODY, body_name
        )
        assert np.allclose(
            model.body_pos[body],
            source.body_pos[source_body] * variant.link_scale,
            atol=1e-6,
        )
    gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    source_gripper = mujoco.mj_name2id(
        source, mujoco.mjtObj.mjOBJ_BODY, "gripper"
    )
    assert np.allclose(
        model.body_pos[gripper] - source.body_pos[source_gripper],
        [variant.wrist_offset_local_x_m, 0.0, 0.0],
        atol=1e-10,
    )
    assert np.allclose(model.body_mass, source.body_mass)
    assert np.allclose(model.body_inertia, source.body_inertia)
    assert np.allclose(model.actuator_gainprm, source.actuator_gainprm)
    assert np.allclose(model.actuator_biasprm, source.actuator_biasprm)
    assert np.allclose(model.actuator_forcerange, source.actuator_forcerange)
    expected_spacer_count = 4 * int(variant.link_scale > 1.0) + 2 * int(
        variant.wrist_offset_local_x_m != 0.0
    )
    assert (
        len(manifest["compiled_inspection"]["spacer_geom_ids"])
        == expected_spacer_count
    )
    assert np.allclose(model.jnt_range[joint_ids[5]], source.jnt_range[source_joint_ids[5]])
    assert np.allclose(
        model.actuator_ctrlrange[actuator_ids[5]],
        source.actuator_ctrlrange[source_actuator_ids[5]],
    )
    if variant.joint_range_scale == 1.0:
        assert np.allclose(model.jnt_range[joint_ids], source.jnt_range[source_joint_ids])
        assert np.allclose(
            model.actuator_ctrlrange[actuator_ids],
            source.actuator_ctrlrange[source_actuator_ids],
        )
    else:
        effective = np.column_stack(
            (
                np.maximum(
                    source.jnt_range[source_joint_ids[:5], 0],
                    source.actuator_ctrlrange[source_actuator_ids[:5], 0],
                ),
                np.minimum(
                    source.jnt_range[source_joint_ids[:5], 1],
                    source.actuator_ctrlrange[source_actuator_ids[:5], 1],
                ),
            )
        )
        expected = ROBOT_INITIAL_QPOS_RAD[:5, None] + variant.joint_range_scale * (
            effective - ROBOT_INITIAL_QPOS_RAD[:5, None]
        )
        assert np.allclose(model.jnt_range[joint_ids[:5]], expected, atol=1e-5)
        assert np.allclose(model.actuator_ctrlrange[actuator_ids[:5]], expected, atol=1e-5)


def test_wrist_offset_moves_complete_distal_subtree(generated_models):
    reference = mujoco.MjModel.from_xml_path(str(generated_models["so101_ref"]["xml"]))
    offset = mujoco.MjModel.from_xml_path(str(generated_models["wrist_right"]["xml"]))
    reference_data = mujoco.MjData(reference)
    offset_data = mujoco.MjData(offset)
    for model, data in ((reference, reference_data), (offset, offset_data)):
        joints = _named_ids(model, mujoco.mjtObj.mjOBJ_JOINT, JOINTS)
        data.qpos[model.jnt_qposadr[joints]] = ROBOT_INITIAL_QPOS_RAD
        mujoco.mj_forward(model, data)

    reference_gripper = mujoco.mj_name2id(
        reference, mujoco.mjtObj.mjOBJ_BODY, "gripper"
    )
    offset_gripper = mujoco.mj_name2id(offset, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    common_delta = offset_data.xpos[offset_gripper] - reference_data.xpos[reference_gripper]
    assert np.linalg.norm(common_delta) > 0.009
    for name in ("camera_mount", "moving_jaw_so101_v1"):
        reference_body = mujoco.mj_name2id(reference, mujoco.mjtObj.mjOBJ_BODY, name)
        offset_body = mujoco.mj_name2id(offset, mujoco.mjtObj.mjOBJ_BODY, name)
        assert np.allclose(
            offset_data.xpos[offset_body] - reference_data.xpos[reference_body],
            common_delta,
            atol=1e-9,
        )
    reference_tcp = mujoco.mj_name2id(
        reference, mujoco.mjtObj.mjOBJ_SITE, "gripperframe"
    )
    offset_tcp = mujoco.mj_name2id(offset, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    assert np.allclose(
        offset_data.site_xpos[offset_tcp] - reference_data.site_xpos[reference_tcp],
        common_delta,
        atol=1e-9,
    )
    reference_camera = mujoco.mj_name2id(
        reference, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
    )
    offset_camera = mujoco.mj_name2id(offset, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    assert np.allclose(
        offset_data.cam_xpos[offset_camera] - reference_data.cam_xpos[reference_camera],
        common_delta,
        atol=1e-9,
    )


def test_robot_xml_override_restores_on_success_and_error(tmp_path):
    previous = desk_model.ROBOT_XML
    replacement = tmp_path / "robot.xml"
    with use_desk_robot_xml(replacement):
        assert desk_model.ROBOT_XML == replacement.resolve()
    assert desk_model.ROBOT_XML == previous

    with pytest.raises(RuntimeError, match="sentinel"):
        with use_desk_robot_xml(replacement):
            assert desk_model.ROBOT_XML == replacement.resolve()
            raise RuntimeError("sentinel")
    assert desk_model.ROBOT_XML == previous


def test_artifact_xml_compiles_outside_asset_directory_and_is_reproducible(tmp_path):
    variant = next(item for item in VARIANTS if item.variant_id == "link_long")
    first = generate_variant_model(variant, tmp_path / "first")
    second = generate_variant_model(variant, tmp_path / "second")
    first_xml = tmp_path / "first" / "so101.xml"
    second_xml = tmp_path / "second" / "so101.xml"
    assert first_xml.read_bytes() == second_xml.read_bytes()
    assert first["variant_robot_xml_sha256"] == second["variant_robot_xml_sha256"]
    mujoco.MjModel.from_xml_path(str(first_xml))
    mujoco.MjModel.from_xml_path(str(second_xml))


def test_init_refuses_nonempty_output(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "keep.txt").write_text("user data")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        init_experiment(output)
    assert (output / "keep.txt").read_text() == "user data"


def test_visual_review_requires_complete_evidence_and_is_immutable(tmp_path):
    output = tmp_path / "run"
    init_experiment(output)
    rows = []
    for variant in VARIANTS:
        contact_sheet = output / "renders" / variant.variant_id / "contact_sheet.png"
        contact_sheet.parent.mkdir(parents=True)
        contact_sheet.write_bytes(f"contact-sheet:{variant.variant_id}".encode())
        rows.append(
                {
                    "variant_id": variant.variant_id,
                    "render": {"passed": True},
                    "passed": variant.variant_id != "combo_extra",
                }
        )
    (output / "results" / "smoke.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )

    review = approve_visual_review(output, reviewer="test-reviewer")
    assert review["approved"] is True
    assert len(review["evidence"]) == len(VARIANTS)
    assert next(
        item for item in review["evidence"] if item["variant_id"] == "combo_extra"
    )["approved"] is False
    assert json.loads((output / "summary.json").read_text())["visual_review"][
        "approved"
    ]
    with pytest.raises(FileExistsError, match="already exists"):
        approve_visual_review(output, reviewer="test-reviewer")


def test_visual_review_can_reject_smoke_passing_variant(tmp_path):
    output = tmp_path / "run"
    init_experiment(output)
    rows = []
    for variant in VARIANTS:
        contact_sheet = output / "renders" / variant.variant_id / "contact_sheet.png"
        contact_sheet.parent.mkdir(parents=True)
        contact_sheet.write_bytes(f"contact-sheet:{variant.variant_id}".encode())
        rows.append(
            {
                "variant_id": variant.variant_id,
                "render": {"passed": True},
                "passed": True,
            }
        )
    (output / "results" / "smoke.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )

    review = approve_visual_review(
        output,
        reviewer="test-reviewer",
        rejected_variant_ids=("combo_extra",),
    )
    rejected = next(
        item for item in review["evidence"] if item["variant_id"] == "combo_extra"
    )
    assert rejected["approved"] is False
    assert rejected["status"] == "rejected_by_reviewer"
    _require_visual_review(output)
    reference = next(item for item in VARIANTS if item.variant_id == "so101_ref")
    extrapolation = next(item for item in VARIANTS if item.variant_id == "combo_extra")
    _require_variant_visual_evidence(output, reference, review)
    with pytest.raises(RuntimeError, match="not visually approved"):
        _require_variant_visual_evidence(output, extrapolation, review)

    args = _build_parser().parse_args(
        [
            "approve-visuals",
            "--output-dir",
            str(output),
            "--reviewer",
            "test-reviewer",
            "--reject-variant",
            "combo_extra",
            "--reject-variant",
            "link_long",
        ]
    )
    assert args.reject_variant == ["combo_extra", "link_long"]


def test_model_identity_is_anchored_to_initial_build_hash(tmp_path):
    output = tmp_path / "run"
    init_experiment(output)
    variant = next(item for item in VARIANTS if item.variant_id == "so101_ref")
    model_dir = output / "models" / variant.variant_id
    model_path = model_dir / "so101.xml"
    manifest_path = model_dir / "variant.json"
    checksum_path = model_dir / "sha256.txt"

    model_path.write_text(model_path.read_text() + "\n<!-- tampered -->\n")
    tampered_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    manifest["variant_robot_xml_sha256"] = tampered_hash
    manifest_path.write_text(json.dumps(manifest))
    checksum_path.write_text(f"{tampered_hash}  so101.xml\n")

    with pytest.raises(RuntimeError, match="initial build hash"):
        _require_model_identity(output, variant)


def test_model_identity_checks_checksum_record(tmp_path):
    output = tmp_path / "run"
    init_experiment(output)
    variant = next(item for item in VARIANTS if item.variant_id == "so101_ref")
    checksum_path = output / "models" / variant.variant_id / "sha256.txt"
    checksum_path.write_text("0" * 64 + "  so101.xml\n")

    with pytest.raises(RuntimeError, match="checksum record changed"):
        _require_model_identity(output, variant)


def test_combo_extra_failures_are_non_blocking(tmp_path):
    _record_failure(
        tmp_path,
        variant_id="combo_extra",
        stage="d2_dynamic",
        reason="stress failure",
        payload={},
    )
    failure = json.loads((tmp_path / "failures.jsonl").read_text())
    assert failure["blocking"] is False
