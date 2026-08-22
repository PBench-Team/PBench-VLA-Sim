from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.toaster.expert import quality
from tasks.toaster.expert.quality import classify_bread_large_face_contact

HALF_EXTENTS_M = (0.025, 0.0055, 0.036)


@pytest.mark.parametrize(
    ("point", "normal", "signed_face", "face_name"),
    [
        ((0.004, 0.0055, 0.015), (0.0, 2.0, 0.0), 1, "+Y"),
        ((-0.004, -0.0055, -0.015), (0.0, -2.0, 0.0), -1, "-Y"),
    ],
)
def test_large_face_classifier_accepts_signed_face_interior(
    point, normal, signed_face, face_name
):
    result = classify_bread_large_face_contact(
        point,
        normal,
        HALF_EXTENTS_M,
        penetration_m=0.002,
    )

    assert result.valid
    assert result.failure_reason is None
    assert result.signed_face == signed_face
    assert result.signed_normal_alignment == pytest.approx(1.0)
    assert result.normal_alignment == pytest.approx(1.0)
    assert result.local_outward_normal == pytest.approx(
        (0.0, float(signed_face), 0.0)
    )
    assert result.to_dict()["bread_signed_face_name"] == face_name
    assert result.to_dict()["bread_local_contact_point_m"] == pytest.approx(point)


@pytest.mark.parametrize(
    ("point", "failure_reason"),
    [
        ((0.0, 0.0, 0.0), "outside_large_face_slab"),
        ((0.0245, 0.0055, 0.0), "outside_large_face_interior"),
    ],
)
def test_large_face_classifier_rejects_center_slab_and_narrow_edges(
    point, failure_reason
):
    result = classify_bread_large_face_contact(
        point,
        (0.0, 1.0, 0.0),
        HALF_EXTENTS_M,
        penetration_m=0.001,
    )

    assert not result.valid
    assert result.failure_reason == failure_reason


@pytest.mark.parametrize(
    ("normal", "expected_signed_alignment"),
    [
        ((1.0, 0.0, 0.0), 0.0),
        ((0.0, -1.0, 0.0), -1.0),
    ],
)
def test_large_face_classifier_rejects_non_y_or_inward_normal(
    normal, expected_signed_alignment
):
    result = classify_bread_large_face_contact(
        (0.0, 0.0055, 0.0),
        normal,
        HALF_EXTENTS_M,
        penetration_m=0.001,
    )

    assert not result.valid
    assert result.failure_reason == "large_face_normal_misaligned"
    assert result.signed_normal_alignment == pytest.approx(
        expected_signed_alignment
    )


def test_large_face_classifier_can_keep_auxiliary_edge_normal_diagnostic_only():
    result = classify_bread_large_face_contact(
        (0.0, 0.004, 0.035),
        (0.0, 0.0, 1.0),
        HALF_EXTENTS_M,
        penetration_m=0.002,
        require_normal_alignment=False,
    )

    assert result.valid
    assert result.failure_reason is None
    assert result.signed_normal_alignment == pytest.approx(0.0)


def test_large_face_classifier_enforces_penetration_limit():
    result = classify_bread_large_face_contact(
        (0.0, -0.0055, 0.0),
        (0.0, -1.0, 0.0),
        HALF_EXTENTS_M,
        penetration_m=0.0051,
    )

    assert not result.valid
    assert result.failure_reason == "excessive_penetration"
    assert result.to_dict()["bread_contact_penetration_m"] == pytest.approx(0.0051)


def test_large_face_classifier_accepts_contract_boundaries():
    result = classify_bread_large_face_contact(
        (0.024, 0.0025, 0.035),
        (0.6, 0.8, 0.0),
        HALF_EXTENTS_M,
        penetration_m=0.005,
    )

    assert result.valid
    assert result.face_plane_error_m == pytest.approx(0.003)
    assert result.x_clearance_m == pytest.approx(0.001)
    assert result.z_clearance_m == pytest.approx(0.001)
    assert result.signed_normal_alignment == pytest.approx(0.8)


@pytest.mark.parametrize("z_m", [0.0359578003966569, -0.0359578003966569])
def test_large_face_classifier_allows_contact_at_top_and_bottom_edges(z_m):
    result = classify_bread_large_face_contact(
        (0.0, 0.0055, z_m),
        (0.0, 1.0, 0.0),
        HALF_EXTENTS_M,
        penetration_m=0.001,
    )

    assert result.valid
    assert result.failure_reason is None
    assert result.z_clearance_m == pytest.approx(0.0000421996033431)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"face_slab_half_width_m": 0.0055}, "smaller than bread half-Y"),
        ({"face_inset_margin_m": 0.025}, "local X half extent"),
        ({"minimum_normal_alignment": 1.1}, "must be in"),
        ({"maximum_penetration_m": -1.0}, "finite and non-negative"),
    ],
)
def test_large_face_classifier_rejects_invalid_policy_thresholds(kwargs, message):
    with pytest.raises(ValueError, match=message):
        classify_bread_large_face_contact(
            (0.0, 0.0055, 0.0),
            (0.0, 1.0, 0.0),
            HALF_EXTENTS_M,
            penetration_m=0.0,
            **kwargs,
        )


def test_large_face_classifier_rejects_non_boolean_normal_policy():
    with pytest.raises(TypeError, match="require_normal_alignment must be a bool"):
        classify_bread_large_face_contact(
            (0.0, 0.0055, 0.0),
            (0.0, 1.0, 0.0),
            HALF_EXTENTS_M,
            penetration_m=0.0,
            require_normal_alignment=0,
        )


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("grasp_entry_1", True),
        ("bread_grasp_entry_12", True),
        ("bread_acquisition_face_advance_4", True),
        ("grasp_entry", True),
        ("grasp_seating", True),
        ("bread_grasp_seating", True),
        ("grasp_close", True),
        ("bread_source_clearance", True),
        ("bread_lift", True),
        ("bread_lift_12", True),
        ("bread_source_departure", True),
        ("carry_2", True),
        ("bread_insertion_hover", True),
        ("insertion_7", True),
        ("release", True),
        ("pregrasp", False),
        ("retreat", True),
        ("inter_primitive_safe_transit", False),
    ],
)
def test_auxiliary_surface_stage_policy(stage, expected):
    assert quality.bread_auxiliary_large_face_contact_allowed(stage) is expected


def _mock_surface_scene(contact):
    geom_count = 5
    model = SimpleNamespace(
        # geoms 0/1 are robot, 2 active bread, 3 environment, 4 other bread
        geom_bodyid=np.array([1, 1, 2, 3, 4]),
        geom_size=np.tile(np.asarray(HALF_EXTENTS_M), (geom_count, 1)),
    )
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    geom_xpos = np.zeros((geom_count, 3))
    geom_xpos[2] = np.array([0.2, -0.1, 0.3])
    geom_xmat = np.tile(np.eye(3).reshape(1, 9), (geom_count, 1))
    geom_xmat[2] = rotation.ravel()
    data = SimpleNamespace(
        contact=[contact],
        ncon=1,
        geom_xpos=geom_xpos,
        geom_xmat=geom_xmat,
    )
    return model, data, rotation


def _mock_contact(
    *,
    geom1,
    geom2,
    world_point,
    world_normal,
    depth_m=0.001,
):
    return SimpleNamespace(
        geom1=geom1,
        geom2=geom2,
        pos=np.asarray(world_point, dtype=float),
        frame=np.concatenate([np.asarray(world_normal, dtype=float), np.zeros(6)]),
        dist=-float(depth_m),
    )


@pytest.mark.parametrize("signed_face", [-1, 1])
@pytest.mark.parametrize("bread_is_geom1", [False, True])
def test_active_bread_surface_transform_is_geom_order_and_sign_invariant(
    monkeypatch,
    signed_face,
    bread_is_geom1,
):
    local_point = np.array([0.004, signed_face * 0.0055, 0.016])
    local_outward = np.array([0.0, float(signed_face), 0.0])
    origin = np.array([0.2, -0.1, 0.3])
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    world_outward = rotation @ local_outward
    contact = _mock_contact(
        geom1=2 if bread_is_geom1 else 0,
        geom2=0 if bread_is_geom1 else 2,
        world_point=origin + rotation @ local_point,
        world_normal=world_outward if bread_is_geom1 else -world_outward,
    )
    model, data, _ = _mock_surface_scene(contact)
    monkeypatch.setattr(
        quality,
        "_bread_collision_geom_for_target",
        lambda _model, target: 2 if target == "left" else None,
    )

    result = quality.classify_active_bread_surface_contact(
        model,
        data,
        contact,
        active_bread_target="left",
    )

    assert result is not None
    assert result.valid
    assert result.signed_face == signed_face
    assert result.local_contact_point_m == pytest.approx(local_point)
    assert result.local_outward_normal == pytest.approx(local_outward)


@pytest.mark.parametrize("z_m", [0.0355, 0.0359578003966569])
def test_intended_pad_top_edge_contact_passes_surface_gate(monkeypatch, z_m):
    rotation = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    origin = np.array([0.2, -0.1, 0.3])
    local_point = np.array([0.0, 0.0055, z_m])
    contact = _mock_contact(
        geom1=0,
        geom2=2,
        world_point=origin + rotation @ local_point,
        world_normal=-(rotation @ np.array([0.0, 1.0, 0.0])),
    )
    model, data, _ = _mock_surface_scene(contact)
    monkeypatch.setattr(
        quality,
        "_bread_collision_geom_for_target",
        lambda _model, target: 2 if target == "left" else None,
    )
    monkeypatch.setattr(
        quality.mujoco,
        "mj_id2name",
        lambda _model, _kind, geom: "moving_jaw_box2" if geom == 0 else None,
    )

    result = quality.classify_active_bread_surface_contact(
        model,
        data,
        contact,
        active_bread_target="left",
    )

    assert result is not None
    assert result.valid
    assert result.failure_reason is None


def _patch_integrated_contact_dependencies(
    monkeypatch,
    *,
    allowed=(),
    auxiliary_gripper_geoms=(1,),
):
    monkeypatch.setattr(
        quality,
        "_bread_collision_geom_for_target",
        lambda _model, target: 2 if target == "left" else None,
    )
    monkeypatch.setattr(
        quality,
        "intended_contact_allowlist",
        lambda *_args, **_kwargs: frozenset(allowed),
    )
    monkeypatch.setattr(quality, "_descendant_body_ids", lambda *_args: {1})
    monkeypatch.setattr(
        quality,
        "auxiliary_gripper_bread_contact_geoms",
        lambda _model: frozenset(auxiliary_gripper_geoms),
    )
    names = {
        0: "fixed_pad_or_aux",
        1: "aux_tip",
        2: "toaster_bread_left_collision",
        3: "table",
        4: "toaster_bread_right_collision",
    }
    monkeypatch.setattr(
        quality.mujoco,
        "mj_id2name",
        lambda _model, _kind, geom: names[geom],
    )


def _integrated_contact(
    monkeypatch,
    *,
    local_point=(0.0, 0.0055, 0.0),
    local_normal=(0.0, 1.0, 0.0),
    geom1=2,
    geom2=1,
    depth_m=0.001,
    allowed=(),
    auxiliary_gripper_geoms=(1,),
):
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    origin = np.array([0.2, -0.1, 0.3])
    world_normal = rotation @ np.asarray(local_normal)
    if geom1 != 2:
        world_normal = -world_normal
    contact = _mock_contact(
        geom1=geom1,
        geom2=geom2,
        world_point=origin + rotation @ np.asarray(local_point),
        world_normal=world_normal,
        depth_m=depth_m,
    )
    model, data, _ = _mock_surface_scene(contact)
    _patch_integrated_contact_dependencies(
        monkeypatch,
        allowed=allowed,
        auxiliary_gripper_geoms=auxiliary_gripper_geoms,
    )
    return model, data


def test_numbered_entry_allows_only_surface_classified_active_bread(monkeypatch):
    model, data = _integrated_contact(monkeypatch)

    assert not quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_entry_1",
        target=None,
        active_bread_target="left",
    )


def test_numbered_entry_surface_classifies_specified_pad_without_exact_pair(
    monkeypatch,
):
    model, data = _integrated_contact(
        monkeypatch,
        geom1=2,
        geom2=0,
        auxiliary_gripper_geoms=(0, 1),
    )

    assert not quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_entry_1",
        target=None,
        active_bread_target="left",
    )


def test_numbered_entry_rejects_invalid_specified_pad_surface(monkeypatch):
    model, data = _integrated_contact(
        monkeypatch,
        local_point=(0.0245, 0.0055, 0.0),
        geom1=2,
        geom2=0,
        auxiliary_gripper_geoms=(0, 1),
    )

    rows = quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_entry_1",
        target=None,
        active_bread_target="left",
    )

    assert len(rows) == 1
    assert rows[0]["bread_large_face_failure_reason"] == (
        "outside_large_face_interior"
    )


def test_valid_face_contact_from_arm_or_wrist_is_still_unexpected(monkeypatch):
    model, data = _integrated_contact(
        monkeypatch,
        # geom 0 is a robot geom but deliberately outside the gripper-aux set.
        geom1=2,
        geom2=0,
        auxiliary_gripper_geoms=(1,),
    )

    rows = quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_close",
        target="left",
        active_bread_target="left",
    )

    assert len(rows) == 1
    assert rows[0]["robot_geom"] == "fixed_pad_or_aux"
    assert "bread_large_face_valid" not in rows[0]


def test_valid_exact_specified_pad_pair_still_passes_surface_gate(monkeypatch):
    model, data = _integrated_contact(
        monkeypatch,
        geom2=0,
        depth_m=0.001,
        allowed={(0, 2)},
        auxiliary_gripper_geoms=(0, 1),
    )

    assert not quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_close",
        target="left",
        active_bread_target="left",
    )


def test_invalid_exact_specified_pad_pair_cannot_bypass_surface_gate(monkeypatch):
    model, data = _integrated_contact(
        monkeypatch,
        local_point=(0.0245, 0.0055, 0.0),
        geom2=0,
        depth_m=0.001,
        allowed={(0, 2)},
        auxiliary_gripper_geoms=(0, 1),
    )

    rows = quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_close",
        target="left",
        active_bread_target="left",
    )

    assert len(rows) == 1
    assert rows[0]["bread_large_face_failure_reason"] == (
        "outside_large_face_interior"
    )


def test_top_edge_contact_is_not_unexpected_during_grasp_close(monkeypatch):
    model, data = _integrated_contact(
        monkeypatch,
        local_point=(0.0, 0.0055, 0.0359578003966569),
        geom2=0,
        depth_m=0.0003431442796249014,
        allowed={(0, 2)},
        auxiliary_gripper_geoms=(0, 1),
    )

    assert not quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_close",
        target="left",
        active_bread_target="left",
    )


@pytest.mark.parametrize(
    ("local_point", "local_normal", "depth_m", "reason"),
    [
        (
            (0.0245, 0.0055, 0.0),
            (0.0, 1.0, 0.0),
            0.001,
            "outside_large_face_interior",
        ),
        (
            (0.0, 0.0055, 0.0),
            (0.0, 1.0, 0.0),
            0.0051,
            "excessive_penetration",
        ),
    ],
)
def test_invalid_auxiliary_surface_contact_is_unexpected_with_diagnostic(
    monkeypatch,
    local_point,
    local_normal,
    depth_m,
    reason,
):
    model, data = _integrated_contact(
        monkeypatch,
        local_point=local_point,
        local_normal=local_normal,
        depth_m=depth_m,
    )

    rows = quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_close",
        target="left",
        active_bread_target="left",
    )

    assert len(rows) == 1
    assert rows[0]["bread_large_face_valid"] is False
    assert rows[0]["bread_large_face_failure_reason"] == reason
    assert rows[0]["bread_auxiliary_contact_failure_reason"] == reason


def test_auxiliary_surface_normal_is_diagnostic_not_a_rejection(monkeypatch):
    model, data = _integrated_contact(
        monkeypatch,
        local_point=(0.0, 0.004, 0.035),
        local_normal=(0.0, 0.0, 1.0),
        depth_m=0.002,
    )

    assert not quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_carry_1",
        target="left",
        active_bread_target="left",
    )


def test_disallowed_stage_keeps_valid_surface_diagnostic(monkeypatch):
    model, data = _integrated_contact(monkeypatch)

    rows = quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_pregrasp",
        target=None,
        active_bread_target="left",
    )

    assert len(rows) == 1
    assert rows[0]["bread_large_face_valid"] is True
    assert rows[0]["bread_auxiliary_stage_allowed"] is False
    assert rows[0]["bread_auxiliary_contact_failure_reason"] == (
        "stage_disallows_auxiliary_bread_contact"
    )


@pytest.mark.parametrize(
    ("geom2", "other_name"),
    [(3, "table"), (4, "toaster_bread_right_collision")],
)
def test_environment_and_non_target_bread_contacts_remain_unexpected(
    monkeypatch,
    geom2,
    other_name,
):
    model, data = _integrated_contact(monkeypatch, geom1=0, geom2=geom2)

    rows = quality.unexpected_robot_contacts(
        model,
        data,
        stage="bread_grasp_close",
        target="left",
        active_bread_target="left",
    )

    assert len(rows) == 1
    assert rows[0]["other_geom"] == other_name
    assert "bread_large_face_valid" not in rows[0]


def test_auxiliary_contact_never_substitutes_for_specified_pad_quality():
    observation = quality.AcquisitionObservation(
        contact_close_succeeded=True,
        fixed_contact_valid=False,
        moving_contact_valid=False,
        fixed_force_n=0.0,
        moving_force_n=0.0,
        fixed_normal_alignment=0.0,
        moving_normal_alignment=0.0,
        maximum_penetration_m=0.001,
        pad_axis_alignment=1.0,
        opposing_normal_alignment=1.0,
    )

    assert quality.acquisition_failure_reason(observation) == (
        "no_opposing_pad_contact"
    )


def test_surface_classified_gripper_geom_set_includes_specified_pads(monkeypatch):
    monkeypatch.setattr(quality, "_descendant_body_ids", lambda *_args: {7})
    monkeypatch.setattr(
        quality,
        "_collision_geoms_for_bodies",
        lambda _model, _bodies: frozenset({10, 11, 12, 13}),
    )
    assert quality.auxiliary_gripper_bread_contact_geoms(object()) == {
        10,
        11,
        12,
        13,
    }


_BREAD_ROTATION = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
)
_BREAD_ORIGIN = np.array([0.2, -0.1, 0.3])


def _specified_pad_contact(
    *,
    pad_geom: int,
    signed_face: int,
    bread_is_geom1: bool,
    local_point=None,
    local_outward_normal=None,
    depth_m: float = 0.001,
):
    point = np.asarray(
        (
            (0.0, signed_face * HALF_EXTENTS_M[1], 0.012)
            if local_point is None
            else local_point
        ),
        dtype=float,
    )
    outward = np.asarray(
        (
            (0.0, float(signed_face), 0.0)
            if local_outward_normal is None
            else local_outward_normal
        ),
        dtype=float,
    )
    world_outward = _BREAD_ROTATION @ outward
    return _mock_contact(
        geom1=2 if bread_is_geom1 else pad_geom,
        geom2=pad_geom if bread_is_geom1 else 2,
        world_point=_BREAD_ORIGIN + _BREAD_ROTATION @ point,
        world_normal=world_outward if bread_is_geom1 else -world_outward,
        depth_m=depth_m,
    )


def _observe_specified_pad_contacts(monkeypatch, contacts_and_forces):
    contacts = [item[0] for item in contacts_and_forces]
    forces = [float(item[1]) for item in contacts_and_forces]
    model = SimpleNamespace(
        geom_size=np.tile(np.asarray(HALF_EXTENTS_M), (3, 1)),
    )
    geom_xpos = np.zeros((3, 3))
    geom_xpos[2] = _BREAD_ORIGIN
    geom_xmat = np.tile(np.eye(3).reshape(1, 9), (3, 1))
    geom_xmat[2] = _BREAD_ROTATION.ravel()
    data = SimpleNamespace(
        contact=contacts,
        ncon=len(contacts),
        geom_xpos=geom_xpos,
        geom_xmat=geom_xmat,
    )
    arm = SimpleNamespace(
        m=model,
        d=data,
        body_geoms=lambda _body_name: {2},
        pad_axis=lambda: _BREAD_ROTATION[:, 1],
    )
    monkeypatch.setattr(
        quality,
        "_bread_collision_geom_for_target",
        lambda _model, target: 2 if target == "toaster_bread_left" else None,
    )
    monkeypatch.setattr(
        quality,
        "intended_pad_geoms",
        lambda _model: {
            "static": frozenset({0}),
            "moving": frozenset({1}),
        },
    )

    def fake_contact_force(_model, _data, index, result):
        result[:] = 0.0
        result[0] = forces[index]

    monkeypatch.setattr(quality.mujoco, "mj_contactForce", fake_contact_force)
    return quality.observe_acquisition(
        arm,
        "toaster_bread_left",
        _BREAD_ROTATION[:, 1],
        contact_close_succeeded=True,
        maximum_penetration_m=max(
            (max(0.0, -float(contact.dist)) for contact in contacts),
            default=0.0,
        ),
    )


@pytest.mark.parametrize("static_bread_is_geom1", [False, True])
@pytest.mark.parametrize("moving_bread_is_geom1", [False, True])
def test_specified_pad_quality_accepts_opposing_y_face_interiors_for_geom_orders(
    monkeypatch,
    static_bread_is_geom1,
    moving_bread_is_geom1,
):
    observation = _observe_specified_pad_contacts(
        monkeypatch,
        [
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=static_bread_is_geom1,
                ),
                3.5,
            ),
            (
                _specified_pad_contact(
                    pad_geom=1,
                    signed_face=1,
                    bread_is_geom1=moving_bread_is_geom1,
                ),
                4.0,
            ),
        ],
    )

    assert observation.valid
    assert observation.fixed_contact_valid
    assert observation.moving_contact_valid
    assert observation.fixed_force_n == pytest.approx(3.5)
    assert observation.moving_force_n == pytest.approx(4.0)
    assert observation.fixed_normal_alignment == pytest.approx(1.0)
    assert observation.moving_normal_alignment == pytest.approx(1.0)
    assert observation.opposing_normal_alignment == pytest.approx(1.0)


@pytest.mark.parametrize(
    "invalid_point",
    [
        (0.0245, -0.0055, 0.0),
        (0.0, 0.0, 0.0),
    ],
)
def test_specified_pad_quality_rejects_x_edges_and_points_outside_face_slab(
    monkeypatch,
    invalid_point,
):
    observation = _observe_specified_pad_contacts(
        monkeypatch,
        [
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=True,
                    local_point=invalid_point,
                ),
                12.0,
            ),
            (
                _specified_pad_contact(
                    pad_geom=1,
                    signed_face=1,
                    bread_is_geom1=False,
                ),
                4.0,
            ),
        ],
    )

    assert not observation.valid
    assert not observation.fixed_contact_valid
    assert observation.fixed_force_n == 0.0
    assert quality.acquisition_failure_reason(observation) == (
        "no_opposing_pad_contact"
    )


def test_specified_pad_quality_rejects_inward_normal_on_correct_face(monkeypatch):
    observation = _observe_specified_pad_contacts(
        monkeypatch,
        [
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=False,
                    local_outward_normal=(0.0, 1.0, 0.0),
                ),
                8.0,
            ),
            (
                _specified_pad_contact(
                    pad_geom=1,
                    signed_face=1,
                    bread_is_geom1=True,
                ),
                4.0,
            ),
        ],
    )

    assert not observation.valid
    assert observation.fixed_force_n == 0.0


def test_invalid_high_force_and_valid_low_force_cannot_combine_per_pad_side(
    monkeypatch,
):
    observation = _observe_specified_pad_contacts(
        monkeypatch,
        [
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=True,
                    local_point=(0.0245, -0.0055, 0.0),
                ),
                12.0,
            ),
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=False,
                ),
                2.5,
            ),
            (
                _specified_pad_contact(
                    pad_geom=1,
                    signed_face=1,
                    bread_is_geom1=True,
                ),
                4.0,
            ),
        ],
    )

    assert observation.fixed_force_n == pytest.approx(2.5)
    assert observation.fixed_normal_alignment == pytest.approx(1.0)
    assert not observation.fixed_contact_valid
    assert not observation.valid


def test_specified_pad_force_and_normal_metrics_come_from_same_valid_contact(
    monkeypatch,
):
    x_component = np.sqrt(1.0 - 0.81**2)
    observation = _observe_specified_pad_contacts(
        monkeypatch,
        [
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=True,
                    local_outward_normal=(x_component, -0.81, 0.0),
                ),
                4.0,
            ),
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=False,
                ),
                2.0,
            ),
            (
                _specified_pad_contact(
                    pad_geom=1,
                    signed_face=1,
                    bread_is_geom1=True,
                ),
                4.0,
            ),
        ],
    )

    assert observation.valid
    assert observation.fixed_force_n == pytest.approx(4.0)
    assert observation.fixed_normal_alignment == pytest.approx(0.81)


def test_invalid_specified_pad_surface_contact_locks_retention_after_three_frames(
    monkeypatch,
):
    observation = _observe_specified_pad_contacts(
        monkeypatch,
        [
            (
                _specified_pad_contact(
                    pad_geom=0,
                    signed_face=-1,
                    bread_is_geom1=True,
                    local_point=(0.0245, -0.0055, 0.0),
                ),
                12.0,
            ),
            (
                _specified_pad_contact(
                    pad_geom=1,
                    signed_face=1,
                    bread_is_geom1=False,
                ),
                4.0,
            ),
        ],
    )
    tracker = quality.RetentionQualityTracker(loss_gap_frames=3)

    tracker.observe(observation, stage="bread_carry_1")
    tracker.observe(observation, stage="bread_carry_1")
    assert tracker.failure_reason is None
    tracker.observe(observation, stage="bread_carry_1")

    assert tracker.failure_reason == "no_opposing_pad_contact"
    assert tracker.failure_stage == "bread_carry_1"
