from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.toaster.catalog import BreadTransfer
from tasks.toaster.expert import planning, primitives, quality
from tasks.toaster.expert.models import JointWaypoint


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("grasp_entry", {"static"}),
        ("bread_grasp_entry", {"static"}),
        ("grasp_seating", {"static"}),
        ("bread_grasp_seating", {"static"}),
        ("grasp_entry_1", set()),
        ("bread_grasp_entry_12", set()),
        ("grasp_close", {"static", "moving"}),
        ("bread_source_clearance", {"static", "moving"}),
        ("bread_lift", {"static", "moving"}),
        ("bread_lift_12", {"static", "moving"}),
        ("carry_1", {"static", "moving"}),
        ("bread_carry_12", {"static", "moving"}),
        ("insertion_hover", {"static", "moving"}),
        ("bread_insertion_1", {"static", "moving"}),
        ("bread_insertion_approach_1", {"static", "moving"}),
        ("bread_insertion_alignment_1", {"static", "moving"}),
        ("release", {"static", "moving"}),
        ("pregrasp", set()),
        ("carry_contact", set()),
        ("retreat", set()),
        ("inter_primitive_safe_transit", set()),
    ],
)
def test_bread_contact_phase_classification_is_exact(stage, expected):
    assert quality.bread_contact_pad_sides(stage) == expected


def test_bread_allowlist_contains_only_phase_intended_pad_pairs(monkeypatch):
    model = object()
    monkeypatch.setattr(
        quality,
        "intended_pad_geoms",
        lambda _model: {
            "static": frozenset({11, 12}),
            "moving": frozenset({21}),
        },
    )
    monkeypatch.setattr(quality, "_named_id", lambda *_args: 30)

    assert quality.bread_contact_allowlist(
        model, stage="grasp_entry", target="left"
    ) == {(11, 30), (12, 30)}
    assert quality.bread_contact_allowlist(
        model, stage="grasp_close", target="left"
    ) == {(11, 30), (12, 30), (21, 30)}
    assert quality.bread_contact_allowlist(
        model, stage="grasp_seating", target="left"
    ) == {(11, 30), (12, 30)}
    assert not quality.bread_contact_allowlist(
        model, stage="grasp_entry_1", target="left"
    )


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("grasp_entry_1", "left"),
        ("grasp_entry", "left"),
        ("grasp_seating", "left"),
        ("grasp_close", "left"),
        ("lift", "left"),
        ("lift_12", "left"),
        ("carry_1", "left"),
        ("insertion_hover", "left"),
        ("insertion_1", "left"),
        ("insertion_approach_1", "left"),
        ("insertion_alignment_1", "left"),
        ("release", "left"),
        ("retreat", "left"),
        ("retreat_1", "left"),
    ],
)
def test_runtime_stage_target_covers_exact_pad_and_surface_contact_phases(
    stage, expected
):
    plan = SimpleNamespace(
        step=BreadTransfer(
            bread="left",
            source="toaster_left_slot",
            target="rear_container",
        )
    )

    assert primitives._stage_target(plan, SimpleNamespace(stage=stage)) == expected


def test_kinematic_checker_allows_only_explicit_robot_bread_geom_pair(monkeypatch):
    contacts = [
        SimpleNamespace(geom1=0, geom2=2, dist=-0.001),
        SimpleNamespace(geom1=1, geom2=2, dist=-0.001),
        SimpleNamespace(geom1=0, geom2=3, dist=-0.001),
    ]
    checker = object.__new__(planning.KinematicCollisionChecker)
    checker.model = SimpleNamespace(geom_bodyid=np.array([1, 1, 2, 3]))
    checker.data = SimpleNamespace(
        qpos=np.zeros(6),
        qvel=np.zeros(6),
        ctrl=np.zeros(6),
        contact=contacts,
    )
    checker.arm = SimpleNamespace(qadr=np.arange(6))
    checker.robot_bodies = {1}
    checker.mechanism_contact_geoms = {0, 1}
    checker._body_name = MethodType(
        lambda _self, body: {2: "bread", 3: "casing"}[body], checker
    )
    geom_names = {0: "fixed_pad", 1: "tip", 2: "bread", 3: "casing"}
    monkeypatch.setattr(planning.mujoco, "mj_forward", lambda *_args: None)
    monkeypatch.setattr(
        planning.mujoco,
        "mj_id2name",
        lambda _model, _kind, geom: geom_names[geom],
    )

    rows = checker.contacts(
        np.zeros(6),
        allowed_contact_pairs={(0, 2)},
    )

    assert {(row["geom1"], row["geom2"]) for row in rows} == {
        ("tip", "bread"),
        ("fixed_pad", "casing"),
    }


def test_checked_waypoint_forwards_exact_contact_pairs():
    calls: list[dict[str, object]] = []

    class _Checker:
        def edge_is_free(self, *_args, **kwargs):
            calls.append(kwargs)
            return True

    waypoints = [JointWaypoint("start", (0.0,) * 6)]
    planning._append_checked_waypoint(
        waypoints,
        _Checker(),
        stage="grasp_entry",
        qpos=np.full(6, 0.01),
        reference_target_m=None,
        motion_axis=None,
        allowed_pad_bodies=(),
        stats=planning._PlanningStats(),
        allowed_contact_pairs={(11, 30)},
    )

    assert calls[0]["allowed_contact_pairs"] == ((11, 30),)
