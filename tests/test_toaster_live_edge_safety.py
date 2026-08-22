from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("so101_nexus_core")

from tasks.assets.toaster.model import (
    bread_box_collision_geom_names,
    toaster_slot_collision_geom_names,
)
from tasks.toaster.catalog import BreadTransfer
from tasks.toaster.expert import execution, primitives, quality


def test_live_edge_scratch_creation_failure_is_fail_closed(monkeypatch):
    def fail_to_allocate(_model):
        raise MemoryError("no scratch data")

    monkeypatch.setattr(quality.mujoco, "MjData", fail_to_allocate)

    with pytest.raises(RuntimeError, match="live_edge_scratch_copy_failed"):
        quality._copy_live_data_for_edge(object(), object())


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        (
            "bread_lift",
            toaster_slot_collision_geom_names("left"),
        ),
        (
            "bread_source_clearance",
            toaster_slot_collision_geom_names("left"),
        ),
        ("bread_carry_1", ()),
        (
            "bread_insertion_hover",
            bread_box_collision_geom_names("right"),
        ),
        (
            "bread_insertion_1",
            bread_box_collision_geom_names("right"),
        ),
        (
            "bread_release",
            (
                *bread_box_collision_geom_names("right"),
                *bread_box_collision_geom_names("left"),
            ),
        ),
    ],
)
def test_bread_environment_allowlist_is_stage_specific(stage, expected):
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )

    assert primitives.bread_environment_geom_names_for_stage(step, stage) == expected


def test_container_release_allows_only_previously_completed_bread():
    step = BreadTransfer(
        bread="right",
        source="toaster_right_slot",
        target="front_container",
    )

    allowed = primitives.bread_environment_geom_names_for_stage(
        step,
        "bread_release",
        completed_breads=("left",),
    )

    assert allowed == (
        *bread_box_collision_geom_names("left"),
        *bread_box_collision_geom_names("right"),
        "toaster_bread_left_collision",
    )
    assert "toaster_bread_right_collision" not in allowed
    assert primitives.bread_environment_geom_names_for_stage(
        step,
        "bread_lift",
        completed_breads=("left",),
    ) == toaster_slot_collision_geom_names("right")


def test_container_source_lift_allowlist_uses_generated_convex_parts():
    step = BreadTransfer(
        bread="left",
        source="front_container",
        target="toaster_left_slot",
    )

    assert primitives.bread_environment_geom_names_for_stage(
        step, "bread_lift"
    ) == bread_box_collision_geom_names("left")


def test_slot_source_lift_uses_generated_matching_slot_surfaces():
    step = BreadTransfer(
        bread="right",
        source="toaster_right_slot",
        target="front_container",
    )

    allowed = primitives.bread_environment_geom_names_for_stage(step, "bread_lift")

    assert set(toaster_slot_collision_geom_names("right")) == set(allowed)
    assert not any(name.startswith("toaster_collision_top_") for name in allowed)


def test_slot_target_guidance_allows_only_matching_printed_slot_surfaces():
    step = BreadTransfer(
        bread="left",
        source="front_container",
        target="toaster_left_slot",
    )

    allowed = primitives.bread_environment_geom_names_for_stage(
        step,
        "bread_insertion_1",
    )

    assert set(toaster_slot_collision_geom_names("left")) == set(allowed)
    assert not any(name.startswith("toaster_collision_top_") for name in allowed)


def test_execution_monitor_checks_live_bread_environment_each_retention_frame(
    monkeypatch,
):
    model = SimpleNamespace()
    data = SimpleNamespace()
    downstream = SimpleNamespace(capture=lambda _data: None)
    env = SimpleNamespace(model=model, data=data)
    monitor = execution.ExecutionMonitor(env, downstream)
    step = BreadTransfer(
        bread="left",
        source="toaster_left_slot",
        target="rear_container",
    )
    monitor.activate_bread(step)
    monitor._retained_body = 7
    monitor._retained_body_name = "toaster_bread_left"
    monitor.set_stage("bread_carry_1", target="left", step_index=0)
    captured: list[tuple[str, tuple[str, ...]]] = []

    monkeypatch.setattr(monitor, "_observe_bread_contact", lambda: None)
    monkeypatch.setattr(execution, "unexpected_robot_contacts", lambda *_a, **_k: ())

    def fake_bread_contacts(
        _model,
        _data,
        *,
        attached_body_name,
        allowed_environment_geom_names,
        **_kwargs,
    ):
        captured.append((attached_body_name, tuple(allowed_environment_geom_names)))
        return (
            {
                "contact_kind": "attached_body_environment",
                "attached_geom": "toaster_bread_left_collision",
                "other_geom": "table",
            },
        )

    monkeypatch.setattr(
        execution,
        "unexpected_attached_body_environment_contacts",
        fake_bread_contacts,
    )

    monitor.capture(data)

    assert captured == [("toaster_bread_left", ())]
    assert monitor.unexpected_contacts == [
        {
            "contact_kind": "attached_body_environment",
            "attached_geom": "toaster_bread_left_collision",
            "other_geom": "table",
        }
    ]


def test_attached_bread_allows_only_declared_supports_and_ignores_robot_contact(
    monkeypatch,
):
    # body 1/2 are the robot, body 3 is the attached bread, body 4 is scene.
    model = SimpleNamespace(
        nbody=5,
        body_parentid=np.array([0, 0, 1, 0, 0]),
        ngeom=7,
        geom_bodyid=np.array([2, 3, 4, 4, 4, 4, 0]),
    )
    data = SimpleNamespace(
        ncon=6,
        contact=(
            SimpleNamespace(geom1=1, geom2=2, dist=-0.001),
            SimpleNamespace(geom1=3, geom2=1, dist=-0.001),
            SimpleNamespace(geom1=1, geom2=4, dist=-0.001),
            SimpleNamespace(geom1=5, geom2=1, dist=-0.001),
            SimpleNamespace(geom1=1, geom2=6, dist=-0.001),
            SimpleNamespace(geom1=1, geom2=0, dist=-0.001),
        ),
    )
    names = {
        0: "moving_jaw_box2",
        1: "toaster_bread_left_collision",
        2: "toaster_collision_bread_support_left",
        3: "toaster_bread_box_right_floor_collision",
        4: "toaster_bread_box_right_left_y_minus_collision",
        5: "toaster_collision_bread_guide_left_front",
        6: "table",
    }

    monkeypatch.setattr(
        quality,
        "_named_id",
        lambda _model, _kind, name: {"base": 1}[name],
    )
    monkeypatch.setattr(
        quality.mujoco,
        "mj_id2name",
        lambda _model, _kind, item_id: names[item_id],
    )

    rows = quality._unexpected_attached_body_environment_contacts(
        model,
        data,
        attached_body=3,
        allowed_environment_geoms=frozenset({2, 3}),
        stage="bread_carry_1",
        target="left",
    )

    assert {row["other_geom"] for row in rows} == {
        "toaster_bread_box_right_left_y_minus_collision",
        "toaster_collision_bread_guide_left_front",
        "table",
    }
    assert all(row["contact_kind"] == "attached_body_environment" for row in rows)
    assert all(row["attached_geom"] == "toaster_bread_left_collision" for row in rows)
    assert "moving_jaw_box2" not in {row["other_geom"] for row in rows}


def test_attached_body_allowlist_rejects_robot_geom(monkeypatch):
    model = SimpleNamespace(
        nbody=4,
        body_parentid=np.array([0, 0, 1, 0]),
        ngeom=2,
        geom_bodyid=np.array([2, 3]),
    )
    data = SimpleNamespace(ncon=0, contact=())
    monkeypatch.setattr(
        quality,
        "_named_id",
        lambda _model, _kind, name: {"base": 1}[name],
    )

    with pytest.raises(ValueError, match="only environment geoms"):
        quality._unexpected_attached_body_environment_contacts(
            model,
            data,
            attached_body=3,
            allowed_environment_geoms=frozenset({0}),
            stage="bread_lift",
            target="left",
        )


def test_source_extraction_contact_keeps_six_mm_hard_cap(monkeypatch):
    generated_surface = toaster_slot_collision_geom_names("left")[0]
    model = SimpleNamespace(
        nbody=4,
        body_parentid=np.array([0, 0, 1, 0]),
        ngeom=2,
        geom_bodyid=np.array([3, 0]),
    )
    data = SimpleNamespace(
        ncon=1,
        contact=(SimpleNamespace(geom1=0, geom2=1, dist=-0.0061),),
    )
    monkeypatch.setattr(
        quality,
        "_named_id",
        lambda _model, _kind, name: {"base": 1}[name],
    )
    monkeypatch.setattr(
        quality.mujoco,
        "mj_id2name",
        lambda _model, _kind, item_id: (
            "toaster_bread_left_collision" if item_id == 0 else generated_surface
        ),
    )

    rows = quality._unexpected_attached_body_environment_contacts(
        model,
        data,
        attached_body=3,
        allowed_environment_geoms=frozenset({1}),
        stage="bread_lift",
        target="left",
    )

    assert rows == (
        {
            "contact_kind": ("attached_body_allowed_environment_excessive_penetration"),
            "stage": "bread_lift",
            "target": "left",
            "attached_geom": "toaster_bread_left_collision",
            "other_geom": generated_surface,
            "geom_ids": [0, 1],
            "depth_m": pytest.approx(0.0061),
            "allowed_environment_contact": True,
            "maximum_allowed_penetration_m": 0.006,
        },
    )


@pytest.mark.parametrize(
    ("depth_m", "expected_rows"),
    [(0.005, 0), (0.0051, 1)],
)
def test_guided_insertion_contact_cannot_cross_printed_wall(
    monkeypatch,
    depth_m,
    expected_rows,
):
    model = SimpleNamespace(
        nbody=4,
        body_parentid=np.array([0, 0, 1, 0]),
        ngeom=2,
        geom_bodyid=np.array([3, 0]),
    )
    data = SimpleNamespace(
        ncon=1,
        contact=(SimpleNamespace(geom1=0, geom2=1, dist=-depth_m),),
    )
    monkeypatch.setattr(
        quality,
        "_named_id",
        lambda _model, _kind, name: {"base": 1}[name],
    )
    monkeypatch.setattr(
        quality.mujoco,
        "mj_id2name",
        lambda _model, _kind, geom: f"geom_{geom}",
    )

    rows = quality._unexpected_attached_body_environment_contacts(
        model,
        data,
        attached_body=3,
        allowed_environment_geoms=frozenset({1}),
        stage="bread_insertion_alignment_1",
        target="left",
    )

    assert len(rows) == expected_rows
    if rows:
        assert rows[0]["maximum_allowed_penetration_m"] == pytest.approx(0.005)
