from __future__ import annotations

import json
from pathlib import Path

import pytest

from so101_sim_robot.evaluation.plans import (
    build_episode_plan,
    validate_episode_plan,
)
from so101_sim_robot.evaluation.session import RUN_SCHEMA, load_resume_config
from so101_sim_robot.tasks.registry import load_task, task_ids


def test_task_plugins_are_explicitly_registered_with_distinct_defaults() -> None:
    assert task_ids() == ("desk01_v2", "tic_tac_toe")
    desk = load_task("desk01_v2")
    tic = load_task("tic_tac_toe")
    assert desk.descriptor.id == "desk01_v2"
    assert tic.descriptor.id == "tic_tac_toe"
    assert desk.descriptor.control_defaults["max_policy_steps"] == 1_000
    assert tic.descriptor.control_defaults["max_policy_steps"] == 500
    with pytest.raises(ValueError, match="max_policy_steps"):
        tic.validate_control(
            {
                **tic.descriptor.control_defaults,
                "max_policy_steps": 501,
            }
        )


def test_episode_plan_v2_validation_rejects_legacy_schema() -> None:
    with pytest.raises(ValueError, match="legacy plans cannot be resumed"):
        validate_episode_plan(
            {
                "schema": "so101-sim-auto-plan-v1",
                "mode": "automatic",
                "task": "desk01_v2",
                "source": {},
                "selection": {},
                "datasets": [],
                "control_defaults": {},
                "episodes": [],
            }
        )


def test_episode_plan_requires_sampling_mode_on_each_episode() -> None:
    with pytest.raises(ValueError, match="sampling_mode"):
        build_episode_plan(
            mode="benchmark",
            task="desk01_v2",
            source={"kind": "test", "id": "test", "sha256": "sha256"},
            selection={"strategy": "test", "parameters": {}},
            datasets=[],
            control_defaults={},
            episodes=[{"episode_id": "episode"}],
        )


def test_new_run_resume_succeeds_and_legacy_run_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "run_config.json"
    immutable = {
        "provider_id": "provider",
        "checkpoint": "/checkpoint",
        "episode_plan_sha256": "plan",
    }
    provider_metadata = {"provider_id": "provider"}
    current = {
        "schema": RUN_SCHEMA,
        "mode": "automatic",
        "created_at": "2026-08-09T00:00:00+00:00",
        "immutable": immutable,
        "provider_metadata": provider_metadata,
        "warmup": {},
        "provenance": {},
        "scheduling_history": [{"host": "first"}],
    }
    path.write_text(json.dumps(current), encoding="utf-8")
    resumed = load_resume_config(
        path,
        immutable=immutable,
        provider_metadata=provider_metadata,
        scheduling={"host": "second"},
    )
    assert resumed["scheduling_history"] == [
        {"host": "first"},
        {"host": "second"},
    ]

    path.write_text(
        json.dumps({**current, "schema": "so101-sim-sweep-run-v1"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="old checkout or a new output directory"):
        load_resume_config(
            path,
            immutable=immutable,
            provider_metadata=provider_metadata,
            scheduling={"host": "second"},
        )
