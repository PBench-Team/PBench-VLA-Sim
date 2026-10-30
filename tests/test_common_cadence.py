from __future__ import annotations

import pytest

from tasks.common.cadence import (
    BASE_CONTROL_HZ,
    CadenceConfig,
    cadence_from_metadata,
    frames,
    physics_steps,
)


def test_cadence_is_fixed_at_30_hz() -> None:
    cadence = CadenceConfig()

    assert BASE_CONTROL_HZ == 30
    assert cadence.action_hold_control_ticks == 1
    assert cadence.control_ticks_per_sample == 1
    assert cadence.action_covers_full_sample_interval is True
    assert cadence.to_dict()["expert_hz"] == 30
    assert cadence.to_dict()["dataset_fps"] == 30


@pytest.mark.parametrize("field", ("expert_hz", "dataset_fps"))
@pytest.mark.parametrize("rate", (25, 50))
def test_retired_rates_are_rejected(field: str, rate: int) -> None:
    with pytest.raises(ValueError, match=field):
        CadenceConfig(**{field: rate})


def test_physics_steps_cycle_keeps_exact_30_hz() -> None:
    steps = [physics_steps(tick) for tick in range(90)]

    assert steps[:3] == [33, 34, 33]
    assert sum(steps[:30]) == 1000
    assert sum(steps) == 3000
    elapsed_ms = 0
    for tick, step in enumerate(steps):
        elapsed_ms += step
        assert abs(elapsed_ms - (tick + 1) * 1000 / 30) <= 0.67


def test_frames_keep_seconds() -> None:
    assert frames(1.0) == 30
    assert frames(0.4) == 12
    assert frames(0.01) == 1


def test_metadata_without_rates_resolves_to_30_hz() -> None:
    assert cadence_from_metadata({}) == CadenceConfig()


def test_legacy_rate_metadata_is_rejected() -> None:
    with pytest.raises(ValueError, match="dataset_fps"):
        cadence_from_metadata({}, fallback_dataset_fps=25)


def test_inconsistent_cadence_metadata_is_rejected() -> None:
    with pytest.raises(ValueError, match="inconsistent cadence metadata"):
        cadence_from_metadata(
            {
                "expert_hz": 30,
                "dataset_fps": 30,
                "action_hold_control_ticks": 2,
            }
        )
